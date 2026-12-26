#!/usr/bin/env python3
"""Read-only inspection of the TWO deferred endpoint paid ledgers. Never sends a request."""
import argparse, collections, json, re, sqlite3
from contextlib import closing
from pathlib import Path

MODELS=("gemini-4-neon","claude-opus-5-5")
SAFE_TOKEN_NAMES={"prompt_tokens","completion_tokens","total_tokens","reasoning_tokens",
                 "input_tokens","output_tokens","thinking_tokens","cached_tokens",
                 "promptTokenCount","candidatesTokenCount","thoughtsTokenCount","totalTokenCount"}
SAFE_REASONS={"stop","length","content_filter","max_tokens","MAX_TOKENS","end_turn","safety","SAFETY",
              "tool_calls","stop_sequence","model_context_window_exceeded"}

def usage_fields(value,path="usage"):
    result={}
    if isinstance(value,dict):
        for k,v in value.items():
            if not isinstance(k,str): continue
            if isinstance(v,dict) and k in {"completion_tokens_details","prompt_tokens_details","usageMetadata","usage_metadata"}:
                result.update(usage_fields(v,path+"."+k))
            elif k in SAFE_TOKEN_NAMES and type(v) in (int,float) and v>=0:
                result[path+"."+k]=v
    return result

def safe_reason(x):
    return x if isinstance(x,str) and x in SAFE_REASONS else "unrecorded_or_other"

def inspect(db,model):
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True,timeout=5)) as c:
        c.execute("PRAGMA query_only=ON")
        raw=c.execute("SELECT key,status,data FROM records WHERE stage='paid' ORDER BY key").fetchall()
    records=[]
    for key,status,data in raw:
        d=json.loads(data)
        lens={}
        # Expose lengths only, never raw content or reasoning. Field identity remains explicit.
        for field in ("text","response_text","visible_text","content"):
            if isinstance(d.get(field),str):
                lens[field+"_words"]=len(d[field].split())
        u=usage_fields(d.get("usage"))
        records.append({"task":str(key),"status":status,"finish":safe_reason(d.get("finish_reason")),
                        "returned_alias_matches":d.get("returned_model")==model,
                        "usage_present":d.get("usage") is not None,"token_fields":u,
                        "possible_visible_text_fields":lens})
    n=len(records); cs=collections.Counter(r["status"] for r in records)
    by_reason=collections.Counter((r["status"],r["finish"]) for r in records)
    return {"endpoint":model,"reservations":n,"statuses":dict(cs),
            "rate":cs["COMPLETE"]/n if n else None,"original_gate_passes":bool(n and cs["COMPLETE"]/n>=.8),
            "status_finish_counts":[[s,f,x] for (s,f),x in sorted(by_reason.items())],
            "records":records,
            "note":"Token counts are gateway-reported, not necessarily direct vendor accounting. Missing detail is unknown, not zero."}

def main():
    p=argparse.ArgumentParser();p.add_argument("--project",type=Path,default=Path.cwd());p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); project=a.project.expanduser().resolve()
    out=a.out.expanduser().resolve()
    if out.exists():raise SystemExit("Refusing to overwrite existing diagnostic")
    reports=[]
    for model in MODELS:
        matches=[d for d in project.iterdir() if d.is_dir() and re.fullmatch(r"results_api_\d+_"+re.escape(model),d.name)]
        if len(matches)!=1:
            reports.append({"endpoint":model,"blocker":"expected one exact model ledger directory","matching_dirs":len(matches)})
            continue
        db=matches[0]/"experiment.sqlite3"
        if not db.is_file():
            reports.append({"endpoint":model,"blocker":"missing ledger"})
            continue
        reports.append(inspect(db,model))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:json.dump(reports,f,indent=2)
    for r in reports:
        print({k:v for k,v in r.items() if k!="records"})
    print("Read-only report:",out)
    print("Zero external calls. No cap changes or retries authorized.")

if __name__=="__main__":main()
