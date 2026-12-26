#!/usr/bin/env python3
"""One-shot hash-verified export from the frozen ten-generator project. Standard library only."""
import argparse, hashlib, json, os, tempfile, zipfile
from collections import Counter
from pathlib import Path

CANONICAL_SHA = "8a5574fec3e5b823616936eea10b903880867950cbdabe90ac6850f035458c56"
CANONICAL = Path("results_api_full_queue_v1/DSG_CONSOLIDATED_10_GENERATORS.zip")
TASKS = "results_full_local/tasks.jsonl"

def sha(data): return hashlib.sha256(data).hexdigest()

def check_export(out, expected):
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None, "CRC failure"
        assert set(z.namelist()) == set(expected)|{"export_manifest.json"}, "unexpected members"
        for name, h in expected.items():
            if sha(z.read(name)) != h: raise ValueError(f"Export mismatch: {name}")
        meta=json.loads(z.read("export_manifest.json"))
        assert meta["canonical_archive_sha256"] == CANONICAL_SHA
        assert meta["files"] == expected

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--project",type=Path,default=Path.cwd())
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    project=a.project.expanduser().resolve()
    out=a.out.expanduser().resolve()
    canonical=(project/CANONICAL).read_bytes()
    if sha(canonical)!=CANONICAL_SHA: raise SystemExit("STOP: canonical archive SHA mismatch")
    with zipfile.ZipFile(project/CANONICAL) as z:
        if z.testzip() is not None: raise SystemExit("STOP: canonical archive CRC mismatch")
        manifest=json.loads(z.read("consolidation_manifest.json"))
        for name,h in manifest["files"].items():
            if sha(z.read(name))!=h: raise SystemExit(f"STOP: canonical manifest mismatch {name}")
    # Hash-selected existing files only. No databases, logs, environment files, API configs or calls.
    hashes={name:h for name,h in manifest["source"]["source_sha256"].items()
            if Path(name).name in {"tasks.jsonl","response_results.jsonl","run_manifest.json"}}
    assert TASKS in hashes and len(hashes)==19, hashes.keys()
    expected=hashes.copy()
    if out.exists():
        check_export(out,expected)
        print("ALREADY COMPLETE and verified:",out)
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    fd,tmpname=tempfile.mkstemp(prefix=".DSG_EXPORT_",suffix=".zip",dir=out.parent)
    os.close(fd); tmp=Path(tmpname)
    try:
        schemas={}
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,h in sorted(expected.items()):
                path=project/name
                if not path.is_file(): raise ValueError(f"Missing frozen path: {name}")
                data=path.read_bytes()
                if sha(data)!=h: raise ValueError(f"Source changed: {name}")
                if name.endswith(".jsonl"):
                    rows=[json.loads(line) for line in data.splitlines() if line.strip()]
                    if not rows or not all(isinstance(r,dict) for r in rows):
                        raise ValueError("Unexpected JSONL schema")
                    schemas[name]={"rows":len(rows),"top_level_keys":sorted(set().union(*(r.keys() for r in rows))),
                        "kind_counts":dict(Counter(str(r.get("kind","N/A")) for r in rows)),
                        "status_counts":dict(Counter(str(r.get("status","N/A")) for r in rows))}
                    if name==TASKS:
                        if len(rows)!=630 or len({r["id"] for r in rows})!=630:
                            raise ValueError("Unexpected frozen task cohort")
                z.writestr(name,data)
                print("VERIFIED:",name,flush=True)
            meta={"canonical_archive_sha256":CANONICAL_SHA,
                  "ordered_response_digest":manifest["source"]["ordered_response_digest"],
                  "files":expected,"schemas":schemas,
                  "purpose":"frozen raw inputs for new metrics and structural diagnostics; no DB or generation operations"}
            z.writestr("export_manifest.json",json.dumps(meta,indent=2))
        check_export(tmp,expected)
        # Hard-link installation is atomic and refuses existing destination.
        os.link(tmp,out)
    finally:
        tmp.unlink(missing_ok=True)
    print("PASS:",out)
    print("SHA256:",sha(out.read_bytes()))
    print("Bytes:",out.stat().st_size)
    print("No API calls, source writes, generation, scoring, or database operations.")

if __name__=="__main__":main()
