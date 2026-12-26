#!/usr/bin/env python3
"""DSG-STRUCT phase 0: local annotation-only inventory. No training, inference, API or DB."""
import argparse, collections, hashlib, itertools, json, os, re, unicodedata, zipfile
from pathlib import Path
TASK_HASH="fc9b9a5eae0eb914385eb1abcfacc4ab88f06997bee0031e6ee5b7f22a52ed1e"
PANEL_HASH="a781dd4a9a82eeb1077c7d97bb13f7cd5d1e4a8f25a851d61fb6a037004ff20d"
SEED="DSG-STRUCT-20261220-v1"
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).split()).casefold()
def page(s):return norm(s.replace('_',' '))
def lines(p):
    with p.open(encoding='utf-8') as f:
        for i,line in enumerate(f,1):
            if line.strip():
                try:yield json.loads(line)
                except Exception as e:raise ValueError(f"{p}:{i}: {e}") from e
def minimal(groups):
    u=sorted(set(map(frozenset,groups)),key=lambda g:(len(g),sorted(g)))
    return [g for i,g in enumerate(u) if not any(h<g for h in u[:i])]
def topology(routes):
    if len(routes)<2:return 'single'
    return 'overlap' if any(a&b for a,b in itertools.combinations(routes,2)) else 'disjoint'
def parse(r):
    if not isinstance(r,dict) or not {'id','label','claim','evidence'}<=r.keys():raise ValueError('not FEVER annotation schema')
    if r['label'] not in ('SUPPORTS','REFUTES'):return None
    groups=[]
    for g in r['evidence']:
        units=set()
        for e in g:
            if not isinstance(e,list) or len(e)<4 or not isinstance(e[2],str) or not isinstance(e[3],int) or e[3]<0:
                raise ValueError('invalid evidence coordinate')
            units.add((e[2],e[3]))
        if units:groups.append(units)
    routes=minimal(groups)
    if not routes:raise ValueError('missing evidence')
    return routes
def rank(r):return hashlib.sha256((SEED+'|'+r['split']+'|'+r['id']).encode()).hexdigest()
def inspect_paths(root):
    candidates=[];resources=[]
    for base,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=sorted(d for d in dirs if not d.startswith(('.', 'results_')) and d not in {'__pycache__','node_modules','models','checkpoints','hf','hf-home','cache','uv-cache','DSG_STRUCT_V1'})
        for name in sorted(files):
            low=name.lower();p=Path(base)/name
            if p.is_symlink():continue
            if (low.endswith('.jsonl') and ('train' in low or 'dev' in low or 'valid' in low)) or ('fever' in low and low.endswith(('.zip','.tar.gz','.tgz'))):
                resources.append(str(p))
            if ('wiki' in low or 'fever' in low) and low.endswith(('.zip','.tar.gz','.tgz','.jsonl')):
                if len(resources)<500:resources.append(str(p))
            if not low.endswith('.jsonl') or not any(x in low for x in ('train','dev','valid')):continue
            try:
                first=next(lines(p)); 
                if not {'id','label','claim','evidence'}<=first.keys():continue
                if first['label'] not in ('SUPPORTS','REFUTES','NOT ENOUGH INFO'):continue
            except Exception:continue
            candidates.append(('train' if 'train' in low else 'dev',p))
    return candidates,sorted(set(resources))
def select_path(candidates,split,explicit):
    if explicit:return explicit.resolve()
    entries=[p for s,p in candidates if s==split]
    by_hash={}
    for p in entries:by_hash.setdefault(sha(p),p)
    if len(by_hash)==1:return next(iter(by_hash.values()))
    return None
def analyze(p,split,old_ids,old_claims,old_pages):
    counts=collections.Counter();eligible=[];seen={}
    for r in lines(p):
        counts['rows']+=1
        if not {'id','label','claim','evidence'}<=r.keys():raise ValueError('unexpected raw schema')
        ident='fever:'+str(r['id'])
        sig=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
        if ident in seen:
            if seen[ident]!=sig:raise ValueError('conflicting duplicate '+ident)
            counts['duplicate']+=1;continue
        seen[ident]=sig
        if r['label'] not in ('SUPPORTS','REFUTES'):counts['nonverifiable']+=1;continue
        if ident in old_ids or norm(r['claim']) in old_claims:counts['original_claim']+=1;continue
        if len(r['claim'].split())>60:counts['long_claim']+=1;continue
        try:routes=parse(r)
        except ValueError:counts['invalid_evidence']+=1;continue
        units=set.union(*(set(g) for g in routes))
        pages={page(u[0]) for u in units}
        if pages&old_pages:counts['original_page']+=1;continue
        if len(units)>12 or len(routes)>12:counts['too_many_units_or_routes']+=1;continue
        top=topology(routes);counts['topology_'+top]+=1
        if top=='single':continue
        # Structural feasibility only; word-count matching and textual validity still pending.
        complete_sizes={len(g) for g in routes if len(g)<=4}
        feasible=any(not any(g<=set(c) for g in routes) for k in complete_sizes for c in itertools.combinations(sorted(units),k))
        if not feasible:counts['no_equal_cardinality_nonroute']+=1;continue
        counts['eligible_'+top+'_'+r['label']]+=1
        eligible.append({'id':ident,'claim':r['claim'],'label':r['label'],'split':split,'topology':top,'routes':[sorted(g) for g in routes],'pages':sorted(pages),'units':len(units),'route_count':len(routes)})
    eligible.sort(key=rank)
    return dict(counts),eligible
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,default=Path.home()/'ACL2027/DSG/DSG_FULL_STUDY');ap.add_argument('--fever-train',type=Path);ap.add_argument('--fever-dev',type=Path);ap.add_argument('--out',type=Path,default=Path.home()/'Downloads/DSG_STRUCT_PREFLIGHT.zip');a=ap.parse_args()
    root=a.project.resolve();tasks=root/'results_full_local/tasks.jsonl'
    if sha(tasks)!=TASK_HASH:raise SystemExit('STOP: frozen original task manifest changed')
    t=list(lines(tasks));assert len(t)==630 and len({x['id'] for x in t})==630
    old_ids={x['id'] for x in t};old_claims={norm(x['claim']) for x in t};old_pages={page(d) for x in t if x['dataset']=='fever' for d in x['documents']}
    report={'phase':'annotation-only feasibility; NOT experimental outcomes','frozen_task_sha256':TASK_HASH,'original_tasks':len(t),'excluded_fever_pages':len(old_pages),'seed':SEED,'candidate_sources':{},'counts':{},'warnings':[]}
    panel=Path.home()/'Downloads/DSG_PUBLISHED_BASELINES_RESULTS.zip'
    if panel.exists():report['published_panel_sha256']=sha(panel);report['published_panel_matches']=report['published_panel_sha256']==PANEL_HASH
    candidates,resources=inspect_paths(root.parent)
    report['discovered_annotations']=[{'split_hint':s,'path':str(p)} for s,p in candidates];report['resource_paths']=resources
    dm=root/'results_full_local/dataset_manifest.json'
    if dm.is_file():report['original_dataset_manifest']=json.loads(dm.read_text())
    chosen={s:select_path(candidates,s,exp) for s,exp in [('train',a.fever_train),('dev',a.fever_dev)]}
    if chosen['train'] and chosen['dev'] and sha(chosen['train'])==sha(chosen['dev']):raise SystemExit('STOP: same file assigned to both splits')
    all_rows=[]
    for split,p in chosen.items():
        if p is None:report['warnings'].append(f'{split}: no unique source found; explicit path needed');continue
        print('Scanning',split,p,flush=True)
        report['candidate_sources'][split]={'path':str(p),'sha256':sha(p)}
        counts,rows=analyze(p,split,old_ids,old_claims,old_pages)
        report['counts'][split]=counts;all_rows.extend(rows);print(json.dumps(counts,sort_keys=True),flush=True)
    # Preserve all annotation-eligible rows, not just those likely to favor DSG.
    report['eligible_rows']=len(all_rows)
    report['complete_inventory']=len(report['candidate_sources'])==2
    report['next']='Verify official source provenance and recover sentence text; freeze deterministic cohort and split before reader inference.'
    if a.out.exists():raise SystemExit(f'STOP: output exists: {a.out}; use --out new filename')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('report.json',json.dumps(report,indent=2,sort_keys=True)+'\n')
        z.writestr('eligible_annotations.jsonl',''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in all_rows))
    print('PASS: read-only inventory; no inference, network, or main-study writes')
    print(a.out,'SHA256:',sha(a.out))
if __name__=='__main__':main()
