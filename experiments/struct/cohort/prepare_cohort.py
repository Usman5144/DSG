#!/usr/bin/env python3
"""Recover source evidence from the frozen FEVER wiki snapshot and prepare a NEW cohort.
No inference, network, database access, or changes to original data. No outcome-based selection.
"""
import argparse, collections, hashlib, itertools, json, math, re, unicodedata, zipfile
from pathlib import Path
SEED='DSG-STRUCT-20261220-v1'
PREFLIGHT_SHA='658a678e8f51623a5f8611da459da1238cd25fceb598cb1202e026e51383aa1d'
TASK_SHA='fc9b9a5eae0eb914385eb1abcfacc4ab88f06997bee0031e6ee5b7f22a52ed1e'
WIKI_SHA='4b06d95da6adf7fe02d2796176c670dacccb21348da89cba4c50676ab99665f2'
TRAIN_SHA='eba7e8f87076753f8494718b9a857827af7bf73e76c9e4b75420207d26e588b6'
DEV_SHA='e89865bfe1b4dd054e03dd57d7241a6fde24862905f31117cf0cd719f7c78df7'
def require(x,msg):
    if not x:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).split()).casefold()
def pagekey(s):return norm(s.replace('_',' '))
def key(p,n):return f'{p}\t{n:06d}'
def rank(*args):return hashlib.sha256(('|'.join([SEED]+list(map(str,args)))).encode()).hexdigest()
def clean(s):
    for a,b in [('-LRB-','('),('-RRB-',')'),('-LSB-','['),('-RSB-',']'),('-LCB-','{'),('-RCB-','}'),('-COLON-',':')]:s=s.replace(a,b)
    return ' '.join(s.split())
def render(p,s):return clean(p.replace('_',' '))+': '+clean(s)
def rows(b):return [json.loads(x) for x in b.splitlines() if x.strip()]
def archive_pages(path,wanted):
    found={};duplicates=0
    with zipfile.ZipFile(path) as z:
        members=sorted(n for n in z.namelist() if n.endswith('.jsonl'))
        require(members,'No wiki JSONL members in archive')
        for i,name in enumerate(members,1):
            with z.open(name) as f:
                for raw in f:
                    if not raw.strip():continue
                    obj=json.loads(raw);pid=obj.get('id')
                    if pid not in wanted:continue
                    require(isinstance(obj.get('lines'),str),f'Unexpected wiki line format {pid}')
                    units={}
                    for ln in obj['lines'].splitlines():
                        cols=ln.split('\t')
                        if len(cols)<2 or not cols[0].isdigit() or not cols[1].strip():continue
                        coord=int(cols[0]);text=render(pid,cols[1])
                        require(coord not in units or units[coord]==text,f'Conflicting line {pid}:{coord}')
                        units[coord]=text
                    if pid in found:
                        require(found[pid]==units,f'Conflicting duplicate wiki page {pid}')
                        duplicates+=1
                    found[pid]=units
            if i%10==0 or i==len(members): print(f'wiki shards {i}/{len(members)}: {len(found)}/{len(wanted)} pages found',flush=True)
    return found,{'members':len(members),'requested':len(wanted),'found':len(found),'duplicate_identical_pages':duplicates}
def wc(s):return len(s.split())
def pair_for(routes,units,uid):
    gold=sorted(set.union(*(set(g) for g in routes)))
    possible=[]
    for g in routes:
        if len(g)>4:continue
        gg=sorted(g);a=sum(wc(units[u]) for u in gg)
        for c in itertools.combinations(gold,len(g)):
            if any(h<=set(c) for h in routes):continue
            b=sum(wc(units[u]) for u in c)
            if max(a,b)>1.5*min(a,b):continue
            possible.append((abs(a-b)/max(a,b),rank(uid,gg,c),gg,list(c)))
    if not possible:return None
    _,_,a,b=min(possible)
    return {'complete':a,'incomplete':b}
def recover(r,pages):
    coordinates={tuple(u) for g in r['routes'] for u in g}
    if any(p not in pages or i not in pages[p] for p,i in coordinates):return None,'missing_gold_text'
    units={key(p,i):pages[p][i] for p,i in sorted(coordinates)}
    require(len(units)==r['units'],'unit count mismatch')
    if len({norm(s) for s in units.values()})!=len(units):return None,'duplicate_gold_text'
    gold=sorted(units);routes=[set(key(p,i) for p,i in g) for g in r['routes']]
    if sum(wc(s) for s in units.values())>200:return None,'gold_word_cap'
    pair=pair_for(routes,units,r['id'])
    if pair is None:return None,'no_length_matched_pair'
    docs=sorted({p for p,_ in coordinates})
    extra=sorted((key(p,i),t) for p in docs for i,t in pages[p].items() if (p,i) not in coordinates)
    extra.sort(key=lambda x:rank(r['id'],'distractor',x[0]))
    distractors=[];used={norm(x) for x in units.values()};n=sum(wc(x) for x in units.values())
    for uid,t in extra:
        if len(distractors)>=3:break
        if norm(t) in used or n+wc(t)>240:continue
        units[uid]=t;distractors.append(uid);used.add(norm(t));n+=wc(t)
    out={'id':r['id'],'dataset':'fever','source_split':r['split'],'claim':r['claim'],'label':'entailment' if r['label']=='SUPPORTS' else 'contradiction','topology':r['topology'],'documents':docs,'gold_ids':gold,'routes':[sorted(g) for g in routes],'units':units,'distractors':sorted(distractors),'pair':pair}
    return out,'text_valid'
def select(pool,n,split,used_pages,used_claims,used_ids,balance=True):
    """Fixed ranking; quota by label where possible, then deterministic fill. No outcomes."""
    chosen=[]
    pool=sorted(pool,key=lambda x:rank('cohort',split,x['id']))
    def take(x):
        ps={pagekey(p) for p in x['documents']};c=norm(x['claim'])
        if x['id'] in used_ids or ps&used_pages or c in used_claims:return False
        used_pages.update(ps);used_claims.add(c);used_ids.add(x['id'])
        chosen.append(dict(x,split=split));return True
    if balance:
        for label in ('contradiction','entailment'):
            target=n//2 if label=='contradiction' else n-n//2
            for x in pool:
                if sum(t['label']==label for t in chosen)>=target:break
                if x['label']==label:take(x)
    for x in pool:
        if len(chosen)>=n:break
        take(x)
    return chosen
def test_fixture():
    rs={'id':'fever:1','claim':'X','units':3,'routes':[[['A',0],['B',0]],[['A',0],['C',0]]],'label':'SUPPORTS','split':'train','topology':'overlap'}
    t,status=recover(rs,{'A':{0:'A: one two'},'B':{0:'B: three four'},'C':{0:'C: five six'}})
    require(status=='text_valid' and len(t['pair']['complete'])==len(t['pair']['incomplete'])==2,'pair fixture')
    require(not any(set(g)<=set(t['pair']['incomplete']) for g in t['routes']),'incomplete fixture')
    require(len(select([t],1,'eval',set(),set(),set()))==1,'selection fixture')
    print('PASS: pair and cohort fixtures')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,default=Path.home()/'ACL2027/DSG/DSG_FULL_STUDY');ap.add_argument('--preflight',type=Path,default=Path.home()/'Downloads/DSG_STRUCT_PREFLIGHT_V2.zip');ap.add_argument('--out',type=Path,default=Path.home()/'Downloads/DSG_STRUCT_COHORT.zip');ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    test_fixture()
    if a.self_test:return
    require(not a.out.exists(),'Output already exists; choose a new --out filename')
    root=a.project.resolve();data=root/'results_full_local/downloads';old=root/'results_full_local/tasks.jsonl'
    for p,h in [(a.preflight,PREFLIGHT_SHA),(old,TASK_SHA),(data/'fever_train.jsonl',TRAIN_SHA),(data/'fever_dev.jsonl',DEV_SHA),(data/'wiki-pages.zip',WIKI_SHA)]:
        require(sha(p)==h,f'Hash mismatch: {p}');print('PASS hash',p.name,flush=True)
    with zipfile.ZipFile(a.preflight) as z:
        require(z.testzip() is None,'Corrupt preflight ZIP')
        manifest=json.loads(z.read('report.json'));raw=rows(z.read('eligible_annotations.jsonl'))
    require(len(raw)==4449 and len({r['id'] for r in raw})==4449,'Preflight row count')
    require(manifest['complete_inventory'] and manifest['frozen_task_sha256']==TASK_SHA,'Invalid preflight')
    wanted={p for r in raw for g in r['routes'] for p,i in g}
    wiki,wiki_rep=archive_pages(data/'wiki-pages.zip',wanted)
    previous=rows(old.read_bytes());old_pages={pagekey(d) for t in previous if t['dataset']=='fever' for d in t['documents']};old_claims={norm(t['claim']) for t in previous};old_ids={t['id'] for t in previous}
    require(len(previous)==630 and len(old_pages)==861,'Original exclusions')
    flow=collections.Counter();valid=[]
    for r in raw:
        require(r['id'] not in old_ids and norm(r['claim']) not in old_claims and not ({pagekey(p) for g in r['routes'] for p,i in g}&old_pages),'Original overlap')
        t,status=recover(r,wiki);flow[(r['split'],r['topology'],r['label'],status)]+=1
        if t:valid.append(t)
    used_pages=set(old_pages);used_claims=set(old_claims);used_ids=set(old_ids)
    # Use unused original TRAIN only for project-dev/held-out split; original public DEV is separate.
    overlap=[t for t in valid if t['source_split']=='train' and t['topology']=='overlap']
    cohort=[]
    # Evaluation selected FIRST with predetermined hash ranking.
    cohort+=select(overlap,150,'eval_overlap',used_pages,used_claims,used_ids)
    cohort+=select(overlap,50,'dev_overlap',used_pages,used_claims,used_ids)
    cohort+=select([t for t in valid if t['source_split']=='train' and t['topology']=='disjoint'],50,'eval_disjoint',used_pages,used_claims,used_ids)
    cohort+=select([t for t in valid if t['source_split']=='dev' and t['topology']=='overlap'],31,'external_overlap',used_pages,used_claims,used_ids)
    report={'scope':'text-recovered proposed cohort; no inference, no outcomes; freeze pending review','preflight_sha256':PREFLIGHT_SHA,'wiki_sha256':WIKI_SHA,'seed':SEED,'wiki':wiki_rep,'flow':[dict(source_split=k[0],topology=k[1],label=k[2],status=k[3],n=n) for k,n in sorted(flow.items())],'counts':dict(collections.Counter(t['split'] for t in cohort)),'label_counts':[dict(split=k[0],label=k[1],n=n) for k,n in sorted(collections.Counter((t['split'],t['label']) for t in cohort).items())],'target_achieved':sum(t['split']=='eval_overlap' for t in cohort)==150 and sum(t['split']=='dev_overlap' for t in cohort)==50}
    # Re-audit all disjointness, source syntax, and paired evidence.
    seen=set(old_pages);claims=set(old_claims);ids=set(old_ids)
    for t in cohort:
        ps={pagekey(p) for p in t['documents']};c=norm(t['claim'])
        require(not (ps&seen) and c not in claims and t['id'] not in ids,'Disjointness check')
        seen.update(ps);claims.add(c);ids.add(t['id'])
        x=set(t['pair']['complete']);y=set(t['pair']['incomplete'])
        require(len(x)==len(y) and any(set(g)<=x for g in t['routes']) and not any(set(g)<=y for g in t['routes']),'Pair validation')
        require(sum(wc(s) for s in t['units'].values())<=240,'Source word cap')
    payload=''.join(json.dumps(t,sort_keys=True,ensure_ascii=False)+'\n' for t in cohort).encode()
    report['tasks_sha256']=hashlib.sha256(payload).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('tasks.jsonl',payload)
        z.writestr('cohort_report.json',json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    print('PASS: read-only text recovery and cohort proposal',a.out,'SHA256:',sha(a.out))
    if not report['target_achieved']:print('HOLD: quota not achieved. Do not infer until revised design is reviewed.')
if __name__=='__main__':main()
