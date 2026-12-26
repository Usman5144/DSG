"""Download official releases locally; no API use. The held-out sets are original public dev splits."""
import json, zipfile, tarfile, urllib.request, os, collections
from pathlib import Path
from core import *
URLS={'fever_train.jsonl':'https://fever.ai/download/fever/train.jsonl',
      'fever_dev.jsonl':'https://fever.ai/download/fever/shared_task_dev.jsonl',
      'wiki-pages.zip':'https://fever.ai/download/fever/wiki-pages.zip',
      'scifact.tar.gz':'https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz'}
# Keep the full preregistered cohort. If eligibility is lower, report shortfall, never top up by reader result.
LIMITS={'fever':{'dev':(150,100),'eval':(300,200)},'scifact':{'dev':(80,50),'eval':(100,70)}}

def download(root):
    root.mkdir(parents=True,exist_ok=True)
    for name,url in URLS.items():
        p=root/name
        if p.exists(): continue
        tmp=p.with_suffix(p.suffix+'.part'); print('Downloading',name,flush=True)
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'DSG research dataset downloader'}),timeout=90) as r,tmp.open('wb') as f:
            count=0; last=0
            while True:
                b=r.read(1<<20)
                if not b: break
                f.write(b);count+=len(b)
                if count-last>=100*(1<<20): print(name,count//(1<<20),'MiB',flush=True);last=count
        tmp.replace(p)
    return {k:filehash(root/k) for k in URLS}

def fever_raw(path,split):
    records=[]; flow=collections.Counter()
    for r in readlines(path):
        flow['raw']+=1
        label={'SUPPORTS':'entailment','REFUTES':'contradiction'}.get(r.get('label'))
        if not label: continue
        flow['verifiable']+=1
        routes=[]
        for group in r['evidence']:
            if not group or any(len(x)!=4 or x[2] is None or not isinstance(x[3],int) for x in group):continue
            routes.append([f'{x[2]}\t{x[3]:06d}' for x in group])
        routes=minimize(routes)
        if not routes: continue
        u=set().union(*map(set,routes))
        if not 1<=len(u)<=12 or len(routes)>12: continue
        docs=sorted({x.rsplit('\t',1)[0] for x in u})
        records.append({'ident':r['id'],'claim':r['claim'],'label':label,'routes':routes,'documents':docs,'pair_shape':pair_shape(routes)})
    flow['eligible_structure']=len(records)
    # Predeclared text-recovery pool: all controlled candidates up to 6000, plus 4000 per label, before any inference.
    ordered=sorted(records,key=lambda t:digest(['FEVER-pool-v1',t['ident']]))
    pairs=[t for t in ordered if t['pair_shape']][:6000]
    other=[]
    for l in ('entailment','contradiction'):
        other.extend([t for t in ordered if not t['pair_shape'] and t['label']==l][:4000])
    flow['text_recovery_pool']=len(pairs)+len(other)
    return pairs+other,dict(flow)

def load_wiki(path,records):
    requested=collections.defaultdict(set)
    for r in records:
        for route in r['routes']:
            for e in route:
                page,i=e.rsplit('\t',1);requested[page].add(int(i))
    pages={}
    with zipfile.ZipFile(path) as z:
        members=[n for n in z.namelist() if n.endswith('.jsonl') and not n.startswith('__MACOSX')]
        if not members: raise ValueError('No wiki JSONL members')
        for i,name in enumerate(members):
            print(f'Indexing Wikipedia shard {i+1}/{len(members)}',flush=True)
            with z.open(name) as f:
                for line in f:
                    x=json.loads(line);page=x['id']
                    if page not in requested:continue
                    lines={}
                    title=normalize_wiki(page.replace('_',' '))
                    for row in x['lines'].split('\n'):
                        fields=row.split('\t')
                        if len(fields)<2 or not fields[0].isdigit():continue
                        n=int(fields[0]);text=normalize_wiki(fields[1])
                        if text:lines[n]=f'{title}: {text}'
                    gold=requested[page]; keep=set(gold)|set(sorted(set(lines)-gold,key=lambda n:digest([page,n]))[:8])
                    pages[page]={f'{page}\t{n:06d}':lines[n] for n in keep if n in lines}
    return pages

def fever_records(root):
    dev,fd=fever_raw(root/'fever_train.jsonl','dev');test,ft=fever_raw(root/'fever_dev.jsonl','eval')
    pages=load_wiki(root/'wiki-pages.zip',dev+test);out={}
    for split,rows in [('dev',dev),('eval',test)]:
        records=[]
        for r in rows:
            all_units={k:v for page in r['documents'] for k,v in pages.get(page,{}).items()}
            t=task_record('fever',split,r['ident'],r['claim'],r['label'],r['routes'],all_units,r['documents'])
            if t:records.append(t)
        out[split]=records
    for s,f in [('dev',fd),('eval',ft)]: f.update(text_valid=len(out[s]),pair_text_valid=sum(t['pair'] is not None for t in out[s]))
    return out,{'dev':fd,'eval':ft,'wiki_pages_requested':len({d for t in dev+test for d in t['documents']}),'wiki_pages_found':len(pages)}

def tar_rows(archive,name):
    matches=[m for m in archive.getmembers() if m.isfile() and m.name.rsplit('/',1)[-1]==name and 'cross_validation' not in m.name]
    if len(matches)!=1:raise ValueError(f'Unexpected {name} member count: {len(matches)}')
    with archive.extractfile(matches[0]) as f:
        return [json.loads(l) for l in f if l.strip()]

def sci_records(root):
    with tarfile.open(root/'scifact.tar.gz','r:gz') as z:
        corpus={str(t['doc_id']):t for t in tar_rows(z,'corpus.jsonl')}
        out={};flows={}
        for split,name in [('dev','claims_train.jsonl'),('eval','claims_dev.jsonl')]:
            rows=tar_rows(z,name);flow=collections.Counter(raw=len(rows));records=[]
            for r in rows:
                e=r['evidence']; labels={t['label'] for a in e.values() for t in a}
                if not labels:continue
                if len(labels)!=1:flow['conflicting_doc_labels']+=1;continue
                label={'SUPPORT':'entailment','CONTRADICT':'contradiction'}.get(next(iter(labels)))
                if not label:raise ValueError('unknown SciFact label')
                flow['verifiable_consistent']+=1;routes=[];units={};docs=[]
                for d,es in e.items():
                    d=str(d)
                    if d not in corpus:continue
                    docs.append(d);doc=corpus[d]
                    for i,text in enumerate(doc['abstract']):units[f'{d}\t{i:06d}']=text.strip()
                    for a in es:
                        routes.append([f'{d}\t{i:06d}' for i in a['sentences']])
                # Avoid silently ignoring evidence documents.
                if len(docs)!=len(e):continue
                t=task_record('scifact',split,r['id'],r['claim'],label,routes,units,docs)
                if t:records.append(t)
            out[split]=records;flow['text_valid']=len(records);flow['pair_text_valid']=sum(t['pair'] is not None for t in records);flows[split]=dict(flow)
        return out,flows

def prepare(root):
    root=Path(root);p=root/'tasks.jsonl';manifest=root/'dataset_manifest.json'
    if p.exists() or manifest.exists():
        if not(p.exists() and manifest.exists()):raise ValueError('Incomplete dataset freeze; preserve old directory and use a fresh run directory')
        meta=json.loads(manifest.read_text());
        if filehash(p)!=meta['tasks_sha256'] or meta['core_sha256']!=filehash(Path(__file__).with_name('core.py')) or meta['data_sha256']!=filehash(__file__):raise ValueError('Frozen dataset/code mismatch')
        return list(readlines(p)),meta
    hashes=download(root/'downloads');tasks=[];flow={}
    for dataset,loader in [('fever',fever_records),('scifact',sci_records)]:
        records,counts=loader(root/'downloads');flow[dataset]=counts
        ev,used=select_tasks(records['eval'],*LIMITS[dataset]['eval'],set())
        claims={t['claim'].casefold().strip() for t in ev}; ids={t['id'] for t in ev}
        dv,_=select_tasks([t for t in records['dev'] if t['claim'].casefold().strip() not in claims and t['id'] not in ids],*LIMITS[dataset]['dev'],used)
        tasks+=dv+ev
        for split,rr in [('dev',dv),('eval',ev)]:
            flow[dataset][split].update(selected=len(rr),selected_pairs=sum(t['pair'] is not None for t in rr),label_counts=dict(collections.Counter(t['label'] for t in rr)))
    if not tasks or not any(t['split']=='eval' and t['pair'] for t in tasks):raise ValueError('No controlled held-out pairs after frozen selection')
    write_jsonl(p,tasks);meta={'schema':'DSG-full-v1','urls':URLS,'data_file_sha256':hashes,'tasks_sha256':filehash(p),'core_sha256':filehash(Path(__file__).with_name('core.py')),'data_sha256':filehash(__file__),'limits':LIMITS,'flow':flow,'scope':'Original public train/dev splits; not official blind test; oracle evidence-document selection and enriched sample.'};write_json(manifest,meta)
    print(json.dumps(flow,indent=2),flush=True);return tasks,meta
