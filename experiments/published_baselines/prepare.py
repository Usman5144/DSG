#!/usr/bin/env python3
"""Verified read-only cohort ingestion. All outputs are in a NEW directory."""
import argparse, collections, csv, hashlib, io, json, pathlib, zipfile
from pathlib import Path
RAW_SHA='baf5749e4a27abe89ab923e37864e81f622aee0cd22d04b0e05e8a0fbc1ec370'
CANON_SHA='8a5574fec3e5b823616936eea10b903880867950cbdabe90ac6850f035458c56'
COUNTS={'dev':2206,'eval':3887,'controlled':420}
STAGES=['direct','lexical','nli','reader1','reader2','summac']
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def require(condition,msg):
    if not condition:raise ValueError(msg)
def atomic(p,s):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(s,encoding='utf-8');tmp.replace(p)
def jdump(p,v):atomic(p,json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def jsonl(p,rows):atomic(p,''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for r in rows))
def load_jsonl(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def verify_inputs(out):
    m=json.loads((out/'input_manifest.json').read_text())
    require(m['raw_sha256']==RAW_SHA and m['canonical_sha256']==CANON_SHA and m['counts']==COUNTS,'bad existing manifest')
    for n,h in m['files'].items(): require(fsha(out/n)==h,'derived file hash mismatch: '+n)
    return m
def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--canonical',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    require(fsha(a.raw)==RAW_SHA and fsha(a.canonical)==CANON_SHA,'frozen archive SHA mismatch')
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'input_manifest.json').exists():
        verify_inputs(a.out);print('PASS: existing prepared inputs already verified');return
    with zipfile.ZipFile(a.raw) as r,zipfile.ZipFile(a.canonical) as c:
        require(r.testzip() is None and c.testzip() is None,'ZIP CRC mismatch')
        rm=json.loads(r.read('export_manifest.json'));cm=json.loads(c.read('consolidation_manifest.json'))
        require(rm['canonical_archive_sha256']==CANON_SHA and rm['ordered_response_digest']==cm['source']['ordered_response_digest'],'cross-archive provenance mismatch')
        require(len(rm['files'])==19 and len(cm['files'])==18,'file count')
        for n,h in rm['files'].items():require(sha(r.read(n))==h==cm['source']['source_sha256'][n],n)
        for n,h in cm['files'].items():require(sha(c.read(n))==h,n)
        def jr(n):return [json.loads(x) for x in r.read(n).splitlines()]
        tasks={x['id']:x for x in jr('results_full_local/tasks.jsonl')}
        rows=[v for n in rm['files'] if n.endswith('response_results.jsonl') for v in jr(n)]
        predictions=list(csv.DictReader(io.StringIO(c.read('heldout_predictions.csv').decode())))
        pred={(v['reader'],v['response_id']):v for v in predictions}
        require(len(pred)==len(predictions)==7774,'canonical predictions')
        require(len(tasks)==630 and len(rows)==len({x['id'] for x in rows})==8214,'raw counts')
        sources={}
        for v in rows:
            if v['kind']=='full_source':
                t=tasks[v['task_id']]
                require(set(v['selected_ids'])==set(t['units']) and v['text']=='\n'.join(t['units'][i] for i in v['selected_ids']),'source mismatch')
                require(v['task_id'] not in sources,'duplicate source')
                sources[v['task_id']]=v['text']
        require(len(sources)==630,'source count')
        natural=[v for v in rows if v['kind']=='natural']
        require(len(natural)==6300 and len({v['generator'] for v in natural})==10,'natural counts')
        require(collections.Counter(v['status'] for v in natural)=={'COMPLETE':6094,'FAILED':201,'UNKNOWN':5},'status counts')
        keep=[v for v in natural if v['status']=='COMPLETE' and all(v[k+'_status']=='COMPLETE' for k in STAGES)]
        controls=[v for v in rows if v['kind'] in ('controlled_complete','controlled_incomplete') and v['split']=='eval']
        require(all(v['status']=='COMPLETE' and all(v[k+'_status']=='COMPLETE' for k in STAGES) for v in controls),'control stages')
        inp=[];outcomes=[];by_task=collections.defaultdict(list)
        for v in keep+controls:
            t=tasks[v['task_id']]
            require(v['dataset']==t['dataset'] and v['split']==t['split'] and v['gold_label']==t['label'],'metadata mismatch')
            role=v['split'] if v['kind']=='natural' else 'controlled'
            require(isinstance(v['text'],str) and v['text'].strip(),'empty candidate')
            units=[t['units'][i] for i in sorted(t['gold_ids'])]
            require(units and len(set(t['gold_ids']))==len(units),'gold unit count')
            rr={'response_id':v['id'],'task_id':t['id'],'dataset':t['dataset'],'split':role,'source':sources[t['id']],'brief':v['text'],'gold_units':units,'reference':'\n'.join(units)}
            inp.append(rr)
            if role=='dev':by_task[t['id']].append(rr)
            for reader in ('reader1','reader2'):
                y=int(v[reader]['correct']);require(y in (0,1),'invalid outcome')
                meta={'response_id':v['id'],'task_id':t['id'],'dataset':t['dataset'],'split':role,'generator':v['generator'],'kind':v['kind'],'reader':reader,'correct':y,'dsg_raw':v['nli']['dsg_soft']}
                if role=='eval':
                    cp=pred.pop((reader,v['id']))
                    require(all(str(meta[k])==cp[k] for k in ('task_id','dataset','generator','correct')),'frozen prediction mismatch')
                    meta['frozen_scores']={k:float(val) for k,val in cp.items() if k not in ('reader','response_id','task_id','dataset','generator','correct')}
                    require(len(meta['frozen_scores'])==23,'frozen score columns')
                outcomes.append(meta)
        require(not pred,'unjoined canonical rows')
        require(collections.Counter(x['split'] for x in inp)==COUNTS,'common row counts')
        require(len({x['response_id'] for x in inp})==6513,'duplicate input')
        # Select solely by stable task/response ID hash, independent of correctness.
        pilot=[]
        for ds,count in [('fever',20),('scifact',10)]:
            ids=sorted((k for k in by_task if by_task[k][0]['dataset']==ds),key=lambda k:sha(('DSG-pilot-v1:'+k).encode()))[:count]
            require(len(ids)==count,'pilot strata')
            pilot.extend(min(by_task[k],key=lambda x:sha(('DSG-pilot-v1:'+x['response_id']).encode()))['response_id'] for k in ids)
        order={r:i for i,r in enumerate(pilot)}
        inp.sort(key=lambda r:(r['response_id'] not in order,order.get(r['response_id'],999),{'dev':0,'eval':1,'controlled':2}[r['split']],r['response_id']))
        jsonl(a.out/'inputs.jsonl',inp);jsonl(a.out/'outcomes.jsonl',outcomes)
        jdump(a.out/'input_manifest.json',{'raw_sha256':RAW_SHA,'canonical_sha256':CANON_SHA,'counts':COUNTS,'pilot_ids':pilot,'files':{n:fsha(a.out/n) for n in ('inputs.jsonl','outcomes.jsonl')}})
    print('PASS: exact frozen cohort verified; 2206 dev, 3887 held-out, 420 controlled; 30 dev-only pilot rows')
if __name__=='__main__':main()
