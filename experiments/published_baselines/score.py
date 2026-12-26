#!/usr/bin/env python3
"""Only new local inference; no reader or generator calls. Atomic SQLite checkpoints."""
import argparse,inspect,json,math,os,sqlite3,sys,time
from pathlib import Path
from prepare import fsha,jdump,require,load_jsonl
from stage import verify
SCORES={'align':['align_support','align_union_coverage'],'mini':['mini_support_mean','mini_support_min','mini_gold_unit_mean'],'bart':['bart_support','bart_union_coverage']}
def valid(values,n,method):
    vals=[float(x) for x in values];require(len(vals)==n and all(math.isfinite(x) for x in vals),'invalid model output')
    if method!='bart':require(all(0<=x<=1 for x in vals),'probability range')
    else:require(all(x<=1e-5 for x in vals),'positive BART log likelihood')
    return vals
def load_scorer(method,work,assets,device):
    import torch
    torch.manual_seed(43);torch.set_num_threads(4)
    if device=='mps':require(torch.backends.mps.is_available(),'MPS not available')
    if method=='align':
        from alignscore import AlignScore
        checkpoint=Path(assets['models'][0]['snapshot'])/'AlignScore-large.ckpt'
        model=AlignScore(model='roberta-large',batch_size=8,device=device,ckpt_path=str(checkpoint),evaluation_mode='nli_sp')
        def pair(docs,claims):return valid(model.score(contexts=docs,claims=claims),len(docs),method)
        def batch(rows):
            a=pair([r['source'] for r in rows],[r['brief'] for r in rows])
            b=pair([r['brief'] for r in rows],[r['reference'] for r in rows])
            return [dict(zip(SCORES[method],v)) for v in zip(a,b)]
    elif method=='mini':
        import spacy
        sys.path.insert(0,str(work/'code'/'mini'))
        from minicheck.minicheck import MiniCheck
        kwargs={'model_name':'flan-t5-large','cache_dir':str(work/'hf')}
        params=inspect.signature(MiniCheck).parameters
        if 'device' in params:kwargs['device']=device
        elif device!='cpu':raise RuntimeError('official MiniCheck does not expose device; use CPU from start')
        if 'batch_size' in params:kwargs['batch_size']=8
        model=MiniCheck(**kwargs)
        nlp=spacy.blank('en');nlp.add_pipe('sentencizer')
        def pair(docs,claims):
            result=model.score(docs=docs,claims=claims)
            require(isinstance(result,(tuple,list)) and len(result)>=2,'unexpected MiniCheck API')
            return valid(result[1],len(docs),method)
        def batch(rows):
            docs=[];claims=[];ns=[]
            for r in rows:
                ss=[s.text.strip() for s in nlp(r['brief']).sents if s.text.strip()]
                require(ss,'no MiniCheck sentences');ns.append((len(ss),len(r['gold_units'])))
                docs.extend([r['source']]*len(ss)+[r['brief']]*len(r['gold_units']))
                claims.extend(ss+r['gold_units'])
            vals=pair(docs,claims);out=[];i=0
            for n,k in ns:
                a=vals[i:i+n];b=vals[i+n:i+n+k];i+=n+k
                out.append(dict(zip(SCORES[method],(sum(a)/n,min(a),sum(b)/k))))
            require(i==len(vals),'MiniCheck aggregation')
            return out
    else:
        sys.path.insert(0,str(work/'code'/'bart'))
        from bart_score import BARTScorer
        model=BARTScorer(device=device,checkpoint=assets['models'][0]['snapshot'],max_length=1024)
        def pair(docs,claims):
            # The released implementation truncates at its maximum length; prohibit it here.
            for text in docs+claims:
                require(len(model.tokenizer.encode(text,add_special_tokens=True,truncation=False))<=1024,'BART input exceeds 1024 tokens')
            return valid(model.score(docs,claims,batch_size=4),len(docs),method)
        def batch(rows):
            a=pair([r['source'] for r in rows],[r['brief'] for r in rows])
            b=pair([r['brief'] for r in rows],[r['reference'] for r in rows])
            return [dict(zip(SCORES[method],v)) for v in zip(a,b)]
    return pair,batch
def main():
    p=argparse.ArgumentParser();p.add_argument('method',choices=SCORES);p.add_argument('work',type=Path);p.add_argument('--device',default='cpu',choices=['cpu','mps']);a=p.parse_args()
    work=a.work.resolve();method=a.method
    require(os.environ.get('HF_HUB_OFFLINE')=='1' and os.environ.get('TRANSFORMERS_OFFLINE')=='1','offline inference flags required')
    for token in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','GOOGLE_API_KEY','GEMINI_API_KEY','HF_TOKEN'):os.environ.pop(token,None)
    inputs=work/'inputs'/'inputs.jsonl';manifest=json.loads((work/'inputs'/'input_manifest.json').read_text())
    require(fsha(inputs)==manifest['files']['inputs.jsonl'],'input digest mismatch')
    rows=load_jsonl(inputs);require(len(rows)==6513,'input count')
    assets=verify(work/(method+'_assets.json'),work)
    db=sqlite3.connect(work/(method+'.sqlite3'))
    db.execute('CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS scores(response_id TEXT PRIMARY KEY, result TEXT NOT NULL)')
    import torch
    lock=json.dumps({'method':method,'device':a.device,'torch':torch.__version__,'inputs':fsha(inputs),'assets':fsha(work/(method+'_assets.json')),'script':fsha(Path(__file__)),'environment':fsha(work/(('legacy' if method=='align' else 'modern')+'_pip_freeze.txt')),'batch':4},sort_keys=True)
    old=db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()
    if old:require(old[0]==lock,'configuration changed after scoring; do not mix scores')
    else:db.execute('INSERT INTO metadata VALUES (?,?)',('config',lock));db.commit()
    done={r[0] for r in db.execute('SELECT response_id FROM scores')}
    require(done<={r['response_id'] for r in rows},'unknown saved row')
    remaining=[r for r in rows if r['response_id'] not in done]
    if not remaining:
        require(len(done)==6513,'completion count');print('PASS: existing completed',method,len(done));db.close();return
    pair,batch=load_scorer(method,work,assets,a.device)
    # Fixture is an operational check, not a benchmark or a model-selection test.
    t0=time.time()
    pilot=set(manifest['pilot_ids']);require(len(pilot)==30,'pilot IDs')
    checked=db.execute("SELECT value FROM metadata WHERE key='fixture'").fetchone()
    if not checked:
        d='The students are preparing for an examination in the school library.'
        a_good='The students are preparing for an examination.'
        a_bad='The students are on vacation in another country.'
        with torch.inference_mode():vv=pair([d,d],[a_good,a_bad])
        require(vv[0]>vv[1],f'fixture orientation check failed: {vv}')
        db.execute('INSERT INTO metadata VALUES (?,?)',('fixture',json.dumps(vv)));db.commit()
    for start in range(0,len(remaining),4):
        group=remaining[start:start+4]
        # Pilot is always fully committed before any nonpilot inference.
        if any(r['response_id'] in pilot for r in group) and any(r['response_id'] not in pilot for r in group):
            groups=[[r for r in group if r['response_id'] in pilot],[r for r in group if r['response_id'] not in pilot]]
        else:groups=[group]
        for g in groups:
            if any(r['response_id'] not in pilot for r in g):
                require(pilot<=done,'pilot incomplete')
            with torch.inference_mode():out=batch(g)
            require(len(out)==len(g),'batch length mismatch')
            for r,v in zip(g,out):
                require(set(v)==set(SCORES[method]),'wrong score schema')
                valid(v.values(),len(v),method)
            with db:db.executemany('INSERT INTO scores VALUES (?,?)',[(r['response_id'],json.dumps(v,allow_nan=False)) for r,v in zip(g,out)])
            before=len(done);done.update(r['response_id'] for r in g)
            if before<30<=len(done):print('PASS: dev-only pilot',method,30,'elapsed seconds',round(time.time()-t0,1),flush=True)
            if len(done)//100!=before//100 or len(done)==6513:print(method,len(done),'/ 6513; this process seconds',round(time.time()-t0,1),flush=True)
    require(len(done)==6513,'completion count');db.close();print('PASS: completed',method,len(done),flush=True)
if __name__=='__main__':main()
