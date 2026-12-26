"""Full controlled + natural response pipeline; no automatic paid retry."""
import argparse, collections, gc, json, os, re, sqlite3, sys, time, urllib.request, urllib.error
from pathlib import Path
from core import *
from data import prepare
MODELS={
 'judge':'MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli',
 'reader1':'FacebookAI/roberta-large-mnli',
 'reader2':'cross-encoder/nli-deberta-v3-base',
 'semantic_judge':'google/flan-t5-base',
 'summac':'tals/albert-xlarge-vitaminc-mnli',
 'bert':'FacebookAI/roberta-base',
 'generator1':'Qwen/Qwen2.5-1.5B-Instruct',
 'generator2':'HuggingFaceTB/SmolLM2-1.7B-Instruct',
}
GATEWAY=['gpt-6.2-sol','gemini-4-neon']
MAX_CALLS=1260
MAX_NEW=256
class Ledger:
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=10);self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS records(stage TEXT, key TEXT, status TEXT, data TEXT, PRIMARY KEY(stage,key))');self.db.commit()
    def get(self,stage,key):
        r=self.db.execute('SELECT status,data FROM records WHERE stage=? AND key=?',(stage,key)).fetchone()
        return None if r is None else (r[0],json.loads(r[1]))
    def put(self,stage,key,status,data):
        self.db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?,?)',(stage,key,status,stable(data)));self.db.commit()
    def all(self,stage):
        return [(k,s,json.loads(d)) for k,s,d in self.db.execute('SELECT key,status,data FROM records WHERE stage=? ORDER BY key',(stage,))]
    def reserve(self,stage,key,meta,cap):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            if self.db.execute('SELECT 1 FROM records WHERE stage=? AND key=?',(stage,key)).fetchone(): self.db.rollback();return False
            if self.db.execute('SELECT COUNT(*) FROM records WHERE stage=?',(stage,)).fetchone()[0]>=cap: raise ValueError('Global paid call cap reached')
            self.db.execute('INSERT INTO records VALUES(?,?,?,?)',(stage,key,'STARTED',stable(meta)));self.db.commit();return True
        except BaseException:self.db.rollback();raise

def model_manifest(root,mode):
    from huggingface_hub import HfApi
    import importlib.metadata as im
    path=root/'model_manifest.json'; roles={k:v for k,v in MODELS.items() if mode=='local' or not k.startswith('generator')}
    versions={k:im.version(k) for k in ('torch','transformers','numpy','scipy','scikit-learn','bert-score','rouge-score','huggingface-hub')}
    code={p.name:filehash(p) for p in Path(__file__).parent.glob('*.py')}
    if path.exists():
        m=json.loads(path.read_text())
        if m['mode']!=mode or m['roles']!=roles or m['versions']!=versions or m['code_sha256']!=code:raise ValueError('Frozen model/software/code manifest mismatch; use original environment')
        return m
    api=HfApi(); commits={k:api.model_info(v).sha for k,v in roles.items()}
    if any(not isinstance(x,str) or len(x)<20 for x in commits.values()):raise ValueError('Unresolved model revision')
    m={'mode':mode,'roles':roles,'revisions':commits,'versions':versions,'code_sha256':code,'gateway_aliases':GATEWAY if mode=='gateway' else [],'gateway_cap':MAX_CALLS if mode=='gateway' else 0,'max_new_tokens':MAX_NEW,'local_device':str(device()),'note':'Gateway identity is unauthenticated; public evaluation labels may be in pretraining.'};write_json(path,m);return m

def device():
    import torch
    if torch.backends.mps.is_available():return torch.device('mps')
    if torch.cuda.is_available():return torch.device('cuda')
    return torch.device('cpu')
def release():
    import torch
    gc.collect()
    if torch.backends.mps.is_available():torch.mps.empty_cache()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def prompt(t):
    return ('Write a concise evidence brief that would let another person assess the claim using only the supplied passages. '
            'Communicate the relevant findings faithfully, including conditions or limitations. Do not give a verdict label, use outside knowledge, or invent information. '
            'Maximum 120 words.\nClaim: '+t['claim']+'\nPassages:\n'+passage(t['units'],t['units'])+'\nEvidence brief:')

def natural_gateway(ledger,tasks):
    # No retries, no redirect of API credentials. A durable reservation happens before sending.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*a,**k):return None
    opener=urllib.request.build_opener(NoRedirect());key=os.environ.get('RELAYROUTER_API_KEY','')
    planned=len(tasks)*len(GATEWAY)
    if planned>MAX_CALLS:raise ValueError('Unexpected paid job count')
    if len(ledger.all('paid'))<planned:
        if not key:raise ValueError('RELAYROUTER_API_KEY missing')
        print(f'Full experiment: {planned} planned generation calls total; {len(ledger.all("paid"))} recorded; 256 max output tokens each. No paid reader/evaluator calls. No retries. Input tokens and actual charges vary. Confirm permission to send public dataset text to gateway and upstream providers.',flush=True)
        if input('Type APPROVE to authorize this full run: ').strip()!='APPROVE':raise SystemExit('Not authorized')
    for alias in GATEWAY:
        for t in tasks:
            k=t['id']+'|'+alias
            payload={'model':alias,'messages':[{'role':'user','content':prompt(t)}],'max_tokens':MAX_NEW}
            meta={'task_id':t['id'],'generator':alias,'request_sha256':digest(payload)}
            if not ledger.reserve('paid',k,meta,MAX_CALLS):continue
            started=time.monotonic()
            try:
                req=urllib.request.Request('https://api.relayrouter.app/v1/chat/completions',data=stable(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
                with opener.open(req,timeout=180) as f: r=json.loads(f.read())
                choice=r['choices'][0];txt=choice['message']['content'];finish=choice.get('finish_reason')
                ok=isinstance(txt,str) and bool(txt.strip()) and finish=='stop'
                ledger.put('paid',k,'COMPLETE' if ok else 'FAILED',{**meta,'text':txt if isinstance(txt,str) else '', 'finish_reason':finish,'usage':r.get('usage'),'returned_model':r.get('model'),'latency_s':time.monotonic()-started})
            except urllib.error.HTTPError as e:
                ledger.put('paid',k,'FAILED',{**meta,'error':'HTTP '+str(e.code),'latency_s':time.monotonic()-started})
                if e.code in (401,402,403,429):raise SystemExit(f'Provider HTTP {e.code}; recorded; stopping without retries.')
            except Exception as e:ledger.put('paid',k,'FAILED',{**meta,'error':type(e).__name__,'latency_s':time.monotonic()-started})
            print('Generation',alias,t['id'],ledger.get('paid',k)[0],flush=True)

def load_tok(m,role):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(m['roles'][role],revision=m['revisions'][role],trust_remote_code=False)
def natural_local(ledger,tasks,m):
    import torch
    from transformers import AutoModelForCausalLM
    for role in ('generator1','generator2'):
        alias=m['roles'][role];pending=[t for t in tasks if ledger.get('local',t['id']+'|'+alias) is None]
        if not pending:continue
        tok=load_tok(m,role);d=device();model=AutoModelForCausalLM.from_pretrained(alias,revision=m['revisions'][role],trust_remote_code=False,torch_dtype=torch.float16 if d.type!='cpu' else torch.float32).to(d).eval()
        for t in pending:
            k=t['id']+'|'+alias;beg=time.monotonic();p=prompt(t)
            # These two checkpoints provide chat templates.
            formatted=tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True)
            x=tok(formatted,return_tensors='pt',add_special_tokens=False).to(d)
            with torch.inference_mode(): out=model.generate(**x,max_new_tokens=MAX_NEW,do_sample=False,pad_token_id=tok.eos_token_id)
            tail=out[0,x['input_ids'].shape[1]:];txt=tok.decode(tail,skip_special_tokens=True).strip()
            reached_cap=len(tail)>=MAX_NEW and int(tail[-1])!=tok.eos_token_id
            ledger.put('local',k,'COMPLETE' if txt and not reached_cap else 'FAILED',{'task_id':t['id'],'generator':alias,'text':txt,'input_tokens':x['input_ids'].shape[1],'output_tokens':len(tail),'latency_s':time.monotonic()-beg,'request_sha256':digest(p),'finish_reason':'length' if reached_cap else 'stop'})
            print('Generation',role,t['id'],ledger.get('local',k)[0],flush=True)
        del model,tok;release()

def response_records(tasks,ledger,mode):
    rows=[]
    for t in tasks:
        variants=[('full_source',list(t['units'])),('no_context',[])]
        if t['pair']:
            variants.extend([('controlled_complete',t['pair']['complete']),('controlled_incomplete',t['pair']['incomplete'])])
        for kind,ids in variants:
            rows.append({'id':digest([t['id'],kind]),'task_id':t['id'],'kind':kind,'generator':None,'text':passage(ids,t['units']) if ids else 'No evidence is provided.','selected_ids':ids,'status':'COMPLETE'})
        for a in GATEWAY if mode=='gateway' else [MODELS['generator1'],MODELS['generator2']]:
            got=ledger.get('paid' if mode=='gateway' else 'local',t['id']+'|'+a)
            if got is None:raise ValueError('Generation manifest incomplete')
            status,r=got
            # STARTED after a crash is an indeterminate, never replayed paid request.
            rows.append({'id':digest([t['id'],'natural',a]),'task_id':t['id'],'kind':'natural','generator':a,'text':r.get('text',''),'status':status,'selected_ids':None})
    return rows

class NLI:
    def __init__(self,m,role):
        from transformers import AutoModelForSequenceClassification
        self.tok=load_tok(m,role);self.d=device();self.model=AutoModelForSequenceClassification.from_pretrained(m['roles'][role],revision=m['revisions'][role],trust_remote_code=False).to(self.d).eval();self.role=role
        self.idx={str(v).lower():int(k) for k,v in self.model.config.id2label.items()}
        if not {'entailment','neutral','contradiction'}<=set(self.idx):
            # Official cross-encoder card specifies [contradiction, entailment, neutral].
            if role=='reader2' and set(self.idx)=={'label_0','label_1','label_2'}:self.idx={'contradiction':0,'entailment':1,'neutral':2}
            elif role=='summac' and set(self.idx)=={'label_0','label_1','label_2'}:self.idx={'entailment':0,'contradiction':1,'neutral':2}
            elif role=='summac' and self.idx=={'supports':0,'refutes':1,'not enough info':2}:self.idx={'entailment':0,'contradiction':1,'neutral':2}
            else:raise ValueError('Unknown NLI label mapping: '+repr(self.idx))
    def probs(self,pairs):
        import torch
        out=[]
        for i in range(0,len(pairs),8):
            batch=pairs[i:i+8];a,b=zip(*batch)
            # Explicitly record truncation, do not silently treat it as valid.
            raw=self.tok(list(a),list(b),truncation=False,add_special_tokens=True);ok=[len(v)<=512 for v in raw['input_ids']]
            x=self.tok(list(a),list(b),padding=True,truncation=True,max_length=512,return_tensors='pt').to(self.d)
            with torch.inference_mode():p=self.model(**x).logits.float().softmax(dim=-1).cpu().tolist()
            for j,z in enumerate(p):out.append({k:z[v] for k,v in self.idx.items()} if ok[j] else None)
        return out

def metric_nli(ledger,tmap,rows,m):
    if all(ledger.get('nli',r['id']) is not None for r in rows if r['status']=='COMPLETE'):return
    nli=NLI(m,'judge')
    for r in rows:
        if r['status']!='COMPLETE' or ledger.get('nli',r['id']) is not None:continue
        t=tmap[r['task_id']];g=t['gold_ids']; pairs=[(r['text'],t['units'][x]) for x in g]
        # Factuality precision adaptation at sentence granularity, not official FActScore.
        claims=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',r['text']) if s.strip()]
        if len(claims)>24:ledger.put('nli',r['id'],'UNSCORABLE',{'reason':'more than 24 sentences'});continue
        source=passage(t['units'],t['units']);pairs += [(source,c) for c in claims]
        z=nli.probs(pairs)
        if any(x is None for x in z):ledger.put('nli',r['id'],'UNSCORABLE',{'reason':'NLI length exceeds 512'});continue
        p={x:v['entailment'] for x,v in zip(g,z[:len(g)])};scores=structural(t['routes'],p)
        scores['sentence_nli_precision']=sum(v['entailment'] for v in z[len(g):])/len(claims)
        scores['sentence_nli_contradiction']=sum(v['contradiction'] for v in z[len(g):])/len(claims)
        scores['word_count']=len(r['text'].split());scores['sentence_count']=len(claims)
        if r['selected_ids'] is not None:
            op={x:float(x in r['selected_ids']) for x in g};scores.update({'oracle_'+k:v for k,v in structural(t['routes'],op).items()})
        scores['unit_probabilities']=p;ledger.put('nli',r['id'],'COMPLETE',scores)
    del nli;release()

def metric_summac(ledger,tmap,rows,m):
    # SummaC-ZS's published max/mean reduction, official VitaminC checkpoint; supplied source sentence boundaries.
    pending=[r for r in rows if r['kind'] in ('natural','controlled_complete','controlled_incomplete') and r['status']=='COMPLETE' and ledger.get('summac',r['id']) is None]
    if not pending:return
    nli=NLI(m,'summac')
    for r in pending:
        t=tmap[r['task_id']];source=[t['units'][x] for x in sorted(t['units'])]
        claims=[x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+',r['text']) if x.strip()]
        if len(claims)>24:ledger.put('summac',r['id'],'UNSCORABLE',{'reason':'more than 24 sentences'});continue
        z=nli.probs([(s,c) for c in claims for s in source])
        if any(v is None for v in z):ledger.put('summac',r['id'],'UNSCORABLE',{'reason':'pair length'});continue
        groups=[z[i:i+len(source)] for i in range(0,len(z),len(source))]
        score=sum(max(x['entailment'] for x in g)-max(x['contradiction'] for x in g) for g in groups)/len(groups)
        ledger.put('summac',r['id'],'COMPLETE',{'summac_zs':score})
    del nli;release()

def metric_lexical(ledger,tmap,rows,m):
    from rouge_score import rouge_scorer
    from bert_score import BERTScorer
    from huggingface_hub import snapshot_download
    pending=[r for r in rows if r['status']=='COMPLETE' and ledger.get('lexical',r['id']) is None]
    if not pending:return
    sc=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True)
    loc=snapshot_download(m['roles']['bert'],revision=m['revisions']['bert'],allow_patterns=['*.json','*.txt','*.model','*.safetensors','pytorch_model.bin','merges.txt','vocab.json'])
    bert=BERTScorer(model_type=loc,num_layers=9,lang='en',device=str(device()),idf=False,rescale_with_baseline=False)
    tok=load_tok(m,'bert');usable=[]
    for r in pending:
        t=tmap[r['task_id']];ref=passage(t['gold_ids'],t['units'])
        if max(len(tok(ref,truncation=False)['input_ids']),len(tok(r['text'],truncation=False)['input_ids']))>512:ledger.put('lexical',r['id'],'UNSCORABLE',{'reason':'BERTScore length >512'})
        else:usable.append(r)
    pending=usable
    for i in range(0,len(pending),8):
        batch=pending[i:i+8];refs=[passage(tmap[r['task_id']]['gold_ids'],tmap[r['task_id']]['units']) for r in batch];cands=[r['text'] for r in batch]
        P,R,F=bert.score(cands,refs,batch_size=8)
        for j,r in enumerate(batch):
            q=sc.score(refs[j],cands[j])['rougeL'];ledger.put('lexical',r['id'],'COMPLETE',{'rougeL_recall':q.recall,'rougeL_f1':q.fmeasure,'bertscore_precision':float(P[j]),'bertscore_recall':float(R[j]),'bertscore_f1':float(F[j])})
    del bert;release()

def direct_judge(ledger,tmap,rows,m):
    """Adapted source-aware end-to-end sufficiency judge, not Dejl's exact fact extraction pipeline."""
    import torch
    from transformers import AutoModelForSeq2SeqLM
    pending=[r for r in rows if r['status']=='COMPLETE' and ledger.get('direct',r['id']) is None]
    if not pending:return
    role='semantic_judge';tok=load_tok(m,role);d=device();model=AutoModelForSeq2SeqLM.from_pretrained(m['roles'][role],revision=m['revisions'][role],trust_remote_code=False).to(d).eval()
    yes=tok('yes',add_special_tokens=False)['input_ids'];no=tok('no',add_special_tokens=False)['input_ids']
    if len(yes)!=1 or len(no)!=1:raise ValueError('Expected single-token yes/no labels')
    for r in pending:
        t=tmap[r['task_id']];p='Claim: '+t['claim']+'\nSource: '+passage(t['units'],t['units'])+'\nEvidence brief: '+r['text']+'\nDoes the brief communicate enough source evidence for a reader to decide the claim accurately, without material factual errors? Answer yes or no.'
        x=tok(p,return_tensors='pt',truncation=False)
        if x['input_ids'].shape[1]>1024:ledger.put('direct',r['id'],'UNSCORABLE',{'reason':'judge input >1024'});continue
        questions=[p]+['Evidence brief: '+r['text']+'\nReference statement: '+t['units'][u]+'\nDoes the evidence brief convey the entire reference statement? Answer yes or no.' for u in t['gold_ids']]
        scores=[]
        for i in range(0,len(questions),8):
            xx=tok(questions[i:i+8],padding=True,return_tensors='pt',truncation=False).to(d)
            if xx['input_ids'].shape[1]>1024:break
            dec=torch.full((xx['input_ids'].shape[0],1),model.config.decoder_start_token_id,device=d,dtype=torch.long)
            with torch.inference_mode(): z=model(**xx,decoder_input_ids=dec).logits[:,-1,[yes[0],no[0]]].float().softmax(-1)[:,0].cpu().tolist()
            scores+=z
        if len(scores)!=len(questions):ledger.put('direct',r['id'],'UNSCORABLE',{'reason':'judge input >1024'});continue
        ledger.put('direct',r['id'],'COMPLETE',{'direct_sufficiency':scores[0],'e2e_fixed_unit_coverage':sum(v>=.5 for v in scores[1:])/len(t['gold_ids'])})
    del model,tok;release()

def readers(ledger,tmap,rows,m):
    for role in ('reader1','reader2'):
        pending=[r for r in rows if r['status']=='COMPLETE' and ledger.get(role,r['id']) is None]
        if not pending:continue
        n=NLI(m,role)
        for i in range(0,len(pending),8):
            batch=pending[i:i+8];p=n.probs([(r['text'],tmap[r['task_id']]['claim']) for r in batch])
            for r,z in zip(batch,p):
                if z is None:ledger.put(role,r['id'],'UNSCORABLE',{'reason':'reader input >512'});continue
                label=max(z,key=z.get);ledger.put(role,r['id'],'COMPLETE',{'prediction':label,'probabilities':z,'correct':int(label==tmap[r['task_id']]['label'])})
        del n;release()

def export(root,tasks,rows,ledger):
    tmap={t['id']:t for t in tasks};result=[]
    for r in rows:
        t=tmap[r['task_id']];out={**r,'dataset':t['dataset'],'split':t['split'],'gold_label':t['label'],'documents':t['documents']}
        for stage in ('nli','lexical','summac','direct','reader1','reader2'):
            v=ledger.get(stage,r['id']);out[stage+'_status']=v[0] if v else 'NOT_RUN';out[stage]=v[1] if v else None
        result.append(out)
    write_jsonl(root/'response_results.jsonl',result);return result

def run(root,mode):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(root/'.run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks,ds=prepare(root);m=model_manifest(root,mode);tmap={t['id']:t for t in tasks};ledger=Ledger(root/'experiment.sqlite3')
    if mode=='gateway':natural_gateway(ledger,tasks)
    else:natural_local(ledger,tasks,m)
    rows=response_records(tasks,ledger,mode);write_jsonl(root/'response_manifest.jsonl',rows)
    for name,fn in [('NLI/CFR/structural metrics',metric_nli),('ROUGE/BERTScore',metric_lexical),('SummaC-ZS',metric_summac),('Direct sufficiency judge',direct_judge),('Independent reader checkpoints',readers)]:
        print('Executing',name,flush=True);fn(ledger,tmap,rows,m)
    results=export(root,tasks,rows,ledger)
    # Resource records are metadata only, never API keys or texts.
    resource=[]
    for k,st,rec in ledger.all('paid' if mode=='gateway' else 'local'):
        resource.append({'job':k,'status':st,**{a:b for a,b in rec.items() if a not in ('text',)}})
    write_jsonl(root/'generation_resources.jsonl',resource)
    from analysis import analyze
    analyze(results,root/'analysis');
    write_json(root/'run_manifest.json',{'dataset_manifest_sha256':filehash(root/'dataset_manifest.json'),'model_manifest_sha256':filehash(root/'model_manifest.json'),'response_manifest_sha256':filehash(root/'response_manifest.jsonl'),'response_results_sha256':filehash(root/'response_results.jsonl'),'generation_resources_sha256':filehash(root/'generation_resources.jsonl'),'analysis_files':{p.name:filehash(p) for p in sorted((root/'analysis').glob('*')) if p.is_file()},'planned_natural':len(tasks)*2,'paid_attempts':len(ledger.all('paid')),'completed_natural':sum(r['kind']=='natural' and r['status']=='COMPLETE' for r in rows)})
    print('COMPLETE. Analysis:',root/'analysis',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--mode',choices=('local','gateway'),default='local');args=a.parse_args();run(Path(args.out),args.mode)
