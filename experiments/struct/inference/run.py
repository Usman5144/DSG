#!/usr/bin/env python3
"""DSG-STRUCT local checkpointed inference. No network, no original database writes."""
import argparse, gc, hashlib, json, math, os, pathlib, sqlite3, sys, time, zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
TASK_SHA='389c6e49f059c37080cbae22f38b93682ca711aece022aae8276beb90c406a22'
ORIG_SHA='fc9b9a5eae0eb914385eb1abcfacc4ab88f06997bee0031e6ee5b7f22a52ed1e'
MODELS={
 'qwen':('Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306'),
 'smol':('HuggingFaceTB/SmolLM2-1.7B-Instruct','31b70e2e869a7173562077fd711b654946d38674'),
 'judge':('MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli','b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7'),
 'reader1':('FacebookAI/roberta-large-mnli','2a8f12d27941090092df78e4ba6f0928eb5eac98'),
 'reader2':('cross-encoder/nli-deberta-v3-base','6c749ce3425cd33b46d187e45b92bbf96ee12ec7')}
KINDS=('complete','incomplete','qwen','smol')
def require(x,m):
    if not x:raise RuntimeError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stable(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False)
def get_tasks():
    p=HERE/'tasks.jsonl';require(sha(p)==TASK_SHA,'frozen task digest mismatch')
    t=[json.loads(x) for x in p.read_text().splitlines()];require(len(t)==258,'cohort count')
    return t
def resolve_models(project):
    from huggingface_hub import snapshot_download
    result={};roots=[project,project.parent,Path.home()/'.cache/huggingface',Path.home()/'Library/Caches/huggingface']
    for e in ('HF_HOME','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE','TRANSFORMERS_CACHE'):
        if os.environ.get(e):roots.append(Path(os.environ[e]).expanduser())
    missing={}
    for role,(name,rev) in MODELS.items():
        try:
            p=Path(snapshot_download(name,revision=rev,local_files_only=True))
            require(p.name==rev and (p/'config.json').is_file(),'invalid snapshot')
            result[role]=str(p.resolve());continue
        except Exception:missing[role]=(name,rev)
    if missing:
        dirs={'models--'+name.replace('/','--'):(role,rev) for role,(name,rev) in missing.items()}
        for root in dict.fromkeys(roots):
            if not root.exists():continue
            for base,children,files in os.walk(root,followlinks=False):
                for child in list(children):
                    if child in dirs:
                        role,rev=dirs[child];p=Path(base)/child/'snapshots'/rev
                        if (p/'config.json').is_file():result[role]=str(p.resolve())
                children[:]=[c for c in children if c not in {'.venv','modern','legacy','align_compat','downloads','blobs','snapshots','__pycache__','python','uv-cache','bootstrap','.git','node_modules'} and not c.startswith('models--')]
        missing=set(MODELS)-result.keys()
        require(not missing,'Missing pinned local checkpoints: '+str(sorted(missing))+'; no download attempted')
    for role,p in result.items():print('PASS local pinned',role,p,flush=True)
    return result
def labelmap(config):
    m={}
    for i,v in config.id2label.items():
        n=str(v).lower().strip()
        require(n in ('entailment','contradiction','neutral'),f'Unexpected NLI label {v}')
        m[int(i)]=n
    require(set(m.values())=={'entailment','contradiction','neutral'},'Invalid NLI label map');return m
def get(db,stage,ident):
    r=db.execute('select result from ledger where stage=? and id=?',(stage,ident)).fetchone()
    return json.loads(r[0]) if r else None
def put(db,stage,ident,result):
    with db:db.execute('insert into ledger values (?,?,?)',(stage,ident,stable(result)))
def text_for(t,kind):return '\n'.join(t['units'][u] for u in sorted(t['pair'][kind]))
def source_for(t):return '\n'.join(t['units'][u] for u in sorted(t['units']))
def response_id(t,k):return t['id']+'|'+k
def prompt(t):
    return ('Write a concise evidence brief of at most 120 words for the following claim. Use only the supplied source text. Preserve evidence needed to assess the claim; do not explicitly state a verdict, label, or add unsupported facts. Return only the brief.\n\nClaim: '+t['claim']+'\n\nSource:\n'+source_for(t))
def pair_scores(model,tok,pairs,device,torch,mapping):
    result=[]
    for i in range(0,len(pairs),4):
        b=pairs[i:i+4]
        enc=tok([x[0] for x in b],[x[1] for x in b],padding=True,truncation=False,return_tensors='pt')
        # No silent truncation. Original source cap designed for short inputs.
        limit=min(512,int(getattr(model.config,'max_position_embeddings',512)))
        if enc['input_ids'].shape[1]>limit:
            if len(b)>1:
                for p in b:result.extend(pair_scores(model,tok,[p],device,torch,mapping))
                continue
            result.append(None);continue
        with torch.inference_mode():
            prob=model(**{k:v.to(device) for k,v in enc.items()}).logits.float().softmax(-1).cpu().tolist()
        for p in prob:
            require(len(p)==3 and all(math.isfinite(x) for x in p),'nonfinite NLI output')
            result.append({mapping[i]:x for i,x in enumerate(p)})
    return result
def unload(model,tok,torch,device):
    # caller removes references before this helper is invoked
    gc.collect()
    if device=='mps':torch.mps.empty_cache()
def run_generation(role,tasks,paths,db,device,torch):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    pending=[t for t in tasks if get(db,'generation',response_id(t,role)) is None]
    if not pending:return
    tok=AutoTokenizer.from_pretrained(paths[role],local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(paths[role],local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32).to(device).eval()
    for i,t in enumerate(pending,1):
        p=prompt(t)
        ids=tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True)
        inp=tok(ids,return_tensors='pt',add_special_tokens=False)
        require(inp['input_ids'].shape[1]<2048,'Unexpected long prompt')
        with torch.inference_mode():
            out=model.generate(**{k:v.to(device) for k,v in inp.items()},do_sample=False,max_new_tokens=256,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        tail=out[0,inp['input_ids'].shape[1]:].tolist()
        text=tok.decode(tail,skip_special_tokens=True).strip()
        eos=model.generation_config.eos_token_id
        endings=set(eos if isinstance(eos,list) else [eos])
        finished=bool(tail and tail[-1] in endings)
        status='COMPLETE' if text and finished else ('FAILED_LENGTH' if len(tail)>=256 else 'FAILED_EMPTY_OR_FINISH')
        put(db,'generation',response_id(t,role),{'status':status,'text':text,'new_tokens':len(tail),'words':len(text.split())})
        if i%10==0 or i==len(pending):print('generation',role,i,'/',len(pending),flush=True)
    del model,tok;unload(None,None,torch,device)
def run_nli(role,tasks,paths,db,device,torch):
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    pending=[]
    for t in tasks:
        for k in KINDS:
            ident=response_id(t,k)
            g=get(db,'generation',ident);require(g is not None,'generation missing')
            if get(db,role,ident) is None:
                if g['status']!='COMPLETE':put(db,role,ident,{'status':'SKIP_GENERATION_FAILED'})
                else:pending.append((t,k,ident,g['text']))
    if not pending:return
    tok=AutoTokenizer.from_pretrained(paths[role],local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(paths[role],local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32).to(device).eval()
    mapping=labelmap(model.config)
    for i,(t,k,ident,text) in enumerate(pending,1):
        if role=='judge':
            gold=t['gold_ids'];sentences=[s.strip() for s in __import__('re').split(r'(?<=[.!?])\s+|\n+',text) if s.strip()]
            pairs=[(text,t['units'][g]) for g in gold]+[(source_for(t),s) for s in sentences]
            vals=pair_scores(model,tok,pairs,device,torch,mapping)
            if any(v is None for v in vals):r={'status':'UNSCORABLE_LENGTH'}
            else:r={'status':'COMPLETE','unit_probabilities':dict(zip(gold,[v['entailment'] for v in vals[:len(gold)]])),'support_mean':sum(v['entailment'] for v in vals[len(gold):])/len(sentences)}
        else:
            vals=pair_scores(model,tok,[(text,t['claim'])],device,torch,mapping)
            if vals[0] is None:r={'status':'UNSCORABLE_LENGTH'}
            else:
                v=vals[0];pred=max(v,key=v.get)
                r={'status':'COMPLETE','probabilities':v,'prediction':pred,'correct':int(pred==t['label'])}
        put(db,role,ident,r)
        if i%20==0 or i==len(pending):print(role,i,'/',len(pending),flush=True)
    del model,tok;unload(None,None,torch,device)
def execute(tasks,paths,db,device,torch):
    for t in tasks:
        for k in ('complete','incomplete'):
            ident=response_id(t,k)
            if get(db,'generation',ident) is None:
                txt=text_for(t,k);put(db,'generation',ident,{'status':'COMPLETE','text':txt,'words':len(txt.split())})
    for role in ('qwen','smol'):run_generation(role,tasks,paths,db,device,torch)
    for role in ('judge','reader1','reader2'):run_nli(role,tasks,paths,db,device,torch)
def main():
    a=argparse.ArgumentParser();a.add_argument('--project',type=Path,default=Path.home()/'ACL2027/DSG/DSG_FULL_STUDY');a.add_argument('--device',choices=['mps','cpu'],default='mps');a.add_argument('--pilot-only',action='store_true');args=a.parse_args()
    for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'):os.environ[k]='1'
    for k in ('HF_TOKEN','OPENAI_API_KEY','RELAYROUTER_API_KEY','ANTHROPIC_API_KEY','GOOGLE_API_KEY','GEMINI_API_KEY'):os.environ.pop(k,None)
    import torch,transformers
    require(args.device!='mps' or torch.backends.mps.is_available(),'MPS unavailable; use explicit --device cpu BEFORE first scoring if needed')
    torch.manual_seed(43);torch.set_num_threads(4)
    tasks=get_tasks();project=args.project.resolve();require(sha(project/'results_full_local/tasks.jsonl')==ORIG_SHA,'original frozen manifest changed')
    work=project/'results_dsg_struct_v1';work.mkdir(exist_ok=True)
    # flock releases automatically when the process stops (including Ctrl+C).
    import fcntl
    lock=(work/'run.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    paths=resolve_models(project)
    config={'tasks':TASK_SHA,'script':sha(Path(__file__)),'device':args.device,'models':MODELS,'paths':paths,'torch':torch.__version__,'transformers':transformers.__version__,'prompt':'DSG-STRUCT v1; greedy; max_new_tokens=256'}
    db=sqlite3.connect(work/'checkpoint.sqlite3')
    db.execute('create table if not exists meta(key text primary key,value text not null)')
    db.execute('create table if not exists ledger(stage text,id text,result text,primary key(stage,id))')
    prev=db.execute("select value from meta where key='config'").fetchone()
    if prev:require(prev[0]==stable(config),'Frozen runtime configuration changed; do not mix rows')
    else:
        with db:db.execute('insert into meta values (?,?)',('config',stable(config)))
    pilot=[]
    for label in ('entailment','contradiction'):pilot.extend([t for t in tasks if t['split']=='dev_overlap' and t['label']==label][:2])
    require(len(pilot)==4,'pilot count')
    execute(pilot,paths,db,args.device,torch)
    for t in pilot:
        for role in ('judge','reader1','reader2'):
            for kind in ('complete','incomplete'):
                require(get(db,role,response_id(t,kind))['status']=='COMPLETE','Dev pilot control technical failure')
    for kind in ('qwen','smol'):
        complete=[t for t in pilot if get(db,'generation',response_id(t,kind))['status']=='COMPLETE']
        require(len(complete)>=3,f'Dev pilot {kind}: fewer than 3/4 completed. No held-out inference authorized.')
        for t in complete:
            for role in ('judge','reader1','reader2'):
                require(get(db,role,response_id(t,kind))['status']=='COMPLETE','Dev pilot natural technical failure')
        print('PASS pilot',kind,len(complete),'/ 4 completed',flush=True)
    print('PASS: development-only operational pilot (4 claims, frozen model revisions)',flush=True)
    if args.pilot_only:return
    execute(tasks,paths,db,args.device,torch)
    results=[]
    for t in tasks:
        for k in KINDS:
            ident=response_id(t,k);r={s:get(db,s,ident) for s in ('generation','judge','reader1','reader2')}
            require(all(v is not None for v in r.values()),'Missing checkpoint')
            results.append(dict(id=ident,task_id=t['id'],split=t['split'],kind=k,**r))
    payload=''.join(stable(r)+'\n' for r in results).encode()
    out=Path.home()/'Downloads/DSG_STRUCT_INFERENCE_RESULTS.zip'
    # Atomic export; a completed repeat must not redo any model inference.
    tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('results.jsonl',payload);z.writestr('config.json',stable(config));z.writestr('tasks.jsonl',(HERE/'tasks.jsonl').read_bytes());z.writestr('freeze.json',(HERE/'freeze.json').read_bytes())
        z.writestr('receipt.json',stable({'result_rows':len(results),'sha256':hashlib.sha256(payload).hexdigest(),'planned':1032}))
    tmp.replace(out)
    print('PASS: exported',len(results),'planned records (failures retained)',out,'SHA256:',sha(out),flush=True)
if __name__=='__main__':main()
