"""Checkpointed model inference. No original research paths are written."""
import argparse,hashlib,json,sqlite3,time,sys
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
MODEL='cross-encoder/nli-distilroberta-base'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows():
 m=json.loads((D/'freeze.json').read_text());p=D/'inputs.jsonl'
 assert sha(p)==m['sha256'],'input fingerprint mismatch'
 a=[json.loads(x) for x in p.read_text().splitlines()]
 assert len(a)==m['rows'];return m,a
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--device',choices=['cpu','mps'],default='cpu');ap.add_argument('--threads',type=int,default=4);ap.add_argument('--pilot',action='store_true');ap.add_argument('--offline',action='store_true');a=ap.parse_args()
 import torch,transformers
 from huggingface_hub import snapshot_download,model_info
 from transformers import AutoTokenizer,AutoModelForSequenceClassification
 torch.set_num_threads(a.threads)
 m,rr=rows(); a.out.mkdir(parents=True,exist_ok=True); receipt=a.out/'receipt.json'
 if receipt.exists():
  cfg=json.loads(receipt.read_text());rev=cfg['revision']
  assert cfg==dict(input_sha=m['sha256'],model=MODEL,revision=rev,device=a.device,torch=torch.__version__,transformers=transformers.__version__,max_length=512),'runtime/receipt mismatch'
 else:
  if a.offline:raise SystemExit('Run online staging once before --offline')
  rev=model_info(MODEL).sha
  cfg=dict(input_sha=m['sha256'],model=MODEL,revision=rev,device=a.device,torch=torch.__version__,transformers=transformers.__version__,max_length=512)
  receipt.write_text(json.dumps(cfg,indent=2))
 print('Pinned revision',rev,flush=True)
 path=snapshot_download(repo_id=MODEL,revision=rev,allow_patterns=['*.json','*.txt','*.safetensors','*.model','README.md','merges.txt','vocab.json'],local_files_only=a.offline)
 card=Path(path,'README.md').read_text()
 assert 'SNLI' in card and 'MultiNLI' in card,'training documentation changed'
 (a.out/'MODEL_CARD.md').write_text(card)
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True);mod=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,use_safetensors=True).to(a.device).eval()
 labels={str(v).lower():int(k) for k,v in mod.config.id2label.items()};assert set(labels)=={'entailment','neutral','contradiction'}
 def infer(ps,hs):
  enc=tok(ps,hs,padding=True,return_tensors='pt',truncation=False)
  if enc['input_ids'].shape[1]>512:raise ValueError('unexpected batch length')
  with torch.inference_mode():return mod(**{k:v.to(a.device) for k,v in enc.items()}).logits.softmax(-1).cpu().numpy()
 smoke=infer(['A cat is sleeping.']*2,['An animal is sleeping.','No animal is sleeping.'])
 assert smoke[0,labels['entailment']]>smoke[1,labels['entailment']],'direction/label smoke failed'
 db=sqlite3.connect(a.out/'scores.sqlite3');db.execute('CREATE TABLE IF NOT EXISTS score (id TEXT PRIMARY KEY, status TEXT NOT NULL, probs TEXT NOT NULL)');done={i for i, in db.execute('SELECT id FROM score')}
 # Freeze pilot to development natural cases only, then continue same ledger after verifying runtime.
 if a.pilot:rr=[r for r in sorted(rr,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest()) if r['split'] in ('dev','dev_overlap') and r['kind']=='natural'][:30]
 start=time.time();total=len(rr)
 batch=[];loaded=0
 def flush():
  nonlocal loaded
  if not batch:return
  ps=[];hs=[]; offsets=[]
  for r in batch:
   offsets.append(len(ps));ps.extend([r['brief']]*len(r['units']));hs.extend(r['units'])
  allp=[]
  # score in per-unit minibatches to cap memory
  for i in range(0,len(ps),a.batch):
   allp.extend(infer(ps[i:i+a.batch],hs[i:i+a.batch])[:,labels['entailment']].tolist())
  with db:
   for r,o in zip(batch,offsets):
    db.execute('INSERT INTO score VALUES (?,?,?)',(r['id'],'COMPLETE',json.dumps(allp[o:o+len(r['units'])])))
  loaded+=len(batch);batch.clear()
 for ix,r in enumerate(rr,1):
  if r['id'] not in done:
   lengths=[len(tok(r['brief'],u,truncation=False)['input_ids']) for u in r['units']]
   if max(lengths)>512:
    with db:db.execute('INSERT INTO score VALUES (?,?,?)',(r['id'],'OVERLENGTH','[]'))
   else:batch.append(r)
   if len(batch)>=8:flush()
  if ix%50==0:print(ix,'/',total,'new complete',loaded,'seconds',round(time.time()-start),flush=True)
 flush()
 print('ledger',dict(db.execute('SELECT status,count(*) FROM score GROUP BY status')),flush=True)
 if a.pilot:print('PASS: operational pilot only; resume without --pilot')
 else:
  assert db.execute('SELECT count(*) FROM score').fetchone()[0]==m['rows']
  print('PASS: all planned scores accounted for, run analyze.py')
if __name__=='__main__':main()
