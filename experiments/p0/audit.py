"""Local coordinator. Network calls only if user explicitly runs score with configured endpoint.
Each phase sends only blinded inputs, never the private mapping/benchmark labels.
"""
import argparse,csv,json,hashlib,os,random,time,urllib.request,collections,math,itertools
from pathlib import Path
D=Path(__file__).resolve().parent; F=D/'frozen'
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def frozen():
 for n,h in read(F/'SHA256.json').items():assert sha((F/n).read_bytes())==h,n
 a={r['audit_id']:{k:r[k] for k in ('audit_id','claim','brief')} for r in csv.DictReader(open(F/'BLIND_verdicts.csv'))}
 k={r['audit_id']:r for r in read(F/'PRIVATE_key.json')}
 b=read(F/'REFERENCE_decomposition.json');assert set(a)==set(k) and len(a)==200
 return a,k,b
PROMPTS={
'A':'''Read ONLY the claim and brief. Do not use outside factual knowledge, browse, infer source or benchmark labels, or assume a claim is true. Classify the verdict warranted by the brief: support, refute, abstain (not enough evidence), ambiguous (conflict or ambiguity). Identify decisive propositions grounded in the brief; quote or faithfully paraphrase. Treat explicit ungrounded verdict assertions as insufficient. Do not guess. Output JSON object {"rows":[{"id":"...","verdict":"support|refute|abstain|ambiguous","decisive":["..."],"explanation":"...","confidence":"high|medium|low"}]} with every supplied ID exactly once.''',
'B':'''You see claim, reference sentences, and alternative annotated groups, but no brief or benchmark verdict. For each given route identify the minimal jointly required claim-relevant propositions its sentences express; keep references to unit indices. Do not fabricate missing premises; if a reference route itself is inadequate, explicitly flag it. Reuse proposition IDs across routes when semantically identical. Include all routes even when inadequate. Output JSON {"rows":[{"id":"...","propositions":[{"pid":"P1","text":"...","units":[0]}],"routes":[{"route_index":0,"status":"adequate|inadequate|uncertain","pids":["P1"],"notes":"..."}]}]}. Each route must have at least one proposition and refer only to propositions supported by that route's units. Preserve coreference and necessary qualifiers; mark incidental details in notes. Every input claim exactly once.''',
'C':'''Read the claim and brief only to assess evidence coverage. Given reference sentences and the fixed claim-critical propositions, independently classify whether each whole sentence or proposition is entailed by the brief (present), not adequately conveyed (absent), contradicted, or uncertain. Do not use outside knowledge, benchmark gold, or the fact a proposition came from a route as proof of coverage. Omission of incidental details can make whole-sentence coverage absent while proposition coverage is present. Output {"rows":[{"id":"...","sentences":{"0":"present|absent|contradicted|uncertain"},"propositions":{"P1":"present|absent|contradicted|uncertain"},"notes":"..."}]}. Include every ID, every listed unit and every proposition exactly once.'''
}
def jobs(phase,out):
 a,k,b=frozen()
 if phase=='A':return [{'id':i,'claim':r['claim'],'brief':r['brief']} for i,r in sorted(a.items())]
 # blind identifiers for reference tasks, no benchmark task ID exposed
 d={}
 for t,r in b.items():
  uid=sorted(r['reference_units']);j='R'+sha(('DSG-audit-reference:'+t).encode())[:16]
  d[t]={'id':j,'claim':r['claim'],'reference_sentences':{str(i):r['reference_units'][u] for i,u in enumerate(uid)},'routes':[[uid.index(u) for u in g] for g in r['routes']]}
 if phase=='B':return sorted(d.values(),key=lambda r:r['id'])
 # Phase B must be complete and frozen before C
 dec=load_complete(out/'B_decomposer',list(d.values()),'B')
 result=[]
 for i,r in sorted(a.items()):
  j=d[k[i]['task_id']];x=dec[j['id']]
  result.append(dict(id=i,claim=r['claim'],brief=r['brief'],reference_sentences=j['reference_sentences'],propositions=x['propositions']))
 return result
def validate(phase,job,rec):
 assert rec['id']==job['id']
 if phase=='A':
  assert rec['verdict'] in ('support','refute','abstain','ambiguous')
  assert rec['confidence'] in ('high','medium','low') and isinstance(rec['decisive'],list) and all(isinstance(z,str) and z.strip() for z in rec['decisive'])
  assert isinstance(rec['explanation'],str) and rec['explanation'].strip()
  if rec['verdict'] in ('support','refute'):assert rec['decisive'],'missing decisive propositions'
 elif phase=='B':
  p={x['pid']:x for x in rec['propositions']};assert p and len(p)==len(rec['propositions'])
  rr={r['route_index']:r for r in rec['routes']};assert len(rr)==len(rec['routes'])==len(job['routes']) and set(rr)==set(range(len(job['routes'])))
  for x in p.values():assert isinstance(x['pid'],str) and x['pid'] and x['text'].strip() and x['units'] and set(x['units'])<=set(map(int,job['reference_sentences']))
  used=set()
  for i,r in rr.items():
   assert r['status'] in ('adequate','inadequate','uncertain') and r['pids'] and len(set(r['pids']))==len(r['pids']) and set(r['pids'])<=set(p)
   # shared proposition may have provenance from several routes but each route must contain supporting unit(s)
   for pid in r['pids']:assert set(p[pid]['units'])&set(job['routes'][i])
   used.update(r['pids'])
  assert used==set(p),'unassigned propositions'
 else:
  assert set(rec['sentences'])==set(job['reference_sentences']) and set(rec['propositions'])=={x['pid'] for x in job['propositions']}
  assert set(rec['sentences'].values())|set(rec['propositions'].values()) <= {'present','absent','contradicted','uncertain'}
  assert isinstance(rec['notes'],str)
def load_complete(folder,js,phase):
 records={}
 for p in sorted(folder.glob('batch_*.json')):
  for r in read(p)['rows']:
   assert r['id'] not in records;records[r['id']]=r
 assert set(records)=={j['id'] for j in js},f'Incomplete {folder}: {len(records)}/{len(js)}'
 for j in js:validate(phase,j,records[j['id']])
 return records
def run(a):
 js=jobs(a.phase,a.out)
 # phase C follows frozen independent phase A and reference decomposition
 if a.phase=='C':
  for q in ('A_assessor1','A_assessor2'):load_complete(a.out/q,jobs('A',a.out),'A')
 r=random.Random(271828+(1 if a.role=='assessor1' else 2));r.shuffle(js)
 folder=a.out/(a.phase+'_'+a.role);folder.mkdir(parents=True,exist_ok=True)
 endpoint=os.environ.get('DSG_AUDIT_BASE_URL','').rstrip('/');key=os.environ.get('DSG_AUDIT_API_KEY','')
 assert endpoint.startswith('https://') and key,'configure HTTPS endpoint and API key in environment'
 config={'phase':a.phase,'role':a.role,'model':a.model,'base_url':endpoint,'batch':a.batch,'max_tokens':a.max_tokens,'prompt_sha':sha(PROMPTS[a.phase].encode()),'jobs_sha':sha(json.dumps(js,sort_keys=True).encode())}
 cp=folder/'config.json'
 if cp.exists():assert read(cp)==config,'configuration mismatch: separate output needed'
 else:write(cp,config)
 # Actual independent endpoints/models must be distinct for A and C assessors.
 for op in (a.out/(a.phase+'_'+('assessor2' if a.role=='assessor1' else 'assessor1'))/'config.json',):
  if op.exists() and a.role!='decomposer':assert read(op)['model']!=a.model or read(op)['base_url']!=endpoint,'choose a distinct assessor model'
 if a.phase=='C':
  prev=read(a.out/('A_'+a.role)/'config.json');assert (prev['model'],prev['base_url'])==(a.model,endpoint),'use same assessor configuration for C'
 count=0
 for i in range(0,len(js),a.batch):
  subset=js[i:i+a.batch];p=folder/f'batch_{i//a.batch:04}.json'
  if p.exists():
   data=read(p);mapping={r['id']:r for r in data['rows']};assert len(mapping)==len(subset)==len(data['rows'])
   for j in subset:validate(a.phase,j,mapping[j['id']])
   continue
  if a.limit is not None and count>=a.limit:break
  payload=dict(model=a.model,messages=[dict(role='system',content=PROMPTS[a.phase]),dict(role='user',content=json.dumps(subset,ensure_ascii=False))],temperature=0,max_tokens=a.max_tokens)
  req=urllib.request.Request(endpoint+'/chat/completions',data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
  # No silent retries, cap changes, or fallback model. Failed batch remains uncommitted.
  with urllib.request.urlopen(req,timeout=180) as f:resp=json.load(f)
  choice=resp['choices'][0];assert choice['finish_reason']=='stop','incomplete response; stop and inspect'
  s=choice['message']['content'].strip()
  if s.startswith('```'):
   s=s.split('\n',1)[1].rsplit('```',1)[0]
  data=json.loads(s);mapping={r['id']:r for r in data['rows']};assert len(mapping)==len(subset)==len(data['rows'])
  for j in subset:validate(a.phase,j,mapping[j['id']])
  write(p,{'rows':data['rows'],'reported_model':resp.get('model'),'usage':resp.get('usage'),'response_sha':sha(s.encode())})
  count+=1;print(a.phase,a.role,i+len(subset),'/',len(js),flush=True)
 print('New batches:',count,'existing:',len(list(folder.glob('batch_*.json'))),'planned:',math.ceil(len(js)/a.batch))
def export(a):
 js=jobs(a.phase,a.out);p=a.out/('BLIND_'+a.phase+'.json');p.parent.mkdir(parents=True,exist_ok=True);write(p,js);print(p,len(js))
def ingest(a):
 js=jobs(a.phase,a.out);data=read(a.file);mp={r['id']:r for r in data['rows']};assert set(mp)=={r['id'] for r in js} and len(mp)==len(data['rows'])
 for j in js:validate(a.phase,j,mp[j['id']])
 folder=a.out/(a.phase+'_'+a.role);folder.mkdir(parents=True,exist_ok=True);assert not list(folder.glob('batch_*.json'))
 write(folder/'batch_0000.json',data);write(folder/'config.json',{'phase':a.phase,'role':a.role,'model':a.model,'base_url':'manual','source_sha':sha(a.file.read_bytes())})
 print('PASS imported complete blind annotations')
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['score','export','ingest']);p.add_argument('--phase',choices=list(PROMPTS),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--role',choices=['assessor1','assessor2','decomposer']);p.add_argument('--model');p.add_argument('--batch',type=int,default=4);p.add_argument('--max-tokens',type=int,default=4096);p.add_argument('--limit',type=int,help='maximum NEW batches, explicit cost control');p.add_argument('--file',type=Path);a=p.parse_args()
 assert a.batch>0
 if a.action!='export':
  assert a.model and a.role and (a.role=='decomposer')==(a.phase=='B')
 {'score':run,'export':export,'ingest':ingest}[a.action](a)
if __name__=='__main__':main()
