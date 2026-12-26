"""Build the locked alternative-judge evaluation dataset from verified saved outputs."""
from pathlib import Path
import hashlib, json, glob, collections, csv
ROOT=Path(__file__).resolve().parents[2]
DIR=Path(__file__).resolve().parent
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
t={x['id']:x for x in read(ROOT/'raw/results_full_local/tasks.jsonl')}
st={x['id']:x for x in read(ROOT/'st/tasks.jsonl')}
pred=set(x['response_id'] for x in csv.DictReader(open(ROOT/'mainresults/heldout_predictions.csv')))
rows=[]
def add(c,r,t,p,brief,kind):
 u=t['gold_ids']; assert set(p)==set(u)
 rows.append(dict(id=c+':'+r['id'],task=c+':'+t['id'],cohort=c,split=t['split'],dataset=t['dataset'],kind=kind,brief=brief,units=[t['units'][i] for i in u],routes=[[u.index(i) for i in route] for route in t['routes']],old=[p[i] for i in u],r1=int(r['reader1']['correct']),r2=int(r['reader2']['correct']),membership=[int(i in t['pair'][kind]) for i in u] if kind in ('complete','incomplete') else None))
for f in sorted((ROOT/'raw').glob('*/response_results.jsonl')):
 for r in read(f):
  if r['kind'] not in ('natural','controlled_complete','controlled_incomplete'):continue
  if r['status']!='COMPLETE' or any(r[k+'_status']!='COMPLETE' for k in ['direct','lexical','nli','reader1','reader2','summac']):continue
  k=r['kind'].replace('controlled_','')
  if k=='natural' and r['split']=='eval':assert r['id'] in pred
  add('main',r,t[r['task_id']],r['nli']['unit_probabilities'],r['text'],k)
for r in read(ROOT/'st/results.jsonl'):
 if r['generation']['status']!='COMPLETE' or r['judge']['status']!='COMPLETE':continue
 add('struct',r,st[r['task_id']],r['judge']['unit_probabilities'],r['generation']['text'],r['kind'] if r['kind'] in ('complete','incomplete') else 'natural')
assert len({r['id'] for r in rows})==len(rows)
counts=collections.Counter((r['cohort'],r['split'],r['kind']) for r in rows)
assert counts['main','dev','natural']==2206 and counts['main','eval','natural']==3887
assert {r['id'][5:] for r in rows if r['cohort']=='main' and r['split']=='eval' and r['kind']=='natural'}==pred
assert counts['struct','eval_overlap','natural']==281 and counts['struct','dev_overlap','natural']==96
assert counts['main','eval','complete']==counts['main','eval','incomplete']==210
assert counts['struct','eval_overlap','complete']==counts['struct','eval_overlap','incomplete']==150
rows.sort(key=lambda r:r['id'])
p=DIR/'inputs.jsonl';p.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows))
m={'sha256':digest(p),'rows':len(rows),'unit_pairs':sum(len(r['units']) for r in rows),'counts':{'|'.join(k):v for k,v in sorted(counts.items())}}
(DIR/'freeze.json').write_text(json.dumps(m,indent=2));print(m)
