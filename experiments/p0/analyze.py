"""Analyze complete frozen blind labels; no imputation of missing annotations."""
import argparse,collections,math,itertools,json
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score,roc_auc_score
from audit import jobs,frozen,load_complete,read,write
def exact(p,rs):
 return sum((-1)**(n+1)*math.prod(p[u] for u in set().union(*c)) for n in range(1,len(rs)+1) for c in itertools.combinations(rs,n))
def kappa(a,b):
 v=cohen_kappa_score(a,b);return float(v) if np.isfinite(v) else None
def agreement(a,b):return {'n':len(a),'agreement':float(np.mean(np.array(a)==np.array(b))),'kappa':kappa(a,b)}
def ci(x):
 r=np.random.default_rng(20261223);x=np.asarray(x);return [float(x.mean()),*np.quantile(r.choice(x,(2000,len(x)),replace=True).mean(1),[.025,.975]).tolist()]
def auc(y,x):
 return float(roc_auc_score(y,x)) if len(set(y))==2 else None
def run(out):
 a,k,b=frozen();A=jobs('A',out);B=jobs('B',out);C=jobs('C',out)
 dec=load_complete(out/'B_decomposer',B,'B')
 labels=[load_complete(out/('A_'+r),A,'A') for r in ('assessor1','assessor2')]
 cov=[load_complete(out/('C_'+r),C,'C') for r in ('assessor1','assessor2')]
 meta={p.name:read(p/'config.json') for p in out.iterdir() if p.is_dir() and (p/'config.json').exists()}
 for ph in ('A','C'):
  x,y=[meta[ph+'_'+q] for q in ('assessor1','assessor2')]
  assert (x['model'],x['base_url'])!=(y['model'],y['base_url']),'assessors must be distinct'
 for r in ('assessor1','assessor2'):
  x,y=meta['A_'+r],meta['C_'+r];assert (x['model'],x['base_url'])==(y['model'],y['base_url'])
 report={'status':'COMPLETE_BLIND_ASSESSMENTS','scope':'outcome-stratified audit only; not population estimates; inspect assessor provenance (LLM or human) before describing results','configs':meta,'agreement':{'verdict':agreement([labels[0][i]['verdict'] for i in a],[labels[1][i]['verdict'] for i in a])},'assessors':{}}
 for field in ('sentences','propositions'):
  v,w=[],[]
  for i in a:
   for u in cov[0][i][field]:v.append(cov[0][i][field][u]);w.append(cov[1][i][field][u])
  report['agreement'][field]=agreement(v,w)
 # Reference mapping preserved in frozen input. Use same ordered unit coordinates as audit.py.
 import hashlib
 def ref(t):return 'R'+hashlib.sha256(('DSG-audit-reference:'+t).encode()).hexdigest()[:16]
 def warranted(x,i):return int(x['verdict']=={'entailment':'support','contradiction':'refute'}[k[i]['gold_label']])
 natural=[i for i in a if k[i]['kind']=='natural'];assert len(natural)==120
 for n,(lab,cover) in enumerate(zip(labels,cov),1):
  rr={};report['assessors'][str(n)]=rr
  strata=collections.defaultdict(list)
  for i,t in k.items():
   score=exact(t['p'],[set(x) for x in t['routes']])
   if i in natural:s=('high' if score>=.95 else 'low')+'_'+('correct' if t['reader1']['correct'] else 'incorrect')
   else:s=t['cohort']+'_'+t['kind'].replace('controlled_','')
   strata[s].append(i)
  rr['strata']={}
  for s,ids in strata.items():
   rr['strata'][s]={'n':len(ids),'verdicts':dict(collections.Counter(lab[i]['verdict'] for i in ids)),'gold_justified':sum(warranted(lab[i],i) for i in ids),'r1_correct_without_justification':sum(k[i]['reader1']['correct'] and not warranted(lab[i],i) for i in ids),'r2_correct_without_justification':sum(k[i]['reader2']['correct'] and not warranted(lab[i],i) for i in ids)}
  rr['extract_pair_justification']={}
  for c in ('main','overlap'):
   g=collections.defaultdict(dict)
   for i,t in k.items():
    if t['cohort']==c and t['kind']!='natural':g[t['task_id']][t['kind'].replace('controlled_','')]=warranted(lab[i],i)
   assert len(g)==20 and all(set(v)=={'complete','incomplete'} for v in g.values())
   rr['extract_pair_justification'][c]={'n':len(g),'complete_minus_incomplete_ci95':ci([v['complete']-v['incomplete'] for v in g.values()])}
  # Fair matched binary unit judgments; fixed decomposition, no use of benchmark labels in coverage.
  rr['natural_binary_comparison']={}
  for uncertain in (0,1):
   dat=[]
   for i in natural:
    t=k[i];de=dec[ref(t['task_id'])]
    if any(x['status']!='adequate' for x in de['routes']):continue
    # use only claims whose reference routes passed the separate decomposition judgment
    u=sorted(b[t['task_id']]['reference_units'])
    rs=[[str(u.index(j)) for j in rt] for rt in t['routes']]
    conv=lambda s:1 if s=='present' else uncertain if s=='uncertain' else 0
    sen={q:conv(v) for q,v in cover[i]['sentences'].items()};pr={q:conv(v) for q,v in cover[i]['propositions'].items()}
    rp=[q['pids'] for q in de['routes']]
    dat.append([warranted(lab[i],i),k[i]['reader1']['correct'],k[i]['reader2']['correct'],np.mean(list(sen.values())),exact(sen,rs),np.mean(list(pr.values())),exact(pr,rp),np.mean(list(t['p'].values())),exact(t['p'],t['routes'])])
   x=np.array(dat);metrics={}
   if len(dat):
    for j,y in enumerate(['semantic_gold_justified','r1_correct','r2_correct']):
     metrics[y]={nm:auc(x[:,j],x[:,q]) for q,nm in enumerate(['binary_sentence_flat','binary_sentence_route','binary_proposition_flat','binary_proposition_route','old_soft_flat','old_soft_route'],3)}
   rr['natural_binary_comparison'][str(uncertain)]={'n':len(dat),'excluded_reference_route_uncertainty_or_inadequacy':120-len(dat),'auc_descriptive_only':metrics}
 write(out/'semantic_analysis.json',report);print('PASS: complete annotations analyzed',out/'semantic_analysis.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
