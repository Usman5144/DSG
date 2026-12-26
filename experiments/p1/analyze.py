"""Post-review judge sensitivity: fixed reduced-feature design for BOTH judges."""
import argparse,sqlite3,json,math,itertools,collections,hashlib
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from run import rows
SEED=20261223
def aggregate(p,rs):
 rs=list(map(set,rs)); v=[math.prod(p[j] for j in r) for r in rs]
 e=sum((-1)**(k+1)*math.prod(p[j] for j in set.union(*c)) for k in range(1,len(rs)+1) for c in itertools.combinations(rs,k))
 assert max(v)-1e-8<=e<=1-math.prod(1-x for x in v)+1e-8
 return [max(v),1-math.prod(1-x for x in v),min(1,max(0,e))]
def features(r,p):
 n=len(p); assert n<=9
 return sorted(p,reverse=True)+[0.]*(9-n)+[1.]*n+[0.]*(9-n)+[n,len(r['routes']),min(map(len,r['routes'])),len(r['brief'].split()),np.mean(p)]
def fit():return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=SEED))
def au(y,score):
 return float(roc_auc_score(y,score)) if len(set(y))==2 else None
def ci(y,a,b,claims):
 # exact weighted AUROC with claim bootstrap, grouping ties
 y=np.array(y); unique,idx=np.unique(claims,return_inverse=True);n=len(unique)
 def aucfn(s):
  o=np.argsort(s);_,k=np.unique(np.array(s)[o],return_index=True)
  def f(w):
   p=np.add.reduceat((w*y)[o],k);q=np.add.reduceat((w*(1-y))[o],k)
   return p@(q.cumsum()-.5*q)/(p.sum()*q.sum()) if p.sum()*q.sum() else np.nan
  return f
 f,g=aucfn(a),aucfn(b);rng=np.random.default_rng(SEED)
 dif=[]
 for _ in range(2000):
  w=np.bincount(rng.integers(n,size=n),minlength=n)[idx];v=g(w)-f(w)
  if np.isfinite(v):dif.append(v)
 return [float(au(y,b)-au(y,a)),*np.quantile(dif,[.025,.975]).tolist()]
def mean_ci(x):
 x=np.array(x); rng=np.random.default_rng(SEED)
 return [float(x.mean()),*np.quantile(rng.choice(x,(2000,len(x)),replace=True).mean(1),[.025,.975]).tolist()]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
 m,rr=rows()
 if a.self_test:
  scores={r['id']:('COMPLETE',r['old']) for r in rr}
 else:
  receipt=json.loads((a.out/'receipt.json').read_text());assert receipt['input_sha']==m['sha256'] and receipt['model']=='cross-encoder/nli-distilroberta-base'
  db=sqlite3.connect(f'file:{a.out/"scores.sqlite3"}?mode=ro',uri=True);scores={i:(s,json.loads(p)) for i,s,p in db.execute('SELECT id,status,probs FROM score')}
  assert set(scores)=={r['id'] for r in rr},'STOP: incomplete ledger, resume inference'
 both=[r for r in rr if scores[r['id']][0]=='COMPLETE']
 for r in both:
  p=scores[r['id']][1];assert len(p)==len(r['units']) and all(np.isfinite(v) and 0<=v<=1 for v in p)
 print('Common coverage',len(both),'/',len(rr))
 result={'status':'SIMULATED_SELF_TEST_ONLY' if a.self_test else 'COMPLETE','input_sha':m['sha256'],'planned':len(rr),'common':len(both),'attrition':dict(collections.Counter('|'.join([r['cohort'],r['split'],r['kind'],scores[r['id']][0]]) for r in rr)),'judges':{}}
 for name in ('old','alternative'):
  p=lambda r:r['old'] if name=='old' else scores[r['id']][1]
  res={};result['judges'][name]=res
  for cohort,dev,test in [('main','dev','eval'),('struct','dev_overlap','eval_overlap')]:
   d=[r for r in both if r['cohort']==cohort and r['split']==dev and r['kind']=='natural']; t=[r for r in both if r['cohort']==cohort and r['split']==test and r['kind']=='natural']
   c={};res[cohort]=c
   f=lambda q:np.array([features(r,p(r)) for r in q]);g=lambda q:np.array([aggregate(p(r),r['routes']) for r in q])
   xd,xt=f(d),f(t);ad,at=g(d),g(t)
   for rd in ('r1','r2'):
    yd=np.array([r[rd] for r in d]);yt=np.array([r[rd] for r in t]);gd=[r['task'] for r in d];gt=[r['task'] for r in t]
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(xd,yd,gd))
    pred={};devauc={};auc={}
    for j,k in enumerate(['flat','max','independent','exact']):
     x1,x2=(xd,xt) if j==0 else (np.c_[xd,ad[:,j-1]],np.c_[xt,at[:,j-1]])
     oof=np.zeros(len(d))
     for tr,va in folds:oof[va]=fit().fit(x1[tr],yd[tr]).predict_proba(x1[va])[:,1]
     devauc[k]=au(yd,oof)
     pred[k]=fit().fit(x1,yd).predict_proba(x2)[:,1];auc[k]=au(yt,pred[k])
    sel=max(['flat','max','independent'],key=devauc.get)
    c[rd]={'dev_n':len(d),'test_n':len(t),'test_claims':len(set(gt)),'dev_oof':devauc,'test_auc':auc,'selected':sel,'exact_minus_flat':ci(yt,pred['flat'],pred['exact'],gt),'exact_minus_selected':ci(yt,pred[sel],pred['exact'],gt)}
   # paired extract comparisons, leave out incomplete candidate pairs due to length
   gpair=collections.defaultdict(dict)
   for r in both:
    if r['cohort']==cohort and r['split']==test and r['kind'] in ('complete','incomplete'):gpair[r['task']][r['kind']]=r
   a1=[];diff=[]
   for pair in gpair.values():
    if len(pair)!=2:continue
    rr2=[pair['complete'],pair['incomplete']]
    z=[np.array([np.mean(p(r)),*aggregate(p(r),r['routes'])]) for r in rr2]
    delta=z[0]-z[1];a1.append(np.where(abs(delta)<=1e-12,.5,(delta>0).astype(float)))
   c['pair_preference']={'n':len(a1),**{k:mean_ci(np.array(a1)[:,i]) for i,k in enumerate(['mean','max','independent','exact'])}}
   de=[r for r in both if r['cohort']==cohort and r['split']==dev and r['membership'] is not None];te=[r for r in both if r['cohort']==cohort and r['split']==test and r['membership'] is not None]
   xd=np.concatenate([p(r) for r in de]);yd=np.concatenate([r['membership'] for r in de]);xt=np.concatenate([p(r) for r in te]);yt=np.concatenate([r['membership'] for r in te])
   cp=LogisticRegression(C=1,max_iter=3000).fit(xd[:,None],yd).predict_proba(xt[:,None])[:,1]
   c['literal_membership']={'n_dev':len(xd),'n_test':len(xt),'auroc':au(yt,xt),'brier_raw':float(np.mean((xt-yt)**2)),'brier_calibrated':float(np.mean((cp-yt)**2))}
 if a.self_test:
  assert result['judges']['old']==result['judges']['alternative'];print('PASS self-test original scores duplicated; NO alternative inference result')
 else:
  (a.out/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('Saved',a.out/'analysis.json')
if __name__=='__main__':main()
