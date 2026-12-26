from pathlib import Path
import numpy as np,pandas as pd,json,itertools
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
base=Path(__file__).parent
a=json.loads((base/'extracts.json').read_text())
def xy(split):
 rows=[x for x in a if x[1]==split]
 return np.concatenate([x[3] for x in rows]),np.concatenate([x[4] for x in rows])
x,y=xy('dev'); model=LogisticRegression(C=1,solver='lbfgs',tol=1e-10).fit(x[:,None],y)
def cal(x):return model.predict_proba(np.array(x)[:,None])[:,1]
z,w=xy('eval')
print('dev/test units',len(x),len(z),'Brier',np.mean((z-w)**2),np.mean((cal(z)-w)**2))
def scores(p,r):
 prod=lambda route: np.prod([p[i] for i in route])
 return np.array([max(map(prod,r)),sum((-1)**(n+1)*prod(set().union(*c)) for n in range(1,len(r)+1) for c in itertools.combinations(r,n))])
for f in (np.array,cal):
 d={(i,k):scores(f(p),r) for i,s,k,p,_,r in a if s=='eval'}
 g=np.array([v-d[i,'incomplete'] for (i,k),v in d.items() if k=='complete'])
 print('product/exact wins', (g>1e-12).sum(0),'ties',(abs(g)<=1e-12).sum(0))
p=pd.read_csv(base/'panel.csv',float_precision='round_trip')
rng=np.random.default_rng(20261222)
for rd,q in p.groupby('reader'):
 for label,h in [('FEVER',q[q.dataset=='fever']),('SciFact',q[q.dataset=='scifact']),('local',q[q.local])]:
  ids,idx=np.unique(h.task_id,return_inverse=True)
  y=h.correct.to_numpy(); n=len(ids)
  def auc(s):
   o=np.argsort(s);_,starts=np.unique(s[o],return_index=True)
   def run(weights):
    pos=np.add.reduceat((weights*y)[o],starts); neg=np.add.reduceat((weights*(1-y))[o],starts)
    return pos@(neg.cumsum()-.5*neg)/(pos.sum()*neg.sum())
   return run
  flat=auc(h.learned_flat.to_numpy());exact=auc(h.learned_dsg.to_numpy())
  def diff(m):return exact(m[idx])-flat(m[idx])
  v=[diff(np.bincount(rng.integers(n,size=n),minlength=n)) for _ in range(2000)]
  print(rd,label,len(h),n,diff(np.ones(n)),np.quantile(v,[.025,.975]))
pairs=pd.read_csv(base/'pairs.csv')
for c,q in pairs.groupby('cohort'):
 restricted=q[q.claim_token_recall_complete<=q.claim_token_recall_incomplete]
 print(c,len(q),'R1/R2 gains',q[['reader1','reader2']].mean().values,'lexical subset',len(restricted),restricted[['reader1','reader2']].mean().values)
 assert len(q)=={'main':210,'overlap':150}[c]
assert len(z)==1680 and len(x)==848 and len(p)==7774
