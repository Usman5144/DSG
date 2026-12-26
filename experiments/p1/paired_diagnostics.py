"""Post-review paired extract diagnostics; no inference or score modification."""
import json, sqlite3, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'final_strength'/'p1'))
from analyze import aggregate,mean_ci
from run import rows
base=Path(__file__).resolve().parent
m, rr=rows()
db=sqlite3.connect(f'file:{base/"scores_export.sqlite3"}?mode=ro',uri=True)
scores={i:(s,json.loads(p)) for i,s,p in db.execute('select id,status,probs from score')}
assert len(scores)==m['rows']
out={}
for cohort,split in [('main','eval'),('struct','eval_overlap')]:
    pairs=collections.defaultdict(dict)
    for r in rr:
        if r['cohort']==cohort and r['split']==split and r['kind'] in ('complete','incomplete'):
            assert scores[r['id']][0]=='COMPLETE'
            pairs[r['task']][r['kind']]=r
    judgments={}
    for judge in ['old','alternative']:
        vals=[]
        for pair in pairs.values():
            assert set(pair)=={'complete','incomplete'}
            vectors=[]
            for kind in ('complete','incomplete'):
                r=pair[kind];p=r['old'] if judge=='old' else scores[r['id']][1]
                vectors.append([np.mean(p),*aggregate(p,r['routes'])])
            d=np.asarray(vectors[0])-np.asarray(vectors[1])
            vals.append(np.where(abs(d)<=1e-12,.5,(d>0).astype(float)))
        judgments[judge]=np.asarray(vals)
    out[cohort]={'n':len(pairs),'alternative_minus_old_exact':mean_ci(judgments['alternative'][:,3]-judgments['old'][:,3])}
    for j,x in judgments.items():
        out[cohort][j]={f'exact_minus_{k}':mean_ci(x[:,3]-x[:,i]) for i,k in enumerate(['mean','max','independent'])}
(base/'paired_diagnostics.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
