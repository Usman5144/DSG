#!/usr/bin/env python3
"""Offline audit and prespecified STRUCT analysis; no inference or network."""
import collections, hashlib, itertools, json, math, re, random, sys, zipfile
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
SEED=20261220
TASKSHA='389c6e49f059c37080cbae22f38b93682ca711aece022aae8276beb90c406a22'
SCRIPT_SHA='e619f4848a8792ee297867e181e6aa752aab9cdccc462997f9c7dec598200f28'
ARCHIVE_SHA='0b14b80fac0810f138ae322814a5ac084ab5811c0684dd44ba7b9f8eb14cbefe'
KINDS=('complete','incomplete','qwen','smol')
MODELS=('flat','max_route','naive_union','exact')
def sha(b):return hashlib.sha256(b).hexdigest()
def model():return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=SEED))
def read(z,n):return json.loads(z.read(n))
def lines(b):return [json.loads(x) for x in b.splitlines()]
def auc(y,s):return float(roc_auc_score(y,s)) if len(set(y))==2 else None
def metrics(y,s):
    return {'auroc':auc(y,s),'auprc':float(average_precision_score(y,s)) if sum(y)>0 else None,'brier':float(brier_score_loss(y,s))}
def exact(p,rs):
    # inclusion-exclusion of route events, each distinct unit multiplied once.
    v=0.
    for k in range(1,len(rs)+1):
        for subset in itertools.combinations(rs,k):
            u=set.union(*subset)
            v+=(1 if k%2 else -1)*math.prod(p[i] for i in u)
    assert -1e-8<=v<=1+1e-8
    return min(1.,max(0.,v))
def aggregates(p,rs):
    v=[math.prod(p[i] for i in r) for r in rs]
    a=exact(p,rs);b=1-math.prod(1-x for x in v)
    assert a<=b+1e-8
    if not any(x&y for x,y in itertools.combinations(rs,2)):assert abs(a-b)<1e-8
    return [max(v),b,a]
def shuffled(rs,ident):
    # swap two distinct incidence edges; preserve route sizes & unit degrees.
    rng=random.Random(int(sha((str(SEED)+ident).encode())[:16],16)); start={frozenset(r) for r in rs}; cur=[set(r) for r in rs]
    for _ in range(200):
        i,j=rng.sample(range(len(cur)),2)
        x=sorted(cur[i]-cur[j]);y=sorted(cur[j]-cur[i])
        if not x or not y:continue
        a,b=rng.choice(x),rng.choice(y)
        prop=[set(r) for r in cur];prop[i].remove(a);prop[i].add(b);prop[j].remove(b);prop[j].add(a)
        if any(a<=b or b<=a for a,b in itertools.combinations(prop,2)):continue
        cur=prop
        if {frozenset(r) for r in cur}!=start:
            assert collections.Counter(u for r in cur for u in r)==collections.Counter(u for r in rs for u in r)
            assert list(map(len,cur))==list(map(len,rs))
            return cur
    return None
def features(t,r,p=None):
    p=r['judge']['unit_probabilities'] if p is None else p
    rs=list(map(set,t['routes']));v=sorted(p.values(),reverse=True);n=len(v)
    text=r['generation']['text'];sentences=[x for x in re.split(r'(?<=[.!?])\s+|\n+',text) if x.strip()]
    flat=v+[0.]*(12-n)+[1.]*n+[0.]*(12-n)+[n,len(rs),min(map(len,rs)),max(map(len,rs)),np.mean(v),min(v),max(v),len(text.split()),len(sentences),r['judge']['support_mean']]
    return dict(zip(MODELS,[flat]+[flat+[x] for x in aggregates(p,rs)]))
def common(r):return all(r[k]['status']=='COMPLETE' for k in ('generation','judge','reader1','reader2'))
def array(rows,ts,method,reader,cal=None,shuffle=None):
    x=[]
    for r in rows:
        t=ts[r['task_id']];p=None
        if cal:
            u=r['judge']['unit_probabilities'];keys=list(u);probs=cal.predict_proba(np.array([u[k] for k in keys]).reshape(-1,1))[:,1];p=dict(zip(keys,probs))
        f=features(t,r,p)[method]
        if shuffle is not None and method=='exact':
            rs=shuffle.get(t['id'])
            if rs is not None:f[-1]=exact(p or r['judge']['unit_probabilities'],rs)
        x.append(f)
    return np.asarray(x,dtype=float),np.asarray([r[reader]['correct'] for r in rows],dtype=int)
def boot(y,a,b,groups,seed=SEED):
    y=np.asarray(y);a=np.asarray(a);b=np.asarray(b);groups=np.asarray(groups)
    unique=np.unique(groups);ix=[np.flatnonzero(groups==g) for g in unique];rng=np.random.default_rng(seed)
    # Fast exact rank-based AUC using sorted unique score ranks and bootstrap row multiplicities.
    def rank_info(s):
        _,r=np.unique(s,return_inverse=True);return r,len(np.unique(s))
    ra,na=rank_info(a);rb,nb=rank_info(b)
    def weighted_auc(w,r,n):
        p=np.bincount(r,weights=w*y,minlength=n);q=np.bincount(r,weights=w*(1-y),minlength=n)
        return float(np.dot(p,np.cumsum(q)-.5*q)/(p.sum()*q.sum())) if p.sum()*q.sum()>0 else None
    vals=[]
    for _ in range(2000):
        counts=np.bincount(rng.integers(len(ix),size=len(ix)),minlength=len(ix))
        w=np.zeros(len(y))
        for n,ii in zip(counts,ix):w[ii]=n
        aa=weighted_auc(w,ra,na);bb=weighted_auc(w,rb,nb)
        if aa is not None and bb is not None:vals.append(aa-bb)
    return {'delta':auc(y,a)-auc(y,b),'ci95':[float(x) for x in np.quantile(vals,[.025,.975])],'replicates':len(vals)}
def oof(rows,ts,reader):
    groups=[r['task_id'] for r in rows];y=np.array([r[reader]['correct'] for r in rows])
    for n in range(5,1,-1):
        fs=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y,groups))
        if all(len(set(y[a]))==2 for a,b in fs):break
    else:raise ValueError('No feasible grouped CV')
    out={}
    for m in MODELS:
        x,_=array(rows,ts,m,reader);p=np.zeros(len(y))
        for a,b in fs:p[b]=model().fit(x[a],y[a]).predict_proba(x[b])[:,1]
        out[m]=auc(y,p)
    chosen=max(MODELS[:3],key=lambda m:(out[m],-MODELS.index(m)))
    return {'folds':n,'auroc':out,'selected_non_exact':chosen}
def main():
    zpath=Path(sys.argv[1]);assert sha(zpath.read_bytes())==ARCHIVE_SHA
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        tb=z.read('tasks.jsonl');assert sha(tb)==TASKSHA
        config=read(z,'config.json');assert config['tasks']==TASKSHA and config['script']==SCRIPT_SHA and config['device']=='mps'
        rb=z.read('results.jsonl');receipt=read(z,'receipt.json');assert sha(rb)==receipt['sha256'] and receipt['planned']==receipt['result_rows']==1032
        tasks=lines(tb);rows_=lines(rb)
    ts={t['id']:t for t in tasks};assert len(ts)==258 and len(rows_)==1032
    assert {r['id'] for r in rows_}=={t+'|'+k for t in ts for k in KINDS}
    status=collections.Counter();attr=collections.Counter()
    for r in rows_:
        t=ts[r['task_id']];assert r['split']==t['split'] and r['id']==t['id']+'|'+r['kind']
        for k in ('generation','judge','reader1','reader2'):status[(k,r[k]['status'])]+=1
        attr[(r['split'],r['kind'],r['generation']['status'])]+=1
        if r['kind'] in ('complete','incomplete'):assert r['generation']['text']=='\n'.join(t['units'][u] for u in sorted(t['pair'][r['kind']]))
        if r['generation']['status']=='COMPLETE':assert common(r)
        else:assert r['generation']['status']=='FAILED_LENGTH' and all(r[s]['status']=='SKIP_GENERATION_FAILED' for s in ('judge','reader1','reader2'))
        if common(r):
            assert set(r['judge']['unit_probabilities'])==set(t['gold_ids'])
            assert all(math.isfinite(p) and 0<=p<=1 for p in [*r['judge']['unit_probabilities'].values(),r['judge']['support_mean']])
            for k in ('reader1','reader2'):
                d=r[k];p=d['probabilities'];assert set(p)=={'entailment','contradiction','neutral'} and abs(sum(p.values())-1)<1e-5
                assert all(math.isfinite(x) and 0<=x<=1 for x in p.values())
                assert d['prediction']==max(p,key=p.get) and d['correct']==int(d['prediction']==t['label'])
    # Math sanity: independent unit probability check by exhaustive enumeration on all tasks, one brief each.
    for t in tasks:
        g=t['gold_ids'];p={u:(i+1)/(len(g)+1) for i,u in enumerate(g)};rs=list(map(set,t['routes']))
        v=sum(math.prod(p[u] if u in present else 1-p[u] for u in g) for bits in itertools.product((0,1),repeat=len(g)) if any(s<= (present:={u for u,b in zip(g,bits) if b}) for s in rs))
        assert abs(v-exact(p,rs))<1e-8
    natural=[r for r in rows_ if r['kind'] in ('qwen','smol') and common(r)]
    dev=[r for r in natural if r['split']=='dev_overlap']
    scopes=['eval_overlap','eval_disjoint','external_overlap'];preds=[];out={'archive_sha256':ARCHIVE_SHA,'tasks_sha256':TASKSHA,'status':[dict(stage=k[0],status=k[1],n=n) for k,n in sorted(status.items())],'attrition':[dict(split=k[0],kind=k[1],status=k[2],n=n) for k,n in sorted(attr.items())],'readers':{},'topology':{},'coverage':{},'controlled':{}}
    swaps={t['id']:shuffled(list(map(set,t['routes'])),t['id']) for t in tasks}
    for s in ['dev_overlap']+scopes:
        pool=[r for r in natural if r['split']==s]
        diffs=[];shdiff=[];n=0
        for r in pool:
            p=r['judge']['unit_probabilities'];t=ts[r['task_id']];_,na,ex=aggregates(p,list(map(set,t['routes'])))
            diffs.append(na-ex)
            if swaps[t['id']] is not None:shdiff.append(abs(ex-exact(p,swaps[t['id']])));n+=1
        out['topology'][s]={'rows':len(pool),'claims':len({r['task_id'] for r in pool}),'mean_naive_minus_exact':float(np.mean(diffs)),'gap_gt_0.01':sum(d>.01 for d in diffs),'max_gap':max(diffs),'shuffle_feasible_claims':sum(swaps[t['id']] is not None for t in tasks if t['split']==s),'shuffle_feasible_rows':n,'mean_abs_shuffle_difference':float(np.mean(shdiff)) if shdiff else None}
    # Controlled membership diagnostic calibration (known inclusion, not verified semantic coverage).
    def membership(scope):
        p=[];y=[]
        for r in rows_:
            if r['split']!=scope or r['kind'] not in ('complete','incomplete') or not common(r):continue
            t=ts[r['task_id']];inc=set(t['pair'][r['kind']])
            for u,v in r['judge']['unit_probabilities'].items():p.append(v);y.append(int(u in inc))
        return np.array(p),np.array(y)
    dp,dy=membership('dev_overlap');cal=model().fit(dp.reshape(-1,1),dy)
    for s in ['dev_overlap']+scopes:
        p,y=membership(s);cp=cal.predict_proba(p.reshape(-1,1))[:,1]
        out['coverage'][s]={'unit_rows':len(y),'included':int(y.sum()),'automatic':metrics(y,p),'calibrated':metrics(y,cp),'mean_included_probability':float(p[y==1].mean()),'mean_omitted_probability':float(p[y==0].mean()),'scope':'annotation-coordinate membership; dev fit only, not semantic truth'}
    for reader in ('reader1','reader2'):
        sel=oof(dev,ts,reader);out['readers'][reader]={'dev':sel,'splits':{}}
        fitted={};fitted_cal={}
        for m in MODELS:
            x,y=array(dev,ts,m,reader);fitted[m]=model().fit(x,y)
            x,y=array(dev,ts,m,reader,cal=cal);fitted_cal[m]=model().fit(x,y)
        for s in scopes:
            pool=[r for r in natural if r['split']==s];y=np.array([r[reader]['correct'] for r in pool]);groups=[r['task_id'] for r in pool]
            p={m:fitted[m].predict_proba(array(pool,ts,m,reader)[0])[:,1] for m in MODELS}
            pc={m:fitted_cal[m].predict_proba(array(pool,ts,m,reader,cal=cal)[0])[:,1] for m in MODELS}
            raw={m:np.array([features(ts[r['task_id']],r)[m][-1] for r in pool]) for m in MODELS[1:]}
            q={'n':len(y),'tasks':len(set(groups)),'correct':int(sum(y)),'incorrect':int(len(y)-sum(y)),'metrics':{m:metrics(y,v) for m,v in p.items()},'raw_auroc':{m:auc(y,v) for m,v in raw.items()},'calibrated_unit_features_exploratory':{m:metrics(y,v) for m,v in pc.items()},'exact_vs':{}}
            if len(set(y))==2:
                for m in MODELS[:3]:q['exact_vs'][m]=boot(y,p['exact'],p[m],groups)
                ii=[i for i,r in enumerate(pool) if swaps[r['task_id']] is not None]
                if ii and len(set(y[ii]))==2:
                    sp=fitted['exact'].predict_proba(array(pool,ts,'exact',reader,shuffle=swaps)[0])[:,1]
                    q['shuffle_diagnostic']={'rows':len(ii),'claims':len({groups[i] for i in ii}),'original':auc(y[ii],p['exact'][ii]),'shuffled':auc(y[ii],sp[ii]),'paired':boot(y[ii],p['exact'][ii],sp[ii],[groups[i] for i in ii])}
            if s=='eval_overlap':
                primary=q['exact_vs'][sel['selected_non_exact']]
                q['gate']={'task_clusters':q['tasks']>=150,'coverage':q['n']/300>=.8,'class_counts':min(q['correct'],q['incorrect'])>=30,'effect':primary['delta']>=.02,'lower_ci':primary['ci95'][0]>0}
                q['gate']['pass']=all(q['gate'].values())
            out['readers'][reader]['splits'][s]=q
            for i,r in enumerate(pool):preds.append(dict(reader=reader,split=s,response_id=r['id'],task_id=r['task_id'],correct=int(y[i]),**{m:float(p[m][i]) for m in MODELS}))
        out['controlled'][reader]={}
        for s in ['dev_overlap']+scopes:
            rr={r['id']:r for r in rows_ if r['split']==s and r['kind'] in ('complete','incomplete') and common(r)}
            ids=sorted({r['task_id'] for r in rr.values()});a=np.array([rr[i+'|complete'][reader]['correct'] for i in ids]);b=np.array([rr[i+'|incomplete'][reader]['correct'] for i in ids]);diff=a-b
            rng=np.random.default_rng(SEED);ci=np.quantile(diff[rng.integers(len(diff),size=(2000,len(diff)))].mean(axis=1),[.025,.975])
            scores={}
            for m in MODELS[1:]:
                x=np.array([features(ts[i],rr[i+'|complete'])[m][-1] for i in ids]);y=np.array([features(ts[i],rr[i+'|incomplete'])[m][-1] for i in ids])
                scores[m]={'preference':float(np.mean((x>y)+.5*(x==y))),'mean_delta':float(np.mean(x-y))}
            out['controlled'][reader][s]={'pairs':len(ids),'complete_accuracy':float(a.mean()),'incomplete_accuracy':float(b.mean()),'gain':float(diff.mean()),'ci95':[float(x) for x in ci],'complete_only':int(sum(diff==1)),'incomplete_only':int(sum(diff==-1)),'scores':scores}
    dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True);(dest/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    (dest/'predictions.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in preds))
    print('PASS: 1032 records, exact IDs, score schemas, reader decisions, frozen hashes, 258 independent probability checks')
    for r,z in out['readers'].items():
        print(r,z['dev'],z['splits']['eval_overlap'])
    print('topology',out['topology'])
    print('controlled',out['controlled'])
if __name__=='__main__':main()
