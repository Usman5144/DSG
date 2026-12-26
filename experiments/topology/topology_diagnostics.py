#!/usr/bin/env python3
"""Post-hoc structural analysis of immutable raw rows and frozen predictions."""
import argparse, collections, hashlib, io, itertools, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from route_math import summarize, minimal_routes

RAW_SHA='baf5749e4a27abe89ab923e37864e81f622aee0cd22d04b0e05e8a0fbc1ec370'
CANON_SHA='8a5574fec3e5b823616936eea10b903880867950cbdabe90ac6850f035458c56'
B=2000
SEED=20261218
def sha(data):return hashlib.sha256(data).hexdigest()
def open_valid(p,expected):
    assert sha(p.read_bytes())==expected, "archive SHA mismatch"
    z=zipfile.ZipFile(p); assert z.testzip() is None;return z
def jrows(z,n):return list(map(json.loads,z.read(n).splitlines()))
def load(raw,canon):
    with open_valid(raw,RAW_SHA) as r,open_valid(canon,CANON_SHA) as c:
        rm=json.loads(r.read('export_manifest.json'));cm=json.loads(c.read('consolidation_manifest.json'))
        assert rm['canonical_archive_sha256']==CANON_SHA
        assert rm['ordered_response_digest']==cm['source']['ordered_response_digest']
        for n,h in rm['files'].items():
            assert sha(r.read(n))==h==cm['source']['source_sha256'][n],n
        for n,h in cm['files'].items():assert sha(c.read(n))==h,n
        assert len(rm['files'])==19 and len(cm['files'])==18
        tasks=jrows(r,'results_full_local/tasks.jsonl')
        rr=[v for n in rm['files'] if n.endswith('response_results.jsonl') for v in jrows(r,n)]
        pred=pd.read_csv(io.BytesIO(c.read('heldout_predictions.csv')))
    assert len(tasks)==len({t['id'] for t in tasks})==630
    assert len(rr)==len({r['id'] for r in rr})==8214
    ns=[r for r in rr if r['kind']=='natural']
    assert len(ns)==6300 and collections.Counter(r['status'] for r in ns)=={'COMPLETE':6094,'FAILED':201,'UNKNOWN':5}
    assert len({r['generator'] for r in ns})==10
    assert len(pred)==7774 and not pred.duplicated(['reader','response_id']).any()
    assert len(set(pred.response_id))==3887
    return tasks,rr,pred

def task_metadata(t):
    routes=minimal_routes(t['routes'])
    assert set().union(*routes)==set(t['gold_ids'])
    assert len(routes)==len(t['routes'])
    overlap=[len(a&b)/len(a|b) for a,b in itertools.combinations(routes,2)]
    j=max(overlap,default=0.)
    return dict(task_id=t['id'],dataset=t['dataset'],split=t['split'],
                route_count=len(routes),unit_count=len(t['gold_ids']),
                min_size=min(map(len,routes)),max_jaccard=j,
                topology='one_route' if len(routes)==1 else 'overlap' if j>0 else 'multiple_disjoint',
                route_bin=str(len(routes)) if len(routes)<3 else '3+',
                minimum_size_bin=str(min(map(len,routes))) if min(map(len,routes))<3 else '3+',
                jaccard_bin='0' if j==0 else '(0,.5]' if j<=.5 else '(.5,1]',
                source_words=sum(len(v.split()) for v in t['units'].values()))

def auc(y,s):
    return float(roc_auc_score(y,s)) if len(set(y))==2 else float('nan')

def boot_auc(y,score,assign,idx):
    # Weighted exact AUC for each cluster-bootstrap replicate (ties half credit).
    y=np.asarray(y,dtype=bool);score=np.asarray(score)
    order=np.argsort(score,kind='stable'); yy=y[order]
    start=np.r_[0,np.flatnonzero(np.diff(score[order])!=0)+1]
    out=[]
    for i in range(0,len(idx),100):
        ix=idx[i:i+100]
        counts=np.array([np.bincount(row,minlength=assign.max()+1) for row in ix])
        weights=counts[:,assign[order]].astype(float)
        tp=np.add.reduceat(weights*yy,start,axis=1)
        fp=np.add.reduceat(weights*~yy,start,axis=1)
        numerator=(tp*(np.cumsum(fp,axis=1)-.5*fp)).sum(axis=1)
        den=tp.sum(axis=1)*fp.sum(axis=1)
        out.extend(np.divide(numerator,den,out=np.full(len(den),np.nan),where=den>0))
    return np.array(out)

def paired_ci(g, a,b):
    _,assign=np.unique(g.task_id,return_inverse=True)
    rng=np.random.default_rng(SEED)
    idx=rng.integers(0,assign.max()+1,size=(B,assign.max()+1))
    d=boot_auc(g.correct,g[a],assign,idx)-boot_auc(g.correct,g[b],assign,idx)
    valid=d[np.isfinite(d)]
    return (*np.quantile(valid,[.025,.975]),len(valid)) if len(valid) else (np.nan,np.nan,0)

def stratum_rows(f):
    yield 'all','all',f
    for field in ['topology','route_bin','minimum_size_bin','jaccard_bin','dataset','generator']:
        for key,g in f.groupby(field,sort=True):yield field,str(key),g

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--canonical',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):raise SystemExit('Refusing to overwrite results')
    tasks,rr,pred=load(a.raw,a.canonical)
    tm={t['id']:t for t in tasks}
    meta=pd.DataFrame([task_metadata(t) for t in tasks])
    audit_errors=[]; rows=[]; nli_count=0; discrepancies=[]
    for r in rr:
        t=tm[r['task_id']]
        assert r['split']==t['split'] and r['dataset']==t['dataset'] and r['gold_label']==t['label']
        if r['nli_status']!='COMPLETE':continue
        n=r['nli']; s=summarize(t['routes'],n['unit_probabilities'])
        assert n['n_routes']==s['routes'] and n['n_units']==s['units']
        if set(n['unit_probabilities'])!=set(t['gold_ids']):raise AssertionError('Unit inventory mismatch')
        err=max(abs(n['dsg_soft']-s['exact_union']), abs(n['naive_route_union']-s['naive_union']),abs(n['max_route_product']-s['max_route']))
        audit_errors.append(err)
        if err>1e-8:discrepancies.append((r['id'],err))
        nli_count+=1
        rows.append(dict(response_id=r['id'],task_id=r['task_id'],generator=r['generator'],kind=r['kind'],
                         brief_words=len(r['text'].split()),raw_dsg=n['dsg_soft'],raw_naive=n['naive_route_union'],
                         raw_max_route=n['max_route_product'],gap=max(n['naive_route_union']-n['dsg_soft'],0),
                         raw_cfr=n['cfr'],nli_precision=n['sentence_nli_precision'],reader1_correct=r['reader1']['correct'] if r['reader1_status']=='COMPLETE' else None,
                         reader2_correct=r['reader2']['correct'] if r['reader2_status']=='COMPLETE' else None))
    print('Verified NLI arithmetic',nli_count,'rows; max abs error',max(audit_errors),'discrepancies',len(discrepancies),flush=True)
    assert not discrepancies
    raw=pd.DataFrame(rows).merge(meta,on='task_id',validate='many_to_one')
    common=raw[(raw.kind=='natural')&raw.response_id.isin(pred.response_id)].copy()
    assert len(common)==3887 and set(common.split)=={'eval'}
    assert common.task_id.nunique()==400
    x=pred.merge(common.drop(columns=['dataset','generator','task_id']),on='response_id',validate='many_to_one')
    assert len(x)==7774
    assert all(row.correct==row[row.reader+'_correct'] for _,row in x.iterrows())
    a.out.mkdir(parents=True,exist_ok=True)
    meta.to_csv(a.out/'task_topology.csv',index=False)
    raw.to_csv(a.out/'raw_topology_scores.csv',index=False)
    results=[]
    for grouping,key,g in stratum_rows(common):
        results.append(dict(grouping=grouping,stratum=key,n=len(g),tasks=g.task_id.nunique(),
           source_words_mean=g.source_words.mean(),brief_words_mean=g.brief_words.mean(),
           gap_mean=g.gap.mean(),gap_median=g.gap.median(),gap_p95=g.gap.quantile(.95),gap_max=g.gap.max(),
           gap_gt_1e_8=int((g.gap>1e-8).sum()),gap_gt_0_01=int((g.gap>.01).sum()),
           gap_gt_0_05=int((g.gap>.05).sum()),raw_dsg_ge_0_95=int((g.raw_dsg>=.95).sum()),
           raw_dsg_le_0_05=int((g.raw_dsg<=.05).sum())))
    summary=pd.DataFrame(results);summary.to_csv(a.out/'topology_summary.csv',index=False)
    metrics=[]
    for reader,g in x.groupby('reader'):
        for grouping,key,s in stratum_rows(g):
            y=s.correct
            row=dict(reader=reader,grouping=grouping,stratum=key,n=len(s),tasks=s.task_id.nunique(),positive=int(y.sum()),negative=int((1-y).sum()),accuracy=y.mean())
            for m in ['raw_dsg','raw_naive','raw_max_route','raw_cfr','nli_precision','dsg_soft','naive_route_union','learned_flat','learned_naive_union','learned_dsg']:
                row[m+'_auc']=auc(y,s[m])
            for label,a1,b1 in [('learned_vs_flat','learned_dsg','learned_flat'),('raw_vs_naive','raw_dsg','raw_naive'),('learned_vs_union','learned_dsg','learned_naive_union')]:
                row[label+'_delta']=row[a1+'_auc']-row[b1+'_auc']
                if grouping in ['all','topology'] and y.nunique()==2:
                    lo,hi,v=paired_ci(s,a1,b1);row[label+'_ci95_low']=lo;row[label+'_ci95_high']=hi;row[label+'_valid']=v
            metrics.append(row)
    met=pd.DataFrame(metrics);met.to_csv(a.out/'topology_predictive_metrics.csv',index=False)
    # controlled comparisons, original tasks counted once.
    ctr=raw[(raw.split=='eval')&raw.kind.isin(['controlled_complete','controlled_incomplete'])]
    pairs=ctr.pivot(index=['task_id','topology'],columns='kind',values=['reader1_correct','reader2_correct'])
    assert len(pairs)==210 and not pairs.isna().any().any()
    cg=[]
    for typ,g in [('all',pairs)]+list(pairs.groupby('topology')):
        for reader in ['reader1','reader2']:
            co=g[(reader+'_correct','controlled_complete')];inc=g[(reader+'_correct','controlled_incomplete')]
            d=(co-inc).to_numpy();rng=np.random.default_rng(SEED)
            boot=d[rng.integers(0,len(d),size=(B,len(d)))].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            cg.append(dict(topology=typ,reader=reader,pairs=len(g),complete_accuracy=co.mean(),incomplete_accuracy=inc.mean(),gain=d.mean(),ci95_low=lo,ci95_high=hi))
    pd.DataFrame(cg).to_csv(a.out/'controlled_pairs_by_topology.csv',index=False)
    manifest=dict(raw_sha256=RAW_SHA,canonical_sha256=CANON_SHA,source_files_verified=19,result_files_verified=18,rows_total=len(rr),nli_rows_arithmetic_verified=nli_count,max_absolute_arithmetic_error=max(audit_errors),common_heldout=len(common),bootstrap_draws=B,seed=SEED,script_sha256=sha(Path(__file__).read_bytes()),route_math_sha256=sha(Path(__file__).with_name('route_math.py').read_bytes()),notes='Post-hoc descriptive nominal 95% confidence intervals; no feature selection, no refit, no neural scoring. Raw and calibrated AUROC distinguished. Main co-primary tests unchanged.')
    (a.out/'audit.json').write_text(json.dumps(manifest,indent=2))
    print('TOPOLOGY',summary[summary.grouping.isin(['all','topology'])].to_string(index=False))
    print('AUC',met[met.grouping.isin(['all','topology'])][['reader','stratum','n','tasks','positive','negative','raw_dsg_auc','raw_naive_auc','raw_vs_naive_delta','raw_vs_naive_ci95_low','raw_vs_naive_ci95_high','learned_flat_auc','learned_dsg_auc','learned_vs_flat_delta','learned_vs_flat_ci95_low','learned_vs_flat_ci95_high']].to_string(index=False))
    print('CONTROL',pd.DataFrame(cg).to_string(index=False))
if __name__=='__main__':main()
