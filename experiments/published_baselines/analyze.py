#!/usr/bin/env python3
"""Supplement only: frozen held-out comparisons, calibrated on development only."""
import argparse, collections, json, math, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score,brier_score_loss,balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from prepare import fsha,jdump,require,load_jsonl,verify_inputs
from score import SCORES
B=2000;SEED=20261218
def boot_auc(y,score,assign,idx):
    y=np.asarray(y,dtype=bool);score=np.asarray(score)
    order=np.argsort(score,kind='stable'); yy=y[order]
    start=np.r_[0,np.flatnonzero(np.diff(score[order])!=0)+1]
    out=[]
    for i in range(0,len(idx),100):
        counts=np.array([np.bincount(row,minlength=assign.max()+1) for row in idx[i:i+100]])
        weights=counts[:,assign[order]].astype(float)
        tp=np.add.reduceat(weights*yy,start,axis=1);fp=np.add.reduceat(weights*~yy,start,axis=1)
        numerator=(tp*(np.cumsum(fp,axis=1)-.5*fp)).sum(axis=1);den=tp.sum(axis=1)*fp.sum(axis=1)
        out.extend(np.divide(numerator,den,out=np.full(len(den),np.nan),where=den>0))
    return np.array(out)
def auc(y,s):return roc_auc_score(y,s) if len(set(y))==2 else np.nan
def metrics(y,s,raw=None):
    return dict(auroc=auc(y,s),auprc=average_precision_score(y,s),brier=brier_score_loss(y,s),balanced_accuracy=balanced_accuracy_score(y,np.asarray(s)>=.5),raw_auroc=auc(y,raw) if raw is not None else np.nan)
def main():
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('--test-only',action='store_true',help='synthetic fixture test only, never export as research');a=p.parse_args()
    w=a.work.resolve();m=verify_inputs(w/'inputs');inputs=load_jsonl(w/'inputs'/'inputs.jsonl');out=load_jsonl(w/'inputs'/'outcomes.jsonl')
    ids={r['response_id'] for r in inputs};n=len(ids)
    require(n==6513,'count')
    pred=pd.DataFrame([{**{k:v for k,v in r.items() if k!='frozen_scores'},**{'old_'+k:v for k,v in r.get('frozen_scores',{}).items()}} for r in out])
    oldcols=sorted(c for c in pred.columns if c.startswith('old_'))
    require(len(oldcols)==23,'old predictor count')
    data=[];newcols=[];coverage=[]
    for method,cols in SCORES.items():
        path=w/(method+'.sqlite3')
        if not path.exists():continue
        with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:
            records=db.execute('SELECT response_id,result FROM scores').fetchall()
        require(len({k for k,v in records})==len(records) and {k for k,v in records}<=ids,'score ID mismatch')
        if not records:continue
        f=pd.DataFrame([{'response_id':k,**json.loads(v)} for k,v in records])
        require(set(f.columns)=={'response_id',*cols} and np.isfinite(f[cols].to_numpy()).all(),'score schema or values')
        data.append(f);newcols.extend(cols)
        for split,total in m['counts'].items():
            found=len({r['response_id'] for r in inputs if r['split']==split}&set(f.response_id))
            coverage.append(dict(method=method,split=split,common_total=total,scored=found,coverage_common=found/total,planned_total={'dev':2300,'eval':4000,'controlled':420}[split],complete=found==total))
    require(data,'no completed scores')
    for f in data:pred=pred.merge(f,on='response_id',how='left',validate='many_to_one')
    tests=[];diffs=[];controls=[];fits={};pred_tables=[]
    def evaluate(g,dev,ev,columns,scope,reader):
        # For any new predictor, use exactly the development rows with required scores.
        # For joint comparison, both development/eval are common to ALL columns.
        yy=ev.correct.to_numpy();dev_y=dev.correct.to_numpy()
        if len(set(yy))!=2 or len(set(dev_y))!=2: return
        result=ev[['response_id','task_id','dataset','generator','correct']].copy()
        result['scope']=scope;result['reader']=reader
        for k in oldcols:result[k]=ev[k].to_numpy()
        rawmap={}
        for k in columns:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=43))
            X=dev[[k]].to_numpy();Y=ev[[k]].to_numpy()
            model.fit(X,dev_y);result[k]=model.predict_proba(Y)[:,1];rawmap[k]=ev[k].to_numpy()
            sc,lr=model.steps[0][1],model.steps[1][1]
            fits[f'{reader}/{scope}/{k}']={'features':[k],'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'coef':lr.coef_.tolist(),'intercept':lr.intercept_.tolist(),'dev_n':len(dev)}
        if scope=='all_methods' and set(newcols)=={c for v in SCORES.values() for c in v}:
            for name,cs in [('published_only',columns),('published_plus_exact_DSG',columns+['dsg_raw'])]:
                mdl=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=43))
                mdl.fit(dev[cs],dev_y);result[name]=mdl.predict_proba(ev[cs])[:,1]
                sc,lr=mdl.steps[0][1],mdl.steps[1][1]
                fits[f'{reader}/{scope}/{name}']={'features':cs,'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'coef':lr.coef_.tolist(),'intercept':lr.intercept_.tolist(),'dev_n':len(dev)}
        _,assign=np.unique(ev.task_id,return_inverse=True)
        idx=np.random.default_rng(SEED).integers(0,assign.max()+1,size=(B,assign.max()+1))
        base=boot_auc(yy,result.old_learned_flat,assign,idx);base_auc=auc(yy,result.old_learned_flat)
        metricscols=[k for k in result if k in oldcols or k in columns or k.startswith('published_')]
        for k in metricscols:
            met=metrics(yy,result[k],rawmap.get(k))
            tests.append(dict(reader=reader,scope=scope,method=k,dev_n=len(dev),eval_n=len(ev),eval_tasks=ev.task_id.nunique(),correct=int(sum(yy)),**met))
            if k in oldcols and k not in ('old_learned_dsg','old_learned_flat'):continue
            b=boot_auc(yy,result[k],assign,idx);delta=b-base;good=delta[np.isfinite(delta)]
            diffs.append(dict(reader=reader,scope=scope,method=k,comparator='old_learned_flat',delta=met['auroc']-base_auc,ci_low=np.quantile(good,.025),ci_high=np.quantile(good,.975),bootstrap_n=len(good)))
        if 'published_plus_exact_DSG' in result:
            aa=boot_auc(yy,result.published_plus_exact_DSG,assign,idx);bb=boot_auc(yy,result.published_only,assign,idx)
            d=aa-bb;d=d[np.isfinite(d)]
            diffs.append(dict(reader=reader,scope=scope,method='published_plus_exact_DSG',comparator='published_only',delta=auc(yy,result.published_plus_exact_DSG)-auc(yy,result.published_only),ci_low=np.quantile(d,.025),ci_high=np.quantile(d,.975),bootstrap_n=len(d)))
        pred_tables.append(result)
    for reader,g in pred.groupby('reader'):
        dev=g[g.split=='dev'];ev=g[g.split=='eval'];ctrl=g[g.split=='controlled']
        require(len(dev)==2206 and len(ev)==3887 and len(ctrl)==420,'outcome join counts')
        for method,cols in SCORES.items():
            if not all(c in newcols for c in cols):continue
            d=dev.dropna(subset=cols);e=ev.dropna(subset=cols)
            if len(d) and len(e):evaluate(g,d,e,cols,method,reader)
        d=dev.dropna(subset=newcols);e=ev.dropna(subset=newcols)
        if len(d) and len(e):evaluate(g,d,e,newcols,'all_methods',reader)
        for k in newcols:
            pivot=ctrl.pivot(index='task_id',columns='kind',values=k).dropna()
            if not len(pivot):continue
            delta=(pivot.controlled_complete-pivot.controlled_incomplete).to_numpy()
            controls.append(dict(reader=reader,method=k,pairs=len(delta),complete_mean=pivot.controlled_complete.mean(),incomplete_mean=pivot.controlled_incomplete.mean(),mean_delta=delta.mean(),pair_preference=((delta>0)+.5*(delta==0)).mean()))
    result=w/('synthetic_test_analysis' if a.test_only else 'analysis');result.mkdir(exist_ok=True)
    for name,rs in [('coverage',coverage),('predictive_metrics',tests),('paired_bootstrap',diffs),('controlled_pair_metrics',controls)]:
        pd.DataFrame(rs).to_csv(result/(name+'.csv'),index=False)
    if pred_tables:pd.concat(pred_tables,ignore_index=True).to_csv(result/'heldout_predictions_supplement.csv',index=False)
    jdump(result/'calibration_fits.json',fits)
    complete=len(coverage)==9 and all(x['complete'] for x in coverage)
    summary={'complete':complete,'synthetic_test_only':a.test_only,'counts':coverage,'seed':SEED,'bootstrap_replicates':B,'primary_unchanged':True,'claim':'supplementary descriptive intervals; no H2 reselection'}
    jdump(result/'summary.json',summary)
    lines=['# Published baseline supplement','',f"Complete panel: {complete}. Synthetic-only: {a.test_only}.",'','Original primary results are unchanged. AUROCs below use the common intersection; probabilities are fit only on development data.','']
    if tests:
        t=pd.DataFrame(tests); t=t[(t.scope=='all_methods') & (~t.method.str.startswith('old_') | t.method.isin(['old_learned_flat','old_learned_dsg']))]
        lines+=['| Reader | Method | Eval N | AUROC | AUPRC | Brier |','|---|---|---:|---:|---:|---:|']
        for v in t.itertuples():lines.append(f'| {v.reader} | {v.method} | {v.eval_n} | {v.auroc:.6f} | {v.auprc:.6f} | {v.brier:.6f} |')
    (result/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('PASS: analysis written',result,'complete panel:',complete)
if __name__=='__main__': main()
