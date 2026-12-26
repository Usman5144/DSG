"""Frozen analysis; dev-only calibration and task-cluster inference."""
import collections, csv, json, math, random
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from core import write_json, filehash, readlines
SCALARS=['word_count','sentence_nli_precision','cfr','all_entail','hard_recall','fever_complete','max_route_mean','max_route_min','max_route_product','naive_route_union','flat_product','rougeL_recall','rougeL_f1','bertscore_recall','bertscore_f1','direct_sufficiency','e2e_fixed_unit_coverage','summac_zs','dsg_soft']
BASE=[s for s in SCALARS if s!='dsg_soft']+['learned_flat','learned_max_route','learned_naive_union']
NBOOT=2000

def csvwrite(p,rows):
    rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(p,'w',newline='',encoding='utf8') as f:
        if keys:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def features(r):
    d={**r['nli'],**r['lexical'],**r['direct'],**r['summac']}
    if not all(s in d and isinstance(d[s],(int,float)) and math.isfinite(d[s]) for s in SCALARS):raise ValueError('missing scalar metric')
    return d

def vec(d,kind):
    if kind not in ('learned_flat','learned_dsg','learned_max_route','learned_naive_union'):return [d[kind]]
    p=sorted(d['unit_probabilities'].values(),reverse=True);n=len(p)
    if n>12:raise ValueError('unit cap violated')
    # A strong permutation-invariant, topology-blind logistic control. Same data/features in augmented model.
    x=[d[k] for k in ('word_count','sentence_nli_precision','cfr','hard_recall','min_p','max_p','n_units','n_routes','min_route_size','rougeL_recall','rougeL_f1','bertscore_recall','bertscore_f1','direct_sufficiency','e2e_fixed_unit_coverage','summac_zs')]+p+[0.]*(12-n)+[1]*n+[0]*(12-n)
    extra={'learned_dsg':'dsg_soft','learned_max_route':'max_route_product','learned_naive_union':'naive_route_union'}
    return x+([d[extra[kind]]] if kind in extra else [])

def metrics(y,p):
    if len(y)==0:return {'n':0,'positive':0,'auroc':None,'auprc':None,'brier':None,'balanced_accuracy':None}
    return {'n':len(y),'positive':int(sum(y)),'auroc':float(roc_auc_score(y,p)) if len(set(y))>1 else None,'auprc':float(average_precision_score(y,p)) if len(set(y))>1 else None,'brier':float(brier_score_loss(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,np.array(p)>=.5)) if len(set(y))>1 else None}

def cluster_delta_auc(y,p,q,groups,seed=20261214):
    y=np.asarray(y);p=np.asarray(p);q=np.asarray(q);groups=np.asarray(groups);unique=sorted(set(groups));ix=[np.flatnonzero(groups==g) for g in unique]
    if len(set(y))<2 or len(ix)<2:return None
    rng=np.random.default_rng(seed);vals=[]
    for _ in range(NBOOT):
        z=np.concatenate([ix[i] for i in rng.integers(len(ix),size=len(ix))]);yy=y[z]
        if len(set(yy))<2:continue
        vals.append(roc_auc_score(yy,p[z])-roc_auc_score(yy,q[z]))
    if not vals:return None
    return {'delta_auroc':float(roc_auc_score(y,p)-roc_auc_score(y,q)),'ci95':[float(x) for x in np.quantile(vals,[.025,.975])],'ci97_5':[float(x) for x in np.quantile(vals,[.0125,.9875])],'valid_resamples':len(vals),'task_clusters':len(ix),'bootstrap_seed':seed}

def pair_summary(rows,reader,seed=20261214):
    groups=collections.defaultdict(dict)
    for r in rows:
        if r['kind'].startswith('controlled_'):groups[r['task_id']][r['kind']]=r
    deltas=[];both=0;complete_only=0;incomplete_only=0;neither=0;unscorable=0;pair_details=[]
    for task,g in sorted(groups.items()):
        if set(g)!= {'controlled_complete','controlled_incomplete'}:raise ValueError('broken paired design')
        a,b=g['controlled_complete'],g['controlled_incomplete']
        if a[reader+'_status']!='COMPLETE' or b[reader+'_status']!='COMPLETE':unscorable+=1;continue
        x,y=a[reader]['correct'],b[reader]['correct'];deltas.append(x-y)
        both+=int(x==y==1);complete_only+=int(x==1 and y==0);incomplete_only+=int(x==0 and y==1);neither+=int(x==y==0)
        pair_details.append({'task_id':task,'complete_correct':x,'incomplete_correct':y,'difference':x-y})
    n=len(deltas);res={'planned_pairs':len(groups),'scorable_pairs':n,'unscorable_pairs':unscorable,'both_correct':both,'complete_only':complete_only,'incomplete_only':incomplete_only,'neither_correct':neither}
    if n:
        rng=np.random.default_rng(seed);d=np.asarray(deltas);bs=np.mean(rng.choice(d,(NBOOT,n),replace=True),axis=1)
        res.update(complete_accuracy=(both+complete_only)/n,incomplete_accuracy=(both+incomplete_only)/n,paired_accuracy_delta=float(d.mean()),ci95=[float(x) for x in np.quantile(bs,[.025,.975])],ci97_5=[float(x) for x in np.quantile(bs,[.0125,.9875])],mcnemar_exact_p=float(binomtest(complete_only,complete_only+incomplete_only,.5).pvalue) if complete_only+incomplete_only else 1.)
    return res,pair_details

def analyze(rows,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);counts=[];pair_stats=[];pair_details=[];all_metrics=[];predictions=[];primary={};fit_records={};controlled_metrics=[]
    evalrows=[r for r in rows if r['split']=='eval']
    for reader in ('reader1','reader2'):
        for dataset in ('all','fever','scifact'):
            rs=[r for r in evalrows if dataset=='all' or r['dataset']==dataset]
            a,details=pair_summary(rs,reader);pair_stats.append({'reader':reader,'dataset':dataset,**a});pair_details.extend({'reader':reader,'dataset':dataset,**z} for z in details if dataset=='all')
            for kind in ('controlled_complete','controlled_incomplete','full_source','no_context','natural'):
                group=[r for r in rs if r['kind']==kind]
                for generator in ['all']+sorted({r['generator'] for r in group if r['generator'] is not None}):
                    z=[r for r in group if generator=='all' or generator==r['generator']];sc=[r for r in z if r[reader+'_status']=='COMPLETE'];correct=sum(r[reader]['correct'] for r in sc)
                    counts.append({'reader':reader,'dataset':dataset,'kind':kind,'generator':generator,'planned':len(z),'generated':sum(r['status']=='COMPLETE' for r in z),'reader_scorable':len(sc),'correct':correct,'accuracy_known':correct/len(sc) if sc else None,'confirmed_success_all':correct/len(z) if z else None,'unknown_or_failure':len(z)-len(sc)})
        # Common-scored cohort only for predictive validation; all natural records retained in counts.
        common=[r for r in rows if r['kind']=='natural' and r[reader+'_status']=='COMPLETE' and all(r[s+'_status']=='COMPLETE' for s in ('nli','lexical','direct','summac'))]
        dev=[r for r in common if r['split']=='dev'];test=[r for r in common if r['split']=='eval'];yd=[r[reader]['correct'] for r in dev];yt=[r[reader]['correct'] for r in test]
        planned_d=sum(r['kind']=='natural' and r['split']=='dev' for r in rows);planned_e=sum(r['kind']=='natural' and r['split']=='eval' for r in rows)
        info={'dev_common':len(dev),'eval_common':len(test),'dev_planned':planned_d,'eval_planned':planned_e,'dev_correct':sum(yd),'eval_correct':sum(yt)}
        if len(set(yd))<2 or len(set(yt))<2:
            fit_records[reader]={**info,'status':'NOT_EVALUABLE: both outcome classes required in dev and held-out natural cohorts'};continue
        fd=[features(r) for r in dev];ft=[features(r) for r in test];pt={};models={};fitted={};dev_auc={}
        dev_groups=np.asarray([r['task_id'] for r in dev]);yy=np.asarray(yd);min_groups=min(len(set(dev_groups[yy==c])) for c in (0,1))
        if min_groups<2:
            fit_records[reader]={**info,'status':'NOT_EVALUABLE: fewer than two dev task groups in an outcome class'};continue
        folds=list(StratifiedGroupKFold(n_splits=min(5,min_groups),shuffle=True,random_state=20261214).split(np.zeros(len(dev)),yy,dev_groups))
        # Fit only on dev; baseline selected by grouped out-of-fold dev AUC, not held-out scores.
        for name in SCALARS+['learned_flat','learned_max_route','learned_naive_union','learned_dsg']:
            x=np.asarray([vec(d,name) for d in fd],dtype=float);xx=np.asarray([vec(d,name) for d in ft],dtype=float)
            oof=np.zeros(len(yd))
            for train,val in folds:
                if len(set(yy[train]))<2:oof[val]=float(np.mean(yy[train]));continue
                fold_model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=0));fold_model.fit(x[train],yy[train]);oof[val]=fold_model.predict_proba(x[val])[:,1]
            mod=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=0));mod.fit(x,yd)
            pt[name]=mod.predict_proba(xx)[:,1];dev_auc[name]=float(roc_auc_score(yd,oof))
            fitted[name]=mod
            models[name]={'mean':mod[0].mean_.tolist(),'scale':mod[0].scale_.tolist(),'coef':mod[1].coef_[0].tolist(),'intercept':float(mod[1].intercept_[0])}
        strongest=max(BASE,key=lambda n:(dev_auc[n],n));fit_records[reader]={**info,'status':'COMPLETE','dev_selected_comparator':strongest,'dev_grouped_oof_auroc':dev_auc,'dev_cv_folds':len(folds),'fit_parameters':models}
        for dataset in ('all','fever','scifact'):
            idx=[i for i,r in enumerate(test) if dataset=='all' or r['dataset']==dataset];y=[yt[i] for i in idx];groups=[test[i]['task_id'] for i in idx]
            for name in pt:
                p=pt[name][idx];a=metrics(y,p);all_metrics.append({'reader':reader,'dataset':dataset,'metric':name,'dev_selected_comparator':strongest,**a})
            for name in ('learned_dsg','dsg_soft'):
                diff=cluster_delta_auc(y,pt[name][idx],pt[strongest][idx],groups)
                all_metrics.append({'reader':reader,'dataset':dataset,'metric':name+'_minus_'+strongest,'dev_selected_comparator':strongest,**(diff or {'delta_auroc':None})})
                if dataset=='all' and reader=='reader1' and name=='learned_dsg':primary['H2']=diff
        for generator in sorted({r['generator'] for r in test}):
            idx=[i for i,r in enumerate(test) if r['generator']==generator];y=[yt[i] for i in idx]
            for name in pt:all_metrics.append({'reader':reader,'dataset':'all','generator':generator,'metric':name,'dev_selected_comparator':strongest,**metrics(y,pt[name][idx])})
        # Transfer fitted metrics to controlled extractive responses; no refitting on controlled outcomes.
        ctrl=[r for r in evalrows if r['kind'].startswith('controlled_') and r[reader+'_status']=='COMPLETE' and all(r[s+'_status']=='COMPLETE' for s in ('nli','lexical','direct','summac'))]
        if ctrl:
            cy=[r[reader]['correct'] for r in ctrl];cf=[features(r) for r in ctrl]
            for name,mod in fitted.items():
                cp=mod.predict_proba(np.asarray([vec(d,name) for d in cf]))[:,1]
                by=collections.defaultdict(dict)
                for r,v in zip(ctrl,cp):by[r['task_id']][r['kind']]=(r[reader]['correct'],float(v))
                agree=[]
                for rr in by.values():
                    if len(rr)!=2:continue
                    a,b=rr['controlled_complete'],rr['controlled_incomplete']
                    if a[0]==b[0]:continue
                    agree.append(.5 if a[1]==b[1] else float((a[0]-b[0])*(a[1]-b[1])>0))
                controlled_metrics.append({'reader':reader,'metric':name,**metrics(cy,cp),'discordant_complete_pairs':len(agree),'pair_ranking_accuracy':float(np.mean(agree)) if agree else None})
        for i,r in enumerate(test):predictions.append({'reader':reader,'response_id':r['id'],'task_id':r['task_id'],'dataset':r['dataset'],'generator':r['generator'],'correct':yt[i],**{name:float(p[i]) for name,p in pt.items()}})
    primary['H1']=next((x for x in pair_stats if x['reader']=='reader1' and x['dataset']=='all'),None)
    # Conservative prespecified dual-primary criteria: both lower 97.5% CI > 0; H2 point gain >= .02, H1 >= .10.
    h1=primary['H1'];h2=primary.get('H2');h1ok=bool(h1 and h1.get('scorable_pairs',0)>=150 and h1.get('paired_accuracy_delta',-1)>=.10 and h1.get('ci97_5',[-1])[0]>0)
    f=fit_records.get('reader1',{}); h2ok=bool(h2 and h2.get('task_clusters',0)>=150 and f.get('eval_common',0)>=.8*f.get('eval_planned',1) and min(f.get('eval_correct',0),f.get('eval_common',0)-f.get('eval_correct',0))>=30 and h2.get('delta_auroc',-1)>=.02 and h2.get('ci97_5',[-1])[0]>0)
    primary['decision']='BOTH_PRIMARY_CRITERIA_MET_ON_MODEL_READERS' if h1ok and h2ok else 'NO_VALIDATED_INCREMENTAL_CLAIM'
    primary['criteria']={'H1_paired_accuracy_delta_min':.10,'H2_delta_auroc_min':.02,'dual_primary_interval_level':.975,'min_scorable_pairs':150,'min_natural_task_clusters':150,'min_natural_common_fraction':.8,'min_natural_outcome_class_count':30,'not_human_validation':True}
    for fn,data in [('reader_counts.csv',counts),('controlled_pairs.csv',pair_stats),('controlled_pair_details.csv',pair_details),('predictive_metrics.csv',all_metrics),('heldout_predictions.csv',predictions),('controlled_metric_comparison.csv',controlled_metrics)]:csvwrite(out/fn,data)
    write_json(out/'model_fits.json',fit_records);write_json(out/'primary_results.json',primary)
    write_json(out/'attrition.json',{'all_planned':len(rows),'by_kind_status':[{'kind':k,'status':s,'count':v} for (k,s),v in sorted(collections.Counter((r['kind'],r['status']) for r in rows).items())], 'scoring_status':{s:dict(collections.Counter(r[s+'_status'] for r in rows)) for s in ('nli','lexical','summac','direct','reader1','reader2')}})
    # Simple manuscript-ready report (CSV is canonical).
    lines=['# Full study results','', 'These are model-reader outcomes on public gold-labeled claims, not independent human judgments. Public original development splits are held out only within this project.', '', '## Co-primary results','',f'Decision: **{primary["decision"]}**.','', '| Outcome | Estimate | 97.5% interval |','|---|---:|---:|']
    for title,v,field in [('H1 complete-minus-incomplete reader accuracy',h1,'paired_accuracy_delta'),('H2 augmented-minus-best dev-selected comparator AUROC',h2,'delta_auroc')]:
        if v and v.get(field) is not None:lines.append(f'| {title} | {v[field]:.4f} | {v["ci97_5"][0]:.4f} to {v["ci97_5"][1]:.4f} |')
        else:lines.append(f'| {title} | Not evaluable | — |')
    lines+=['','## Primary reader predictive comparison (natural held-out answers)','', '| Metric | N | AUROC | AUPRC | Brier |','|---|---:|---:|---:|---:|']
    for r in all_metrics:
        if r['reader']=='reader1' and r['dataset']=='all' and 'generator' not in r and r.get('auroc') is not None:lines.append(f'| {r["metric"]} | {r["n"]} | {r["auroc"]:.4f} | {r["auprc"]:.4f} | {r["brier"]:.4f} |')
    lines+=['','See CSVs for all outcomes, secondary readers, domains, failure counts and calibration. No numerical claims are valid outside the defined cohort. No claim of DAEC generation efficacy or new Boolean sufficiency rule.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8');return primary
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('out');a=p.parse_args();analyze(list(readlines(a.results)),a.out)
