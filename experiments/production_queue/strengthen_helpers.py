#!/usr/bin/env python3
"""Exploratory DSG extension. Reads frozen results, writes only a new output directory."""
import argparse, csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

SEED=20261216
NBOOT=2000
EXTERNAL=['cfr','all_entail','fever_complete','rougeL_f1','bertscore_f1','direct_sufficiency','e2e_fixed_unit_coverage','summac_zs']
SCALARS=['word_count','sentence_nli_precision','cfr','all_entail','hard_recall','fever_complete','max_route_mean','max_route_min','max_route_product','naive_route_union','flat_product','rougeL_recall','rougeL_f1','bertscore_recall','bertscore_f1','direct_sufficiency','e2e_fixed_unit_coverage','summac_zs','dsg_soft']

def sha(b): return hashlib.sha256(b).hexdigest()
def writecsv(p, rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def weights(groups):
    u,ix=np.unique(groups,return_inverse=True); rng=np.random.default_rng(SEED)
    return rng.multinomial(len(u),np.full(len(u),1/len(u)),size=NBOOT)[:,ix],len(u)
def boot_auc(y,p,w):
    # Weighted Mann-Whitney statistic with half credit for ties.
    order=np.argsort(p,kind='stable'); s=np.asarray(p)[order]; yy=np.asarray(y)[order]; ww=w[:,order]
    starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]
    pos=np.add.reduceat(ww*yy,starts,axis=1); neg=np.add.reduceat(ww*(1-yy),starts,axis=1)
    den=pos.sum(1)*neg.sum(1); num=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1)
    return np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
def compare(reader,y,groups,pred,target):
    y=np.asarray(y);w,n=weights(groups);a=boot_auc(y,pred[target],w); point=roc_auc_score(y,pred[target]); out=[]
    for k,p in pred.items():
        if k==target:continue
        delta=a-boot_auc(y,p,w); v=delta[np.isfinite(delta)]; q=np.quantile(v,[.025,.975,.0125,.9875])
        out.append(dict(reader=reader,target=target,comparator=k,n=len(y),clusters=n,target_auroc=point,comparator_auroc=roc_auc_score(y,p),delta_auroc=point-roc_auc_score(y,p),ci95_low=q[0],ci95_high=q[1],ci97_5_low=q[2],ci97_5_high=q[3],valid_resamples=len(v),analysis='exploratory_unadjusted'))
    return out

def archive(zpath,out):
    with zipfile.ZipFile(zpath) as z:
        m=json.loads(z.read('run_manifest.json'))
        for k,h in m['analysis_files'].items():
            if sha(z.read('analysis/'+k))!=h:raise ValueError('Archive hash mismatch: '+k)
        for k in ('dataset_manifest','model_manifest','generation_resources'):
            ext='.jsonl' if k=='generation_resources' else '.json'
            if sha(z.read(k+ext))!=m[k+'_sha256']:raise ValueError('Archive hash mismatch: '+k)
        rs=list(csv.DictReader(io.StringIO(z.read('analysis/heldout_predictions.csv').decode())))
    outrows=[];sub=[]
    for reader in sorted({r['reader'] for r in rs}):
        rr=[r for r in rs if r['reader']==reader]; y=[int(r['correct']) for r in rr];g=[r['task_id'] for r in rr]
        names=[k for k in rr[0] if k not in ('reader','response_id','task_id','dataset','generator','correct')];p={k:np.array([float(r[k]) for r in rr]) for k in names}
        outrows+=compare(reader,y,g,p,'learned_dsg')
        for field in ['generator','dataset']:
            for value in sorted({r[field] for r in rr}):
                ix=np.array([r[field]==value for r in rr]); yy=np.array(y)[ix]
                if len(set(yy))<2:continue
                for k in names:
                    sub.append(dict(reader=reader,group=field,value=value,metric=k,n=len(yy),positive=int(sum(yy)),auroc=roc_auc_score(yy,p[k][ix]),auprc=average_precision_score(yy,p[k][ix]),brier=brier_score_loss(yy,p[k][ix])))
    writecsv(out/'existing_pairwise_bootstrap.csv',outrows);writecsv(out/'existing_subgroups.csv',sub)
    print('Archive checksums passed; existing predictions reanalyzed.')

# Non-topology evidence coverage is kept separate from topology-dependent inputs.
def feature_groups(d):
    p=sorted(d['unit_probabilities'].values(),reverse=True); n=len(p)
    if not 0<n<=12:raise ValueError('Unit count outside frozen bounds')
    return {
        'length':[d['word_count']],
        'factual':[d['sentence_nli_precision'],d['summac_zs']],
        'semantic':[d[k] for k in ('rougeL_recall','rougeL_f1','bertscore_recall','bertscore_f1')],
        'coverage':[d[k] for k in ('cfr','hard_recall','min_p','max_p','n_units','e2e_fixed_unit_coverage','direct_sufficiency')]+p+[0.]*(12-n)+[1]*n+[0]*(12-n),
        'route_metadata':[d['n_routes'],d['min_route_size']],
        'dsg':[d['dsg_soft']],
        'maxroute':[d['max_route_product']],
        'union':[d['naive_route_union']],
    }
COMMON=('length','factual','semantic','coverage'); FLAT=COMMON+('route_metadata',)
CONFIGS={'length_only':('length',),'sentence_nli_only':('sentence_nli',),'factual_only':('factual',),'semantic_only':('semantic',),'coverage_only':('coverage',),'dsg_only':('dsg',),'factual_semantic':('factual','semantic'),'factual_dsg':('factual','dsg'),'semantic_dsg':('semantic','dsg'),'all_no_route':COMMON,'all_no_route_plus_dsg':COMMON+('dsg',),'original_flat':FLAT,'original_maxroute':FLAT+('maxroute',),'original_union':FLAT+('union',),'full_dsg':FLAT+('dsg',),'full_no_factual':('length','semantic','coverage','route_metadata','dsg'),'full_no_semantic':('length','factual','coverage','route_metadata','dsg'),'full_no_sentence_nli':('length','summac_only','semantic','coverage','route_metadata','dsg')}
def feat(r,kind):
    d={**r['nli'],**r['lexical'],**r['direct'],**r['summac']}; f=feature_groups(d)
    f.update(sentence_nli=[d['sentence_nli_precision']],summac_only=[d['summac_zs']])
    return [v for k in CONFIGS[kind] for v in f[k]]
def model():return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=0))
def local(root,out):
    m=json.loads((root/'run_manifest.json').read_text()); raw=(root/'response_results.jsonl').read_bytes()
    if sha(raw)!=m['response_results_sha256']:raise ValueError('Raw result hash mismatch')
    rows=[json.loads(s) for s in raw.splitlines() if s.strip()]; results=[]; deltas=[]; preds=[]; transfer=[]
    # A low-cost, published lexical reference comparator. NLTK was already a dependency.
    from nltk.translate.chrf_score import sentence_chrf
    ds=json.loads((root/'dataset_manifest.json').read_text()); taskbytes=(root/'tasks.jsonl').read_bytes()
    if sha(taskbytes)!=ds['tasks_sha256'] or sha((root/'dataset_manifest.json').read_bytes())!=m['dataset_manifest_sha256']:raise ValueError('Dataset hash mismatch')
    tasks={t['id']:t for t in map(json.loads,taskbytes.splitlines()) if t}
    new_scores={}
    for r in rows:
        if r['kind']!='natural' or r['status']!='COMPLETE':continue
        t=tasks[r['task_id']];ref='\n'.join(t['units'][x] for x in sorted(t['gold_ids']))
        new_scores[r['id']]=sentence_chrf(ref,r['text'],min_len=1,max_len=6,beta=2,ignore_whitespace=True)
    lex=[]; lexdelta=[]
    for reader in ('reader1','reader2'):
        common=[r for r in rows if r['kind']=='natural' and r[reader+'_status']=='COMPLETE' and all(r[s+'_status']=='COMPLETE' for s in ('nli','lexical','direct','summac'))]
        d=[r for r in common if r['split']=='dev']; t=[r for r in common if r['split']=='eval']; yd=np.array([r[reader]['correct'] for r in d]);yt=np.array([r[reader]['correct'] for r in t]); gd=np.array([r['task_id'] for r in d]);gt=np.array([r['task_id'] for r in t]);
        if set(gd)&set(gt):raise ValueError('Task leakage')
        folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=20261214).split(np.zeros(len(d)),yd,gd)); pred={};
        for name in CONFIGS:
            x=np.array([feat(r,name) for r in d]);xx=np.array([feat(r,name) for r in t]);oof=np.zeros(len(d))
            if not np.isfinite(x).all() or not np.isfinite(xx).all():raise ValueError('Nonfinite features')
            for tr,va in folds:
                if len(set(yd[tr]))<2:raise ValueError('Single-class dev fold')
                oof[va]=model().fit(x[tr],yd[tr]).predict_proba(x[va])[:,1]
            p=model().fit(x,yd).predict_proba(xx)[:,1];pred[name]=p
            results.append(dict(reader=reader,configuration=name,dev_n=len(d),eval_n=len(t),dev_oof_auroc=roc_auc_score(yd,oof),eval_auroc=roc_auc_score(yt,p),eval_auprc=average_precision_score(yt,p),eval_brier=brier_score_loss(yt,p)))
            for gen in sorted({r['generator'] for r in d}):
                tr=np.array([r['generator']==gen for r in d]);te=np.array([r['generator']!=gen for r in t]);
                if len(set(yd[tr]))<2 or len(set(yt[te]))<2:continue
                pp=model().fit(x[tr],yd[tr]).predict_proba(xx[te])[:,1]
                transfer.append(dict(reader=reader,configuration=name,train_generator=gen,dev_n=int(tr.sum()),other_generator_eval_n=int(te.sum()),auroc=roc_auc_score(yt[te],pp),auprc=average_precision_score(yt[te],pp)))
            print(reader,name,'complete',flush=True)
        deltas+=compare(reader,yt,gt,pred,'full_dsg')
        x=np.array([[new_scores[r['id']]] for r in d]);xx=np.array([[new_scores[r['id']]] for r in t]);oof=np.zeros(len(d))
        for tr,va in folds:oof[va]=model().fit(x[tr],yd[tr]).predict_proba(x[va])[:,1]
        pp=model().fit(x,yd).predict_proba(xx)[:,1]
        lex.append(dict(reader=reader,metric='chrF2_nltk_dev_calibrated',dev_n=len(d),eval_n=len(t),dev_oof_auroc=roc_auc_score(yd,oof),eval_auroc=roc_auc_score(yt,pp),raw_eval_auroc=roc_auc_score(yt,xx[:,0]),eval_auprc=average_precision_score(yt,pp),eval_brier=brier_score_loss(yt,pp)))
        lexdelta+=compare(reader,yt,gt,{'full_dsg':pred['full_dsg'],'chrF2_nltk_dev_calibrated':pp},'full_dsg')
        for i,r in enumerate(t):preds.append(dict(reader=reader,task_id=r['task_id'],response_id=r['id'],generator=r['generator'],correct=yt[i],**{k:v[i] for k,v in pred.items()}))
    writecsv(out/'new_lexical_baselines.csv',lex);writecsv(out/'new_lexical_bootstrap.csv',lexdelta)
    writecsv(out/'feature_ablations.csv',results);writecsv(out/'ablation_bootstrap.csv',deltas);writecsv(out/'generator_transfer.csv',transfer);writecsv(out/'ablation_predictions.csv',preds)

def main():
    p=argparse.ArgumentParser();s=p.add_mutually_exclusive_group(required=True);s.add_argument('--archive',type=Path);s.add_argument('--local-results',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out=a.out.resolve(); source=(a.local_results or a.archive).resolve();
    if a.local_results and (a.out==source or source in a.out.parents):raise ValueError('Output must be outside original results directory')
    a.out.mkdir(parents=True,exist_ok=False)
    if a.archive:archive(a.archive,a.out)
    else:local(a.local_results,a.out)
    (a.out/'extension_manifest.json').write_text(json.dumps({'exploratory':True,'seed':SEED,'bootstrap_resamples':NBOOT,'source':str(source),'script_sha256':sha(Path(__file__).read_bytes()),'no_api_calls':True,'outputs':{f.name:sha(f.read_bytes()) for f in a.out.glob('*.csv')}},indent=2))
    print('COMPLETE:',a.out)
if __name__=='__main__':main()
