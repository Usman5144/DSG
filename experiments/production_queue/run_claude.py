#!/usr/bin/env python3
"""Second-model-only, sequential DSG extension. No automatic retry or fallback."""
import argparse, collections, csv, datetime, fcntl, getpass, importlib.metadata, json, os, pathlib, sqlite3, sys, time, urllib.request, urllib.error, zipfile
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
MODEL='claude-sonnet-5-5'; URL='https://api.relayrouter.app/v1/chat/completions'; MAX_TOKENS=1024
PRICE_IN=.1765; PRICE_OUT=.8824
STAGES=('nli','lexical','summac','direct','reader1','reader2')
EXPECTED={('fever','dev'):150,('fever','eval'):300,('scifact','dev'):80,('scifact','eval'):100}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None

def reqkey(t):return t['id']+'|'+MODEL

def pilot_selection(tasks, digest):
    picked=[]
    for ds,n in [('fever',10),('scifact',5)]:
        for label in ('entailment','contradiction'):
            cand=sorted((t for t in tasks if t['split']=='dev' and t['dataset']==ds and t['label']==label),key=lambda t:digest(['DSG-api-pilot-20261216',t['id']]))
            if len(cand)<n:raise ValueError('Insufficient development pilot candidates')
            picked+=cand[:n]
    assert len(picked)==30
    return picked

def verify(project):
    # Source path is read only; no prepare(), no model_manifest() mutation.
    sys.path.insert(0,str(project))
    import core, experiment, analysis
    root=project/'results_full_local'; expected=json.loads((HERE/'original_run_manifest.json').read_text())
    manifest=json.loads((root/'run_manifest.json').read_text())
    if expected!=manifest:raise ValueError('Original run manifest differs from the supplied finished results ZIP')
    for name in ('dataset_manifest','model_manifest','response_results'):
        file=root/(name+('.jsonl' if name=='response_results' else '.json'))
        if core.filehash(file)!=manifest[name+'_sha256']:raise ValueError('Original file hash mismatch: '+name)
    ds=json.loads((root/'dataset_manifest.json').read_text()); m=json.loads((root/'model_manifest.json').read_text())
    if core.filehash(root/'tasks.jsonl')!=ds['tasks_sha256']:raise ValueError('Frozen task hash mismatch')
    for name,h in m['code_sha256'].items():
        if core.filehash(project/name)!=h:raise ValueError('Original source hash mismatch: '+name)
    for name,v in m['versions'].items():
        if importlib.metadata.version(name)!=v:raise ValueError('Frozen package mismatch: '+name)
    pv=m['repair_history'][-1]['protobuf_version']
    if importlib.metadata.version('protobuf')!=pv:raise ValueError('Frozen protobuf version mismatch')
    tasks=list(core.readlines(root/'tasks.jsonl')); originals=list(core.readlines(root/'response_results.jsonl'))
    if collections.Counter((t['dataset'],t['split']) for t in tasks)!=EXPECTED or len({t['id'] for t in tasks})!=630:raise ValueError('Unexpected frozen task cohort')
    if len({r['id'] for r in originals})!=len(originals) or sum(r['kind']=='natural' for r in originals)!=1260:raise ValueError('Unexpected original response cohort')
    if core.filehash(HERE/'original_model_fits.json')!=manifest['analysis_files']['model_fits.json']:raise ValueError('Original fitted model hash mismatch')
    return core,experiment,analysis,tasks,originals,m

def previous_gpt(project,core,tasks):
    root=project/'results_api_01_gpt-6.2-sol'
    expected=json.loads((HERE/'gpt_completed_manifest.json').read_text())
    if json.loads((root/'run_manifest.json').read_text())!=expected:
        raise ValueError('GPT run manifest differs from reviewed archive')
    for name in ('response_results','response_manifest'):
        if core.filehash(root/(name+'.jsonl'))!=expected[name+'_sha256']:
            raise ValueError('GPT record hash mismatch: '+name)
    if expected['source_run_manifest_sha256']!=core.filehash(HERE/'original_run_manifest.json'):
        raise ValueError('GPT source manifest mismatch')
    rows=list(core.readlines(root/'response_results.jsonl'))
    tmap={t['id']:t for t in tasks}
    if len(rows)!=630 or {r['task_id'] for r in rows}!=set(tmap) or len({r['id'] for r in rows})!=630:
        raise ValueError('Unexpected GPT cohort')
    for r in rows:
        t=tmap[r['task_id']]
        if r['generator']!='gpt-6.2-sol' or r['kind']!='natural' or r['split']!=t['split'] or r['dataset']!=t['dataset'] or r['gold_label']!=t['label'] or r['status']!='COMPLETE':
            raise ValueError('GPT response metadata mismatch')
    return rows

def generate(ledger,tasks,exp,core,opener,key):
    for i,t in enumerate(tasks,1):
        k=reqkey(t); old=ledger.get('paid',k)
        if old is not None:continue
        payload={'model':MODEL,'messages':[{'role':'user','content':exp.prompt(t)}],'max_tokens':MAX_TOKENS}
        meta={'task_id':t['id'],'generator':MODEL,'split':t['split'],'dataset':t['dataset'],'request_sha256':core.digest(payload)}
        if not ledger.reserve('paid',k,meta,630):continue
        start=time.monotonic()
        try:
            req=urllib.request.Request(URL,data=core.stable(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
            with opener.open(req,timeout=180) as f:res=json.loads(f.read())
            c=res['choices'][0]; txt=c['message'].get('content'); finish=c.get('finish_reason'); usage=res.get('usage'); returned=res.get('model')
            ok=isinstance(txt,str) and bool(txt.strip()) and finish=='stop'
            ledger.put('paid',k,'COMPLETE' if ok else 'FAILED',{**meta,'text':txt if isinstance(txt,str) else '', 'finish_reason':finish,'usage':usage,'returned_model':returned,'response_id':res.get('id'),'latency_s':time.monotonic()-start})
        except urllib.error.HTTPError as e:
            ledger.put('paid',k,'FAILED',{**meta,'error':'HTTP '+str(e.code),'latency_s':time.monotonic()-start})
            raise SystemExit(f'Provider HTTP {e.code}: stopped; reserved request will not be replayed. Inspect account before resuming.')
        except Exception as e:
            # An ambiguous provider call is durable, not retried automatically.
            ledger.put('paid',k,'UNKNOWN',{**meta,'error':type(e).__name__,'latency_s':time.monotonic()-start})
            raise SystemExit('Ambiguous paid call: stopped without retry; inspect provider billing/logs.')
        if ledger.get('paid',k)[1].get('returned_model') != MODEL:raise SystemExit('Unexpected returned model ID; stop and inspect gateway. No automatic retry.')
        print(f'Generation {i}/{len(tasks)} {t["id"]}: {ledger.get("paid",k)[0]} (total reserved {len(ledger.all("paid"))}/630)',flush=True)
        # A cluster of empty/truncated responses should not consume hundreds of calls.
        recent=ledger.all('paid');
        if len(recent)>=10 and sum(s=='COMPLETE' for _,s,_ in recent)/len(recent)<.8:raise SystemExit('Completion fraction below 80%; stopped for investigation; no automatic retry.')

def rows_for(tasks,ledger,core):
    rows=[]
    for t in tasks:
        got=ledger.get('paid',reqkey(t))
        if got is None:raise ValueError('Missing planned request record')
        st,r=got
        rows.append({'id':core.digest([t['id'],'natural',MODEL]),'task_id':t['id'],'kind':'natural','generator':MODEL,'text':r.get('text',''),'status':st,'selected_ids':None})
    return rows

def evaluate(out,tasks,rows,ledger,m,exp,core):
    tmap={t['id']:t for t in tasks}
    for name,fn in [('NLI/CFR/DSG',exp.metric_nli),('ROUGE/BERTScore',exp.metric_lexical),('SummaC-ZS',exp.metric_summac),('Direct sufficiency',exp.direct_judge),('Independent readers',exp.readers)]:
        print('Evaluating:',name,flush=True);fn(ledger,tmap,rows,m)
    core.write_jsonl(out/'response_manifest.jsonl',rows)
    return exp.export(out,tasks,rows,ledger)

def common(r,reader):return r['status']=='COMPLETE' and all(r[s+'_status']=='COMPLETE' for s in ('nli','lexical','summac','direct',reader))

def usage_report(ledger):
    records=ledger.all('paid'); valid=[]; missing=0
    for _,_,r in records:
        u=r.get('usage');
        if isinstance(u,dict) and all(isinstance(u.get(k),int) and u[k]>=0 for k in ('prompt_tokens','completion_tokens')):valid.append(u)
        else:missing+=1
    a=sum(u['prompt_tokens'] for u in valid);b=sum(u['completion_tokens'] for u in valid)
    return {'reserved':len(records),'status_counts':dict(collections.Counter(s for _,s,_ in records)), 'prompt_tokens_reported':a,'completion_tokens_reported':b,'usage_missing_or_invalid':missing,'estimated_cost_usd_reported_tokens':(a*PRICE_IN+b*PRICE_OUT)/1e6,'returned_models':dict(collections.Counter(str(r.get('returned_model')) for _,_,r in records)), 'note':'Not invoice data; excludes hidden/missing usage and possible gateway fees.'}

def report_pilot(rows,ledger):
    u=usage_report(ledger); successes=sum(r['status']=='COMPLETE' for r in rows)
    counts={reader:sum(common(r,reader) for r in rows) for reader in ('reader1','reader2')}
    # Word-budget deviations are observed, not silently edited or dropped.
    return {'pilot_tasks':len(rows),'complete':successes,'common_scored':counts,'over_120_words':sum(r['status']=='COMPLETE' and len(r['text'].split())>120 for r in rows),'gate_pass':len(rows)==30 and successes>=27 and min(counts.values())>=24 and u['usage_missing_or_invalid']==0 and not any(s in u['status_counts'] for s in ('STARTED','UNKNOWN')) and set(u['returned_models'])=={MODEL},'usage':u,'note':'Operational gate only; no selection by DSG predictive performance. Check returned model and invoice manually before full authorization.'}

def supplementary(out,rows,originals,tasks,ana):
    """Same-model dev-fit ablations + original-local frozen transfer; no evaluation-set selection."""
    import numpy as np
    from scipy.special import expit
    from sklearn.model_selection import StratifiedGroupKFold
    from nltk.translate.chrf_score import sentence_chrf
    import strengthen_helpers as sh
    from core import passage
    tmap={t['id']:t for t in tasks}; fit=json.loads((HERE/'original_model_fits.json').read_text()); ab=[]; transfer=[]; deltas=[]; predictions=[]; notes=[]
    for reader in ('reader1','reader2'):
        dev=[r for r in rows if r['split']=='dev' and common(r,reader)]; ev=[r for r in rows if r['split']=='eval' and common(r,reader)]
        yd=np.array([r[reader]['correct'] for r in dev]); y=np.array([r[reader]['correct'] for r in ev]); gd=np.array([r['task_id'] for r in dev]); g=np.array([r['task_id'] for r in ev]);
        if set(gd)&set(g):raise ValueError('Task leakage')
        if len(set(y))<2:notes.append({'reader':reader,'status':'heldout single class or empty; AUROC not evaluable'});continue
        # Original local fitted model weights: no training on API responses.
        if fit[reader]['status']=='COMPLETE':
            pp={}
            for name,params in fit[reader]['fit_parameters'].items():
                x=np.array([ana.vec(ana.features(r),name) for r in ev]);p=expit(((x-np.array(params['mean']))/np.array(params['scale']))@np.array(params['coef'])+params['intercept']);pp[name]=p
                for ds in ('all','fever','scifact'):
                    ix=np.array([ds=='all' or r['dataset']==ds for r in ev]);transfer.append({'reader':reader,'dataset':ds,'metric':name,**ana.metrics(y[ix].tolist(),p[ix])})
            for i,r in enumerate(ev):predictions.append({'reader':reader,'regime':'original_local_frozen','task_id':r['task_id'],'response_id':r['id'],'correct':int(y[i]),**{k:float(v[i]) for k,v in pp.items()}})
            deltas.extend({'regime':'original_local_frozen',**x} for x in sh.compare(reader,y,g,pp,'learned_dsg'))
        if len(set(yd))<2:notes.append({'reader':reader,'status':'development single class or empty; within-model fits not evaluable'});continue
        min_groups=min(len(set(gd[yd==c])) for c in (0,1))
        if min_groups<2:notes.append({'reader':reader,'status':'fewer than 2 development groups in class'});continue
        folds=list(StratifiedGroupKFold(n_splits=min(5,min_groups),shuffle=True,random_state=20261214).split(np.zeros(len(dev)),yd,gd)); pp={}
        def chrf(r):
            t=tmap[r['task_id']];return sentence_chrf(passage(t['gold_ids'],t['units']),r['text'],min_len=1,max_len=6,beta=2,ignore_whitespace=True)
        for name in [*sh.CONFIGS,'chrF2']:
            x=np.array([[chrf(r)] if name=='chrF2' else sh.feat(r,name) for r in dev]);xx=np.array([[chrf(r)] if name=='chrF2' else sh.feat(r,name) for r in ev]);oof=np.zeros(len(dev))
            for tr,va in folds:
                oof[va]=sh.model().fit(x[tr],yd[tr]).predict_proba(x[va])[:,1] if len(set(yd[tr]))>1 else float(yd[tr].mean())
            p=sh.model().fit(x,yd).predict_proba(xx)[:,1];pp[name]=p
            ab.append({'reader':reader,'configuration':name,'dev_n':len(dev),'dev_oof_auroc':ana.metrics(yd.tolist(),oof)['auroc'],**ana.metrics(y.tolist(),p)})
        deltas.extend({'regime':'api_dev_fit',**x} for x in sh.compare(reader,y,g,pp,'full_dsg'))
        for i,r in enumerate(ev):predictions.append({'reader':reader,'regime':'api_dev_fit','task_id':r['task_id'],'response_id':r['id'],'correct':int(y[i]),**{k:float(v[i]) for k,v in pp.items()}})
    for name,rs in [('feature_ablations.csv',ab),('local_to_api_transfer.csv',transfer),('supplementary_bootstrap.csv',deltas),('supplementary_predictions.csv',predictions)]:ana.csvwrite(out/name,rs)
    from core import write_json
    write_json(out/'supplementary_status.json',{'notes':notes,'interpretation':'Exploratory. Original local frozen transfer uses unchanged local dev fits. API dev fits use only API development responses. Confidence intervals unadjusted.'})

def baseline_intervals(out,ana):
    import numpy as np
    import strengthen_helpers as sh
    with (out/'heldout_predictions.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    results=[]
    for reader in ('reader1','reader2'):
        rr=[r for r in rows if r['reader']==reader]
        if not rr or len({r['correct'] for r in rr})<2:continue
        names=[k for k in rr[0] if k not in ('reader','response_id','task_id','dataset','generator','correct')]
        preds={k:np.array([float(r[k]) for r in rr]) for k in names}
        results.extend(sh.compare(reader,[int(r['correct']) for r in rr],[r['task_id'] for r in rr],preds,'learned_dsg'))
    ana.csvwrite(out/'all_baseline_bootstrap.csv',results)

def subgroup_auc(out,ana):
    with (out/'heldout_predictions.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    records=[];summary=[]
    for reader in ('reader1','reader2'):
        rr=[r for r in rows if r['reader']==reader]
        if not rr:continue
        keys=[k for k in rr[0] if k not in ('reader','response_id','task_id','dataset','generator','correct')]
        for name in keys:
            for mode,fields in [('dataset',('dataset',)),('generator_dataset',('generator','dataset'))]:
                groups=collections.defaultdict(list)
                for r in rr:groups[tuple(r[f] for f in fields)].append(r)
                values=[]
                for g,rs in sorted(groups.items()):
                    y=[int(r['correct']) for r in rs];p=[float(r[name]) for r in rs]
                    auc=ana.metrics(y,p)['auroc'] if len(set(y))==2 else None
                    if auc is not None:values.append(auc)
                    records.append({'reader':reader,'metric':name,'grouping':mode,'group':'|'.join(g),'n':len(y),'positive':sum(y),'auroc':auc})
                summary.append({'reader':reader,'metric':name,'grouping':mode,'groups_total':len(groups),'groups_evaluable':len(values),'macro_auroc':sum(values)/len(values) if values else None})
    ana.csvwrite(out/'within_group_auroc.csv',records);ana.csvwrite(out/'macro_auroc.csv',summary)

def main():
    global PRICE_IN,PRICE_OUT
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path.cwd());p.add_argument('--phase',choices=('pilot','full','status'),required=True);p.add_argument('--price-in',type=float,default=PRICE_IN);p.add_argument('--price-out',type=float,default=PRICE_OUT);args=p.parse_args();project=args.project.resolve()
    import math
    if not all(math.isfinite(x) and x>=0 for x in (args.price_in,args.price_out)):raise ValueError('Invalid estimate rates')
    PRICE_IN,PRICE_OUT=args.price_in,args.price_out
    core,exp,ana,tasks,originals,m=verify(project);gpt=previous_gpt(project,core,tasks);out=project/'results_api_02_claude-sonnet-5-5';out.mkdir(exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pilot=pilot_selection(tasks,core.digest);pilot_ids={t['id'] for t in pilot};ordered=pilot+[t for t in tasks if t['id'] not in pilot_ids and t['split']=='dev']+[t for t in tasks if t['split']=='eval']
        config={'model':MODEL,'url':URL,'max_tokens':MAX_TOKENS,'planned':630,'pilot_ids':[t['id'] for t in pilot],'ordered_task_ids':[t['id'] for t in ordered],'prices_usd_per_million':[PRICE_IN,PRICE_OUT],'price_date':'2026-12-16','price_basis':'Planning estimate, routing-group-specific; account invoice not verified','gpt_manifest_sha256':core.filehash(HERE/'gpt_completed_manifest.json'),'source_manifest_sha256':core.filehash(HERE/'original_run_manifest.json'),'runner_sha256':core.filehash(__file__),'helpers_sha256':core.filehash(HERE/'strengthen_helpers.py'),'prompt_policy':'Original prompt; no tools; no sampling overrides; gateway defaults; 1024 requested cap differs from local 256.'}
        cp=out/'extension_config.json'
        if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('Frozen extension configuration mismatch')
        if not cp.exists():core.write_json(cp,config)
        class ProgressLedger(exp.Ledger):
            def __init__(self,path):super().__init__(path);self.count=collections.Counter()
            def put(self,stage,key,status,data):
                super().put(stage,key,status,data);self.count[stage]+=1
                if stage in STAGES and self.count[stage]%25==0:print(f'  {stage}: {self.count[stage]} newly scored',flush=True)
        ledger=ProgressLedger(out/'experiment.sqlite3'); existing=ledger.all('paid'); allowed={reqkey(t) for t in tasks}
        if any(k not in allowed for k,_,_ in existing) or len(existing)>630:raise ValueError('Unexpected paid ledger records')
        if args.phase=='status':print(json.dumps(usage_report(ledger),indent=2));return
        if any(st in ('STARTED','UNKNOWN') or (rec.get('returned_model') is not None and rec['returned_model']!=MODEL) for _,st,rec in existing):
            raise SystemExit('Unresolved paid request or unexpected returned model; inspect provider records before further execution. No automatic retry.')
        if args.phase=='pilot' and any(k not in {reqkey(t) for t in pilot} for k,_,_ in existing):raise SystemExit('Full phase has already started; use --phase status or full.')
        scope=pilot if args.phase=='pilot' else ordered
        if args.phase=='full':
            pp=out/'pilot_report.json'
            if not pp.exists() or not json.loads(pp.read_text())['gate_pass']:raise SystemExit('Pilot not passed; full phase blocked.')
        pending=[t for t in scope if ledger.get('paid',reqkey(t)) is None]
        if pending:
            print(f'{MODEL}: {len(pending)} new requests; maximum 630 reservations total. Public FEVER/SciFact source text sent to RelayRouter. Planning rates ${PRICE_IN}/${PRICE_OUT} per 1M input/output. Not a billing cap.',flush=True)
            print('Verify your routing group and account rates before approval. Estimates are not invoice data.',flush=True)
            if args.phase=='full':print('Check pilot returned model, usage and actual account billing before approving.',flush=True)
            word='APPROVE PILOT' if args.phase=='pilot' else 'APPROVE FULL'
            if input(f'Type {word} to authorize: ').strip()!=word:raise SystemExit('Not authorized; no paid requests.')
            key=os.environ.get('RELAYROUTER_API_KEY') or getpass.getpass('RelayRouter API key (hidden): ')
            if not key.strip():raise SystemExit('Missing API key')
            generate(ledger,scope,exp,core,urllib.request.build_opener(NoRedirect()),key)
        rows=rows_for(scope,ledger,core);results=evaluate(out,scope,rows,ledger,m,exp,core)
        if args.phase=='pilot':
            report=report_pilot(results,ledger);core.write_json(out/'pilot_report.json',report);print(json.dumps(report,indent=2));print('PILOT COMPLETE — full phase not started.',flush=True);return
        # Same controlled outcomes reused once; not an independent H1 replication.
        controls=[r for r in originals if r['kind']!='natural'];ana.analyze(controls+results,out/'analysis_api_only');ana.analyze(originals+gpt+results,out/'analysis_pooled_4_generators')
        supplementary(out/'analysis_api_only',results,originals,tasks,ana)
        supplementary(out/'analysis_pooled_4_generators',[r for r in originals+gpt+results if r['kind']=='natural'],originals,tasks,ana)
        baseline_intervals(out/'analysis_api_only',ana);baseline_intervals(out/'analysis_pooled_4_generators',ana)
        subgroup_auc(out/'analysis_api_only',ana);subgroup_auc(out/'analysis_pooled_4_generators',ana)
        core.write_json(out/'generation_summary.json',usage_report(ledger));core.write_jsonl(out/'generation_resources.jsonl',[{'job':k,'status':s,**{a:b for a,b in r.items() if a!='text'}} for k,s,r in ledger.all('paid')]);
        files=[out/x for x in ('extension_config.json','pilot_report.json','generation_summary.json','generation_resources.jsonl')]+[f for d in ('analysis_api_only','analysis_pooled_4_generators') for f in sorted((out/d).glob('*')) if f.is_file()]
        core.write_json(out/'run_manifest.json',{'exploratory_extension':True,'model':MODEL,'planned_natural':630,'paid_attempts':len(ledger.all('paid')),'completed_natural':sum(r['status']=='COMPLETE' for r in rows),'response_results_sha256':core.filehash(out/'response_results.jsonl'),'response_manifest_sha256':core.filehash(out/'response_manifest.jsonl'),'source_run_manifest_sha256':core.filehash(HERE/'original_run_manifest.json'),'gpt_manifest_sha256':core.filehash(HERE/'gpt_completed_manifest.json'),'prior_gpt_rows_reused':len(gpt),'controlled_rows_reused':len(controls),'files':{str(f.relative_to(out)):core.filehash(f) for f in files}})
        files.append(out/'run_manifest.json');archive=out/'DSG_API_02_RESULTS.zip';tmp=archive.with_suffix('.tmp');
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for f in files:z.write(f,str(f.relative_to(out)))
        tmp.replace(archive);print('COMPLETE:',archive,flush=True)
if __name__=='__main__':main()
