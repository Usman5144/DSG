#!/usr/bin/env python3
"""Resume only the reviewed passing pilots, one complete model at a time."""
import argparse, collections, csv, fcntl, getpass, json, os, time, urllib.request, zipfile
from pathlib import Path
import sweep as sw
import run_claude as r
HERE=Path(__file__).resolve().parent
with (HERE/'reviewed_pilot_ranking.csv').open(newline='') as f:
    RANKED=sorted((x for x in csv.DictReader(f) if x['status']=='PASS' and x['full_run_priority'] and x['already_full']=='False'),key=lambda x:int(x['full_run_priority']))
QUEUE=[x['model_id'] for x in RANKED]
EXPECTED_QUEUE=['mimo-v2.6-pro','kimi-k2.6','deepseek-v4-pro','gpt-6.3-astra','grok-4.3','gemini-4-neon','claude-opus-5-5','MiniMax-M4','qwen4-max']
if QUEUE!=EXPECTED_QUEUE:raise ValueError('Unexpected approved model queue')
DIAG=collections.defaultdict(dict)
for line in (HERE/'reviewed_pilot_diagnostics.jsonl').read_text().splitlines():
    x=json.loads(line)
    if x['model_id'] in QUEUE:
        if x['task_id'] in DIAG[x['model_id']]:raise ValueError('Duplicate reviewed task')
        DIAG[x['model_id']][x['task_id']]=x

def jread(p):return json.loads(p.read_text())
def archive_path(out,model):return out/f'DSG_API_{sw.QUEUE.index(model)+1:02d}_RESULTS.zip'
def validate_pilot(out,model,pilot,core,exp,records):
    ids=[t['id'] for t in pilot]
    expected={'model':model,'url':r.URL,'max_tokens':r.MAX_TOKENS,'pilot_ids':ids,'source_manifest_sha256':core.filehash(HERE/'original_run_manifest.json'),'generation_runner_sha256':core.filehash(HERE/'run_claude.py'),'prompt_policy':'Original prompt; no tools or sampling overrides; gateway defaults; 1024 completion cap','max_pilot_reservations':30,'planned_full_tasks':630}
    if jread(out/'sweep_config.json')!=expected:raise ValueError('Frozen sweep configuration differs: '+model)
    report=jread(out/'pilot_report.json'); state=jread(out/'sweep_state.json')
    if state.get('stop') or not report.get('gate_pass'):raise ValueError('Pilot gate failed: '+model)
    subset=[(k,s,d) for k,s,d in records if k in {i+'|'+model for i in ids}]
    if len(subset)!=30 or set(DIAG[model])!=set(ids):raise ValueError('Incomplete reviewed pilot: '+model)
    reviewed=next(x for x in RANKED if x['model_id']==model)
    check=sw.summarize(model,subset,report,state.get('scoring_seconds'))
    if check['status']!='PASS' or check['complete']!=int(reviewed['complete']):raise ValueError('Live pilot differs from reviewed gate')
    for k,s,d in subset:
        q={'model_id':model,'task_id':d.get('task_id'),'status':s,'finish_reason':d.get('finish_reason'),'returned_model':d.get('returned_model'),'error':d.get('error'),'visible_chars':len(d.get('text') or ''),'latency_s':d.get('latency_s'),'usage':d.get('usage')}
        if q!=DIAG[model].get(d.get('task_id')):raise ValueError('Pilot record differs from reviewed diagnostics: '+k)
    return report

def validate_records(records,tasks,model,core,exp):
    tmap={t['id']+'|'+model:t for t in tasks}
    if len(records)>630 or any(k not in tmap for k,_,_ in records):raise ValueError('Unexpected reservation cohort')
    for k,s,d in records:
        t=tmap[k]; payload={'model':model,'messages':[{'role':'user','content':exp.prompt(t)}],'max_tokens':r.MAX_TOKENS}
        if d.get('request_sha256')!=core.digest(payload) or any(d.get(field)!=val for field,val in [('task_id',t['id']),('generator',model),('split',t['split']),('dataset',t['dataset'])]):raise ValueError('Request identity mismatch: '+k)
        if s not in ('COMPLETE','FAILED') or d.get('returned_model')!=model:raise ValueError('Unresolved/HTTP/model-ID request; inspect billing before any new calls: '+k)
        if s=='COMPLETE' and (d.get('finish_reason')!='stop' or not isinstance(d.get('text'),str) or not d['text'].strip()):raise ValueError('Invalid completion record: '+k)
    if len(records)>=10 and sum(s=='COMPLETE' for _,s,_ in records)/len(records)<.8:raise ValueError('Prior completion fraction below 80%')

def verified_completed(project,model,core,tasks):
    out=sw.path_for(project,model); arc=archive_path(out,model); mp=out/'run_manifest.json'
    if not arc.exists():return None
    if not mp.exists():raise ValueError('Archive exists without manifest: '+model)
    m=jread(mp)
    if m.get('model')!=model or m.get('paid_attempts')!=630 or m.get('planned_natural')!=630:raise ValueError('Unexpected completed manifest: '+model)
    for name in ('response_manifest','response_results'):
        if core.filehash(out/(name+'.jsonl'))!=m[name+'_sha256']:raise ValueError('Completed response hash mismatch: '+model)
    for name,h in m['files'].items():
        if core.filehash(out/name)!=h:raise ValueError('Completed output hash mismatch: '+model+'/'+name)
    with zipfile.ZipFile(arc) as z:
        if z.testzip() or json.loads(z.read('run_manifest.json'))!=m:raise ValueError('Completed archive integrity failure: '+model)
        import hashlib
        for name,h in m['files'].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=h:raise ValueError('Archive hash mismatch: '+model+'/'+name)
    rows=list(core.readlines(out/'response_results.jsonl'));tmap={t['id']:t for t in tasks}
    if len(rows)!=630 or {x['task_id'] for x in rows}!=set(tmap) or len({x['id'] for x in rows})!=630:raise ValueError('Completed cohort mismatch: '+model)
    for x in rows:
        t=tmap[x['task_id']]
        if x['generator']!=model or x['kind']!='natural' or x['split']!=t['split'] or x['dataset']!=t['dataset'] or x['gold_label']!=t['label']:raise ValueError('Completed row metadata mismatch: '+model)
    return rows

def write_usage(out,ledger,core,rate):
    u=r.usage_report(ledger)
    if rate is None:u['estimated_cost_usd_reported_tokens']=None
    else:u['estimated_cost_usd_reported_tokens']=(u['prompt_tokens_reported']*rate[0]+u['completion_tokens_reported']*rate[1])/1e6
    u['account_rates_supplied']=list(rate) if rate is not None else None
    core.write_json(out/'generation_summary.json',u)
    core.write_jsonl(out/'generation_resources.jsonl',[{'job':k,'status':s,**{a:b for a,b in d.items() if a!='text'}} for k,s,d in ledger.all('paid')])

def run_one(project,model,core,exp,ana,tasks,originals,manifest,prior,key,rate):
    out=sw.path_for(project,model);r.MODEL=model
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done=verified_completed(project,model,core,tasks)
        if done is not None:print('ALREADY COMPLETE:',model,flush=True);return done
        pilot=r.pilot_selection(tasks,core.digest);ids={x['id'] for x in pilot};ordered=pilot+[t for t in tasks if t['id'] not in ids and t['split']=='dev']+[t for t in tasks if t['split']=='eval']
        if not (out/'experiment.sqlite3').is_file():raise ValueError('Pilot ledger missing: '+model)
        class ProgressLedger(exp.Ledger):
            def __init__(self,p):super().__init__(p);self.count=collections.Counter()
            def put(self,stage,k,status,data):
                super().put(stage,k,status,data);self.count[stage]+=1
                if stage in r.STAGES and self.count[stage]%25==0:print(f'  {stage}: {self.count[stage]} newly scored',flush=True)
        ledger=ProgressLedger(out/'experiment.sqlite3')
        try:
            existing=ledger.all('paid');validate_pilot(out,model,pilot,core,exp,existing);validate_records(existing,tasks,model,core,exp)
            cp=out/'full_queue_config.json'
            config={'model':model,'planned':630,'ordered_task_ids':[t['id'] for t in ordered],'sweep_config_sha256':core.filehash(out/'sweep_config.json'),'pilot_report_sha256':core.filehash(out/'pilot_report.json'),'source_manifest_sha256':core.filehash(HERE/'original_run_manifest.json'),'runner_sha256':core.filehash(HERE/'run_claude.py'),'launcher_sha256':core.filehash(__file__),'helpers_sha256':core.filehash(HERE/'strengthen_helpers.py'),'account_rates_supplied':list(rate) if rate is not None else None,'prior_models':sorted({x['generator'] for x in prior}),'prior_rows_sha256':core.digest(prior)}
            if cp.exists() and jread(cp)!=config:raise ValueError('Frozen full-run configuration mismatch; use original rates and completed cohort: '+model)
            if not cp.exists():core.write_json(cp,config)
            pending=630-len(existing);print(f'\n=== FULL {model}: {pending} new requests; {len(existing)}/630 already reserved ===',flush=True)
            start=time.monotonic();r.generate(ledger,ordered,exp,core,urllib.request.build_opener(r.NoRedirect()),key)
            rows=r.rows_for(ordered,ledger,core);write_usage(out,ledger,core,rate)
            print('Generation stage finished; local evaluation begins.',flush=True)
            results=r.evaluate(out,ordered,rows,ledger,manifest,exp,core)
            controls=[x for x in originals if x['kind']!='natural'];pooled=originals+prior+results
            pooled_name=f'analysis_pooled_{len({x["generator"] for x in pooled if x["kind"]=="natural"})}_generators'
            for dirname,cohort,natural in [('analysis_api_only',controls+results,results),(pooled_name,pooled,[x for x in pooled if x['kind']=='natural'])]:
                dest=out/dirname;print('Analyzing:',dirname,flush=True);ana.analyze(cohort,dest);r.supplementary(dest,natural,originals,tasks,ana);r.baseline_intervals(dest,ana);r.subgroup_auc(dest,ana)
            core.write_json(out/'full_queue_timing.json',{'seconds_this_execution':time.monotonic()-start,'note':'Excludes earlier sessions; API latency separately recorded.'})
            files=[out/n for n in ('full_queue_config.json','sweep_config.json','pilot_report.json','generation_summary.json','generation_resources.jsonl','response_manifest.jsonl','response_results.jsonl','full_queue_timing.json')]+[f for d in ('analysis_api_only',pooled_name) for f in sorted((out/d).glob('*')) if f.is_file()]
            man={'exploratory_extension':True,'model':model,'planned_natural':630,'paid_attempts':len(ledger.all('paid')),'completed_natural':sum(x['status']=='COMPLETE' for x in rows),'response_results_sha256':core.filehash(out/'response_results.jsonl'),'response_manifest_sha256':core.filehash(out/'response_manifest.jsonl'),'source_run_manifest_sha256':core.filehash(HERE/'original_run_manifest.json'),'prior_models':config['prior_models'],'controlled_rows_reused':len(controls),'files':{str(f.relative_to(out)):core.filehash(f) for f in files}}
            core.write_json(out/'run_manifest.json',man);files.append(out/'run_manifest.json');arc=archive_path(out,model);tmp=arc.with_suffix('.tmp')
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
                for f in files:z.write(f,str(f.relative_to(out)))
            tmp.replace(arc);verified_completed(project,model,core,tasks);print('COMPLETE:',arc,flush=True);return results
        finally:ledger.db.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path.cwd());p.add_argument('--model',choices=QUEUE);p.add_argument('--rates',type=Path);p.add_argument('--status',action='store_true');a=p.parse_args();project=a.project.resolve();rates=sw.load_rates(a.rates)
    core,exp,ana,tasks,originals,manifest=r.verify(project);gpt=r.previous_gpt(project,core,tasks)
    root=project/'results_api_full_queue_v1';root.mkdir(exist_ok=True)
    with (root/'.queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done={m:x for m in QUEUE if (x:=verified_completed(project,m,core,tasks)) is not None}
        def checkpoint():
            summary=[];archive=root/'DSG_API_FULL_QUEUE_RESULTS.zip';tmp=archive.with_suffix('.tmp')
            for m in QUEUE:
                out=sw.path_for(project,m);n=len(done[m]) if m in done else None
                summary.append({'model':m,'status':'COMPLETE' if m in done else 'PENDING_OR_PAUSED','planned':630,'completed_responses':sum(x['status']=='COMPLETE' for x in done[m]) if n is not None else None})
            core.write_json(root/'queue_status.json',summary)
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
                z.write(root/'queue_status.json','queue_status.json')
                z.write(HERE/'reviewed_pilot_ranking.csv','reviewed_pilot_ranking.csv')
                for m in QUEUE:
                    if m in done:
                        arc=archive_path(sw.path_for(project,m),m);z.write(arc,arc.name)
            tmp.replace(archive);print('QUEUE CHECKPOINT:',archive,flush=True)
        checkpoint()
        if a.status:return
        chosen=[m for m in ([a.model] if a.model else QUEUE) if m not in done]
        if not chosen:print('Selected full runs already complete.');return
        # Preflight every selected model before any paid request.
        pilot=r.pilot_selection(tasks,core.digest)
        remaining=0
        for m in chosen:
            out=sw.path_for(project,m);db=out/'experiment.sqlite3'
            if not db.is_file():raise ValueError('Missing pilot ledger: '+m)
            import contextlib, sqlite3
            with contextlib.closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
                records=[(k,s,json.loads(d)) for k,s,d in conn.execute("SELECT key,status,data FROM records WHERE stage='paid' ORDER BY key")]
            validate_pilot(out,m,pilot,core,exp,records);validate_records(records,tasks,m,core,exp);remaining+=630-len(records)
        print('Selected models:',', '.join(chosen));print(f'Maximum {remaining} new reservations. Existing pilots reused, no retries, public FEVER/SciFact prompts sent to RelayRouter.')
        for m in chosen:print(m,'account-supplied rates:',rates.get(m,'UNKNOWN (check dashboard)'))
        print('No billing cap. Check account rates and balance before approving. Queue stops on any error; no failed pilot model enabled.')
        if input('Type APPROVE FULL QUEUE to authorize: ').strip()!='APPROVE FULL QUEUE':raise SystemExit('Not authorized; no paid requests.')
        key=os.environ.get('RELAYROUTER_API_KEY') or getpass.getpass('RelayRouter API key (hidden): ')
        if not key.strip():raise SystemExit('Missing key')
        for m in chosen:
            # Reuse exact prior cohort after interrupted run, even if other models completed separately later.
            cp=sw.path_for(project,m)/'full_queue_config.json'
            prior_names=jread(cp)['prior_models'] if cp.exists() else ['gpt-6.2-sol',*done]
            if set(prior_names)-({'gpt-6.2-sol'}|set(done)):raise ValueError('Prior completed cohort missing')
            prior=gpt+[x for name in QUEUE if name in prior_names and name in done for x in done[name]]
            done[m]=run_one(project,m,core,exp,ana,tasks,originals,manifest,prior,key,rates.get(m));checkpoint()
        print('SELECTED FULL RUNS COMPLETE.',flush=True)
if __name__=='__main__':main()
