#!/usr/bin/env python3
"""Pilot-only sweep. Never runs held-out generation or full analysis."""
import argparse, collections, contextlib, csv, fcntl, getpass, json, math, os, sqlite3, statistics, sys, time, urllib.request, zipfile
from pathlib import Path
import run_claude as runner
HERE=Path(__file__).resolve().parent
QUEUE=[x['model_id'] for x in json.loads((HERE/'approved_panel.json').read_text())['queue']]
STAGES=runner.STAGES

def path_for(project,model):
    return project/f'results_api_{QUEUE.index(model)+1:02d}_{model}'

def read_paid(path, ids, model):
    if not path.exists(): return []
    with contextlib.closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        records=[(k,s,json.loads(d)) for k,s,d in db.execute("SELECT key,status,data FROM records WHERE stage='paid' ORDER BY key")]
    return [r for r in records if r[0] in {i+'|'+model for i in ids}]

def load_rates(path):
    if not path:return {}
    with path.open(newline='') as f:
        rates={}
        for r in csv.DictReader(f):
            model=r['model_id'];a=r['input_usd_per_million'].strip();b=r['output_usd_per_million'].strip()
            if not a and not b:continue
            if model not in QUEUE or not a or not b or model in rates:raise ValueError('Invalid rate row: '+model)
            vals=(float(a),float(b))
            if not all(math.isfinite(v) and v>=0 for v in vals):raise ValueError('Invalid prices: '+model)
            rates[model]=vals
    return rates

def summarize(model, records, report, elapsed, rate=None, stop=''):
    statuses=collections.Counter(s for _,s,_ in records);n=len(records);ok=statuses['COMPLETE']
    valid=[r['usage'] for _,_,r in records if isinstance(r.get('usage'),dict) and all(type(r['usage'].get(k)) is int and r['usage'][k]>=0 for k in ('prompt_tokens','completion_tokens'))]
    a=sum(u['prompt_tokens'] for u in valid);b=sum(u['completion_tokens'] for u in valid)
    lat=[r['latency_s'] for _,_,r in records if isinstance(r.get('latency_s'),(int,float)) and math.isfinite(r['latency_s']) and r['latency_s']>=0]
    report=report or {};counts=report.get('common_scored',{});passed=bool(report.get('gate_pass')) and n==30 and ok>=27 and len(valid)==30 and all(r.get('returned_model')==model for _,_,r in records) and min(counts.get('reader1',0),counts.get('reader2',0))>=24
    cost=(a*rate[0]+b*rate[1])/1e6 if rate is not None and valid else None
    # Only extrapolate a fully completed, gate-passing pilot; model loading is not linear.
    mean=statistics.mean(lat) if lat else None
    return dict(model_id=model,status='PASS' if passed else ('NEEDS_DIAGNOSIS' if stop or n==30 else ('PARTIAL' if n else 'NOT_RUN')),attempted=n,complete=ok,success_rate=ok/n if n else None,failed=statuses['FAILED'],ambiguous=statuses['UNKNOWN']+statuses['STARTED'],reader1_common=counts.get('reader1'),reader2_common=counts.get('reader2'),usage_valid=len(valid),input_tokens=a,output_tokens=b,mean_latency_s=mean,median_latency_s=statistics.median(lat) if lat else None,measured_scoring_s=elapsed,projected_630_api_minutes=mean*630/60 if passed and len(lat)==30 else None,estimated_pilot_usd=cost,projected_630_usd=cost*21 if passed and cost is not None else None,stop_reason=stop,finish_reasons=json.dumps(dict(collections.Counter(str(r.get('finish_reason')) for _,_,r in records))),rate_input=rate[0] if rate else None,rate_output=rate[1] if rate else None)

def ranking(rows):
    # Predeclared ranking: pass, completion count, common scoring, then latency; no DSG scores.
    passing=sorted((r for r in rows if r['status']=='PASS' and r['model_id']!=QUEUE[0]),key=lambda r:(-r['complete'],-min(r['reader1_common'],r['reader2_common']),r['mean_latency_s'] if r['mean_latency_s'] is not None else math.inf,r['model_id']))
    ranks={r['model_id']:i+1 for i,r in enumerate(passing)}
    for r in rows:r['full_run_priority']=ranks.get(r['model_id']);r['already_full']=r['model_id']==QUEUE[0]
    return sorted(rows,key=lambda r:(0 if r['already_full'] else 1 if r['full_run_priority'] else 2,r['full_run_priority'] or QUEUE.index(r['model_id'])))

def checkpoint(project,summary,ids,rates):
    rows=[];diagnostics=[]
    for model in QUEUE:
        out=path_for(project,model);records=read_paid(out/'experiment.sqlite3',ids,model)
        def get(name):
            p=out/name
            return json.loads(p.read_text()) if p.exists() else {}
        report=get('pilot_report.json');state=get('sweep_state.json');stop=state.get('stop','')
        if model==QUEUE[1] and records and len(records)<30:stop='Existing Claude pilot stopped; preserve for diagnosis.'
        r=summarize(model,records,report,state.get('scoring_seconds'),rates.get(model),stop);rows.append(r)
        for k,s,d in records:
            diagnostics.append({'model_id':model,'task_id':d.get('task_id'),'status':s,'finish_reason':d.get('finish_reason'),'returned_model':d.get('returned_model'),'error':d.get('error'),'visible_chars':len(d.get('text') or ''),'latency_s':d.get('latency_s'),'usage':d.get('usage')})
    rows=ranking(rows);summary.mkdir(exist_ok=True)
    tmp=summary/'pilot_ranking.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(summary/'pilot_ranking.csv')
    (summary/'pilot_diagnostics.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in diagnostics))
    (summary/'pilot_summary.json').write_text(json.dumps(rows,indent=2))
    archive=summary/'DSG_API_PILOT_SWEEP_RESULTS.zip';temp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('pilot_ranking.csv','pilot_diagnostics.jsonl','pilot_summary.json'):z.write(summary/name,name)
    temp.replace(archive)
    return rows

def one(project,model,pilot,core,exp,m,key):
    out=path_for(project,model);out.mkdir(exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        statepath=out/'sweep_state.json';cp=out/'sweep_config.json'
        config={'model':model,'url':runner.URL,'max_tokens':runner.MAX_TOKENS,'pilot_ids':[t['id'] for t in pilot],'source_manifest_sha256':core.filehash(HERE/'original_run_manifest.json'),'generation_runner_sha256':core.filehash(HERE/'run_claude.py'),'prompt_policy':'Original prompt; no tools or sampling overrides; gateway defaults; 1024 completion cap','max_pilot_reservations':30,'planned_full_tasks':630}
        if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('Frozen pilot config mismatch: '+model)
        if not cp.exists():
            if (out/'experiment.sqlite3').exists():raise ValueError('Existing unrecognized ledger: '+model)
            core.write_json(cp,config)
        if statepath.exists():
            state=json.loads(statepath.read_text())
            if state.get('stop'):return state['stop']
        if (out/'pilot_report.json').exists():return ''
        runner.MODEL=model
        # The original helper's 630 cap is additionally constrained by this ledger to 30.
        class PilotLedger(exp.Ledger):
            def reserve(self,stage,k,meta,cap):return super().reserve(stage,k,meta,min(cap,30))
        ledger=PilotLedger(out/'experiment.sqlite3')
        try:
            existing=ledger.all('paid');allowed={runner.reqkey(t) for t in pilot}
            if any(k not in allowed for k,_,_ in existing) or len(existing)>30:raise ValueError('Nonpilot records found')
            if any(s in ('UNKNOWN','STARTED') or (r.get('returned_model') is not None and r['returned_model']!=model) for _,s,r in existing):
                reason='Unresolved request or model mismatch; no retry.';core.write_json(statepath,{'stop':reason});return reason
            if len(existing)>=10 and sum(s=='COMPLETE' for _,s,_ in existing)/len(existing)<.8:
                reason='Prior completion fraction below 80%; no retry.';core.write_json(statepath,{'stop':reason});return reason
            try:runner.generate(ledger,pilot,exp,core,urllib.request.build_opener(runner.NoRedirect()),key)
            except SystemExit as exc:
                reason=str(exc);core.write_json(statepath,{'stop':reason});return reason
            rows=runner.rows_for(pilot,ledger,core)
            start=time.monotonic();results=runner.evaluate(out,pilot,rows,ledger,m,exp,core)
            # Rate estimates are separately applied in summary. Do not label unknown rates as actual.
            report=runner.report_pilot(results,ledger);report['usage'].pop('estimated_cost_usd_reported_tokens',None)
            core.write_json(out/'pilot_report.json',report)
            core.write_json(statepath,{'scoring_seconds':time.monotonic()-start,'stop':'' if report['gate_pass'] else 'Pilot operational gate failed.'})
            print(json.dumps(report,indent=2),flush=True);return ''
        finally:ledger.db.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path.cwd());p.add_argument('--rates',type=Path);p.add_argument('--status',action='store_true');args=p.parse_args();project=args.project.resolve();rates=load_rates(args.rates)
    core,exp,ana,tasks,originals,m=runner.verify(project);runner.previous_gpt(project,core,tasks)
    pilot=runner.pilot_selection(tasks,core.digest);ids=[t['id'] for t in pilot];summary=project/'results_api_pilot_sweep_v1';summary.mkdir(exist_ok=True)
    with (summary/'.sweep.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checkpoint(project,summary,ids,rates)
        if args.status:print('STATUS:',summary/'DSG_API_PILOT_SWEEP_RESULTS.zip');return
        print('15 additional model pilots; at most 450 total client reservations; no full runs, no retry. Public FEVER/SciFact prompts sent to RelayRouter. Account rates and balance must be checked by you. Missing rates remain blank. No billing cap. On resume, previously stopped models are skipped; inspect earlier gateway failures before authorizing again.',flush=True)
        if input('Type APPROVE PILOT SWEEP to authorize: ').strip()!='APPROVE PILOT SWEEP':raise SystemExit('Not authorized; no paid requests.')
        key=os.environ.get('RELAYROUTER_API_KEY') or getpass.getpass('RelayRouter API key (hidden): ')
        if not key.strip():raise SystemExit('Missing key')
        for model in QUEUE[2:]:
            print('\n=== PILOT',model,'===',flush=True)
            previous_state=path_for(project,model)/'sweep_state.json'
            previously_stopped=previous_state.exists() and bool(json.loads(previous_state.read_text()).get('stop'))
            try:reason=one(project,model,pilot,core,exp,m,key)
            finally:checkpoint(project,summary,ids,rates)
            if reason:
                print('STOPPED MODEL:',reason,flush=True)
                # Stop sweep for account-level failures or ambiguous provider state; do not charge more blindly.
                if not previously_stopped and any(x in reason for x in ('HTTP 401','HTTP 402','HTTP 403','HTTP 429','Ambiguous paid call','Unresolved request')):
                    print('SWEEP PAUSED: inspect gateway before resuming other models.',flush=True);break
        print('PILOT SWEEP CHECKPOINT:',summary/'DSG_API_PILOT_SWEEP_RESULTS.zip',flush=True)
        print('No full phase started. Review ranking and diagnostics.',flush=True)
if __name__=='__main__':main()
