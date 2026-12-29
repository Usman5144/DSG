import hashlib,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import full_queue as q
from test_sweep import Ledger

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
core=types.SimpleNamespace(digest=digest,filehash=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest(),write_json=lambda p,x:Path(p).write_text(json.dumps(x)),write_jsonl=lambda p,x:Path(p).write_text(''.join(json.dumps(v)+'\n' for v in x)),readlines=lambda p:[json.loads(line) for line in Path(p).read_text().splitlines()])
exp=types.SimpleNamespace(Ledger=Ledger,prompt=lambda t:'public task '+t['id'])
model=q.QUEUE[0]
def task(id,split='dev'):return {'id':id,'dataset':id.split(':')[0],'split':split,'label':'entailment'}
pilot=[task(i) for i in q.DIAG[model]]
tasks=pilot+[task('fever:synthetic'+str(i),'dev' if i<200 else 'eval') for i in range(600)]
def rec(t,diag=None):
    d=diag or {'finish_reason':'stop','returned_model':model,'error':None,'visible_chars':10,'latency_s':1,'usage':{'prompt_tokens':100,'completion_tokens':20}}
    return {'task_id':t['id'],'generator':model,'split':t['split'],'dataset':t['dataset'],'request_sha256':digest({'model':model,'messages':[{'role':'user','content':exp.prompt(t)}],'max_tokens':1024}),'text':'x'*d['visible_chars'],'finish_reason':d['finish_reason'],'returned_model':d['returned_model'],'error':d['error'],'latency_s':d['latency_s'],'usage':d['usage']}
def setup(project):
    out=q.sw.path_for(project,model);out.mkdir();core.write_json(out/'sweep_config.json',{'model':model,'url':q.r.URL,'max_tokens':q.r.MAX_TOKENS,'pilot_ids':[t['id'] for t in pilot],'source_manifest_sha256':core.filehash(q.HERE/'original_run_manifest.json'),'generation_runner_sha256':core.filehash(q.HERE/'run_claude.py'),'prompt_policy':'Original prompt; no tools or sampling overrides; gateway defaults; 1024 completion cap','max_pilot_reservations':30,'planned_full_tasks':630});core.write_json(out/'pilot_report.json',{'gate_pass':True,'common_scored':{'reader1':30,'reader2':30}});core.write_json(out/'sweep_state.json',{'stop':'','scoring_seconds':1})
    l=Ledger(out/'experiment.sqlite3')
    for t in pilot:l.put('paid',t['id']+'|'+model,'COMPLETE',rec(t,q.DIAG[model][t['id']]))
    l.db.close();return out
class Tests(unittest.TestCase):
    def test_queue(self):
        self.assertEqual(len(q.QUEUE),9);self.assertNotIn('gemini-3.8-flash',q.QUEUE);self.assertNotIn('claude-sonnet-5-5',q.QUEUE)
    def test_live_match_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            out=setup(Path(d));l=Ledger(out/'experiment.sqlite3');records=l.all('paid');q.validate_pilot(out,model,pilot,core,exp,records);q.validate_records(records,tasks,model,core,exp);records[0][2]['text']='changed length'
            with self.assertRaises(ValueError):q.validate_pilot(out,model,pilot,core,exp,records)
            l.db.close()
    def test_unresolved(self):
        with tempfile.TemporaryDirectory() as d:
            out=setup(Path(d));l=Ledger(out/'experiment.sqlite3');t=tasks[30];l.put('paid',t['id']+'|'+model,'UNKNOWN',rec(t))
            with self.assertRaises(ValueError):q.validate_records(l.all('paid'),tasks,model,core,exp)
            l.db.close()
    def test_end_to_end_and_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            project=Path(d);out=setup(project);calls=[]
            def gen(l,ts,*unused):
                for t in ts:
                    k=t['id']+'|'+model
                    if l.reserve('paid',k,{},630):calls.append(k);l.put('paid',k,'COMPLETE',rec(t))
            def eval_(out,ts,rows,*unused):
                core.write_jsonl(out/'response_manifest.jsonl',rows);tmap={t['id']:t for t in ts};result=[dict(x,split=tmap[x['task_id']]['split'],dataset=tmap[x['task_id']]['dataset'],gold_label=tmap[x['task_id']]['label']) for x in rows];core.write_jsonl(out/'response_results.jsonl',result);return result
            def ana_(rows,dest):dest.mkdir();(dest/'test.csv').write_text('synthetic only\n')
            with patch.object(q.r,'pilot_selection',return_value=pilot),patch.object(q.r,'generate',side_effect=gen),patch.object(q.r,'evaluate',side_effect=eval_),patch.object(q.r,'supplementary'),patch.object(q.r,'baseline_intervals'),patch.object(q.r,'subgroup_auc'):
                args=(project,model,core,exp,types.SimpleNamespace(analyze=ana_),tasks,[],{},[],'never-a-real-key',None)
                rows=q.run_one(*args);self.assertEqual(len(rows),630);self.assertEqual(len(calls),600);self.assertTrue(q.archive_path(out,model).exists());self.assertIsNone(json.loads((out/'generation_summary.json').read_text())['estimated_cost_usd_reported_tokens']);q.run_one(*args);self.assertEqual(len(calls),600)
                (out/'response_results.jsonl').write_text('tampered')
                with self.assertRaises(ValueError):q.verified_completed(project,model,core,tasks)
if __name__=='__main__':unittest.main(verbosity=2)
