import unittest,tempfile,sqlite3,json,types,hashlib
from pathlib import Path
from unittest.mock import patch
import sweep as s
class Ledger:
    def __init__(self,p):
        self.db=sqlite3.connect(p);self.db.execute('create table if not exists records(stage,key,status,data, primary key(stage,key))');self.db.commit()
    def all(self,stage):return [(k,v,json.loads(d)) for k,v,d in self.db.execute('select key,status,data from records where stage=?',(stage,))]
    def get(self,stage,k):return next(((v,d) for x,v,d in self.all(stage) if x==k),None)
    def reserve(self,stage,k,meta,cap):
        if self.get(stage,k):return False
        if len(self.all(stage))>=cap:raise ValueError('cap')
        self.put(stage,k,'STARTED',meta);return True
    def put(self,stage,k,v,d):self.db.execute('insert or replace into records values(?,?,?,?)',(stage,k,v,json.dumps(d)));self.db.commit()
core=types.SimpleNamespace(filehash=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest(),write_json=lambda p,v:Path(p).write_text(json.dumps(v)))
model=s.QUEUE[2];pilot=[{'id':str(i)} for i in range(30)]
def record(model,i):return {'task_id':str(i),'returned_model':model,'text':'ok','finish_reason':'stop','usage':{'prompt_tokens':100,'completion_tokens':20},'latency_s':2.0}
def fake_generate(l,t,e,c,o,k):
    for i,x in enumerate(t):
        key=s.runner.reqkey(x)
        if l.reserve('paid',key,{},630):l.put('paid',key,'COMPLETE',record(s.runner.MODEL,i))
    with unittest.TestCase().assertRaises(ValueError):l.reserve('paid','extra',{},630)
class Tests(unittest.TestCase):
    def test_pass_and_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);exp=types.SimpleNamespace(Ledger=Ledger)
            result=[{'status':'COMPLETE','text':'ok',**{x+'_status':'COMPLETE' for x in s.STAGES}} for _ in pilot]
            with patch.object(s.runner,'generate',side_effect=fake_generate) as g,patch.object(s.runner,'rows_for',return_value=result),patch.object(s.runner,'evaluate',return_value=result):
                self.assertEqual(s.one(p,model,pilot,core,exp,{},'dummy'),'');self.assertEqual(s.one(p,model,pilot,core,exp,{},'dummy'),'');self.assertEqual(g.call_count,1)
            rows=s.checkpoint(p,p/'summary',[x['id'] for x in pilot],{model:(1,2)});r=next(r for r in rows if r['model_id']==model);self.assertEqual(r['status'],'PASS');self.assertEqual(r['full_run_priority'],1);self.assertEqual(r['attempted'],30);self.assertAlmostEqual(r['projected_630_api_minutes'],21);self.assertTrue((p/'summary'/'DSG_API_PILOT_SWEEP_RESULTS.zip').exists())
    def test_stopped_and_no_retry(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);exp=types.SimpleNamespace(Ledger=Ledger)
            def failure(l,t,e,c,o,k):
                for i in range(10):l.put('paid',s.runner.reqkey(t[i]),'COMPLETE' if i<6 else 'FAILED',record(model,i))
                raise SystemExit('Completion fraction below 80%')
            with patch.object(s.runner,'generate',side_effect=failure) as g:
                self.assertIn('80%',s.one(p,model,pilot,core,exp,{},'dummy'));self.assertIn('80%',s.one(p,model,pilot,core,exp,{},'dummy'));self.assertEqual(g.call_count,1)
            rows=s.checkpoint(p,p/'summary',[x['id'] for x in pilot],{});r=next(r for r in rows if r['model_id']==model);self.assertEqual(r['complete'],6);self.assertEqual(r['status'],'NEEDS_DIAGNOSIS');self.assertIsNone(r['full_run_priority']);self.assertIsNone(r['estimated_pilot_usd'])
    def test_existing_claude_readonly(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);out=s.path_for(p,s.QUEUE[1]);out.mkdir();l=Ledger(out/'experiment.sqlite3');l.put('paid','0|'+s.QUEUE[1],'FAILED',record(s.QUEUE[1],0));l.db.close();before=(out/'experiment.sqlite3').read_bytes();rows=s.checkpoint(p,p/'summary',['0'],{});self.assertEqual(before,(out/'experiment.sqlite3').read_bytes());self.assertEqual(next(x for x in rows if x['model_id']==s.QUEUE[1])['status'],'NEEDS_DIAGNOSIS')
    def test_rank_excludes_gpt(self):
        report={'gate_pass':True,'common_scored':{'reader1':30,'reader2':30}}
        rows=[s.summarize(m,[(str(i),'COMPLETE',record(m,i)) for i in range(30)],report,5) for m in s.QUEUE[:3]]
        ranked=s.ranking(rows);self.assertIsNone(ranked[0]['full_run_priority']);self.assertEqual(ranked[1]['full_run_priority'],1)
    def test_rates(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rates.csv';p.write_text('model_id,input_usd_per_million,output_usd_per_million\n'+model+',,\n');self.assertEqual(s.load_rates(p),{});p.write_text('model_id,input_usd_per_million,output_usd_per_million\n'+model+',1,2\n');self.assertEqual(s.load_rates(p)[model],(1,2))
if __name__=='__main__':unittest.main(verbosity=2)
