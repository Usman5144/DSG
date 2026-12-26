import itertools,math,random,unittest,tempfile,zipfile,tarfile,io,json,sys
from pathlib import Path
import core,data,experiment,analysis
class Core(unittest.TestCase):
    def test_overlap(self):self.assertAlmostEqual(core.union_prob([['a','b'],['a','c']],{'a':.8,'b':.5,'c':.3}),.8*(.5+.3-.5*.3))
    def test_binary(self):
        for vals in itertools.product([0.,1.],repeat=4):
            p=dict(zip('abcd',vals));s=core.structural([['a','b'],['c','d']],p);self.assertEqual(s['dsg_soft'],s['fever_complete'])
    def test_shared_exact_exhaustive(self):
        rng=random.Random(2026)
        for i in range(300):
            n=rng.randrange(2,9);u=list(map(str,range(n)));p={x:rng.random() for x in u};rs=[rng.sample(u,rng.randrange(1,n+1)) for _ in range(rng.randrange(1,6))];expected=0.
            for b in itertools.product([0,1],repeat=n):
                on={x for x,v in zip(u,b) if v}
                if any(set(r)<=on for r in rs):expected+=math.prod(p[x] if v else 1-p[x] for x,v in zip(u,b))
            self.assertAlmostEqual(core.union_prob(rs,p),expected,places=12)
    def test_minimize(self):self.assertEqual(core.minimize([['a','b'],['a'],['a'],['c']]),[['a'],['c']])
    def test_prob_invalid(self):
        with self.assertRaises(ValueError):core.union_prob([['a']],{'a':1.2})
    def test_missing_prob(self):
        with self.assertRaises(ValueError):core.union_prob([['a']],{'b':.5})
    def test_pair(self):
        u={k:'A sentence with four words' for k in 'abcd'};r=[['a','b'],['c','d']];p=core.text_pair(r,u)
        self.assertEqual(len(p['complete']),len(p['incomplete']));self.assertTrue(any(set(x)<=set(p['complete']) for x in r));self.assertFalse(any(set(x)<=set(p['incomplete']) for x in r))
    def test_singletons_no_pair(self):self.assertIsNone(core.text_pair([['a'],['b']],{'a':'hello there','b':'hello world'}))
    def test_length(self):self.assertIsNone(core.text_pair([['a'],['b','c']],{'a':'one word','b':' '.join(['b']*100),'c':' '.join(['c']*100)}))
    def test_document_disjoint(self):
        def task(i,doc):return {'id':str(i),'claim':str(i),'label':'entailment','pair':None,'documents':[doc]}
        x,used=core.select_tasks([task(1,'a'),task(2,'a'),task(3,'b')],10,0,{'b'});self.assertEqual(len(x),1);self.assertEqual(used,{'a','b'})
    def test_task_reject_missing(self):self.assertIsNone(core.task_record('fever','dev',1,'claim','entailment',[['a','b']],{'a':'only one sentence'},['x']))
    def test_task_duplicate(self):self.assertIsNone(core.task_record('fever','dev',1,'claim','entailment',[['a','b']],{'a':'duplicate','b':'duplicate'},['x']))
    def test_task_no_leak(self):
        t=core.task_record('fever','dev',1,'claim','entailment',[['a','b'],['c','d']],{x:f'unit {x} has four words' for x in 'abcde'},['x']);p=experiment.prompt(t);self.assertNotIn('entailment',p);self.assertNotIn('routes',p);self.assertIn('unit e',p)
class Data(unittest.TestCase):
    def test_fever_real_schema_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r={'id':1,'claim':'test claim','label':'SUPPORTS','evidence':[[[1,2,'Page',0],[1,3,'Page',1]],[[2,1,'Page',2],[2,2,'Page',3]]]}
            for name in ['fever_train.jsonl','fever_dev.jsonl']:(p/name).write_text(json.dumps(r)+'\n')
            wiki={'id':'Page','lines':'0\tSentence zero is relevant.\n1\tSentence one is relevant.\n2\tSentence two is relevant.\n3\tSentence three is relevant.\n4\tSentence four is neutral.'}
            with zipfile.ZipFile(p/'wiki-pages.zip','w') as z:z.writestr('wiki-pages/wiki-001.jsonl',json.dumps(wiki)+'\n')
            rs,flow=data.fever_records(p);self.assertEqual(len(rs['dev']),1);self.assertIsNotNone(rs['eval'][0]['pair']);self.assertEqual(flow['wiki_pages_found'],1)
    def test_scifact_schema_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r={'id':1,'claim':'test claim','evidence':{'10':[{'sentences':[0,1],'label':'SUPPORT'},{'sentences':[2,3],'label':'SUPPORT'}]},'cited_doc_ids':[10]};doc={'doc_id':10,'title':'Test','abstract':[f'Sentence {i} is relevant.' for i in range(5)],'structured':False}
            with tarfile.open(p/'scifact.tar.gz','w:gz') as z:
                for name,v in [('corpus.jsonl',doc),('claims_train.jsonl',r),('claims_dev.jsonl',r)]:
                    b=(json.dumps(v)+'\n').encode();m=tarfile.TarInfo('data/'+name);m.size=len(b);z.addfile(m,io.BytesIO(b))
            rs,flow=data.sci_records(p);self.assertEqual(len(rs['eval']),1);self.assertEqual(rs['eval'][0]['label'],'entailment');self.assertEqual(len(rs['eval'][0]['routes']),2)
class Ledger(unittest.TestCase):
    def test_reserved_no_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            l=experiment.Ledger(Path(d)/'db');self.assertTrue(l.reserve('paid','key',{},1));self.assertFalse(l.reserve('paid','key',{},1));self.assertEqual(l.get('paid','key')[0],'STARTED')
            with self.assertRaises(ValueError):l.reserve('paid','another',{},1)
    def test_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            l=experiment.Ledger(Path(d)/'db');l.reserve('paid','k',{'a':1},1);l.db.close();l=experiment.Ledger(Path(d)/'db');self.assertEqual(l.get('paid','k'),('STARTED',{'a':1}));self.assertFalse(l.reserve('paid','k',{},1))
    def test_response_records_preserve_failure(self):
        with tempfile.TemporaryDirectory() as d:
            l=experiment.Ledger(Path(d)/'db');t=core.task_record('fever','dev',1,'claim','entailment',[['a','b'],['c','d']],{x:f'unit {x} has four words' for x in 'abcd'},['x']);l.put('paid',t['id']+'|'+experiment.GATEWAY[0],'COMPLETE',{'text':'answer'});l.reserve('paid',t['id']+'|'+experiment.GATEWAY[1],{},2)
            rs=experiment.response_records([t],l,'gateway');self.assertEqual(len(rs),6);self.assertEqual(sum(x['status']=='STARTED' for x in rs),1)
class Analysis(unittest.TestCase):
    def test_analysis_complete_synthetic_fixture(self):
        # Internal verification only: these are deliberately generated fake reader labels, never report as research results.
        rows=[]
        for split in ['dev','eval']:
            for i in range(16):
                task=f'{split}-{i}';dataset='fever' if i<8 else 'scifact'
                for j in range(2):
                    y=(i+j)%2;p={'a':.8 if y else .4,'b':.8 if y else .4,'c':.2,'d':.3};s=core.structural([['a','b'],['a','c']],p);s.update(unit_probabilities=p,word_count=30, sentence_nli_precision=.9)
                    r={'id':task+str(j),'task_id':task,'dataset':dataset,'split':split,'kind':'natural','generator':'gen'+str(j),'status':'COMPLETE','nli':s,'lexical':{'rougeL_recall':.7,'rougeL_f1':.7,'bertscore_recall':.8,'bertscore_f1':.8},'direct':{'direct_sufficiency':.5,'e2e_fixed_unit_coverage':.5},'summac':{'summac_zs':.5},'reader1':{'correct':y},'reader2':{'correct':y}}
                    for s in ('nli','lexical','direct','summac','reader1','reader2'):r[s+'_status']='COMPLETE'
                    rows.append(r)
                for kind,y in [('controlled_complete',1),('controlled_incomplete',0)]:
                    r={'id':task+kind,'task_id':task,'dataset':dataset,'split':split,'kind':kind,'generator':None,'status':'COMPLETE','reader1':{'correct':y},'reader2':{'correct':y}}
                    for s in ('nli','lexical','direct','summac','reader1','reader2'):r[s+'_status']='COMPLETE' if s.startswith('reader') else 'NOT_RUN'
                    rows.append(r)
        old=analysis.NBOOT;analysis.NBOOT=20
        try:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d);x=analysis.analyze(rows,p);self.assertEqual(x['H1']['scorable_pairs'],16);self.assertIsNotNone(x['H2']);self.assertEqual(x['decision'],'NO_VALIDATED_INCREMENTAL_CLAIM');self.assertTrue((p/'predictive_metrics.csv').exists());self.assertTrue((p/'RESULTS.md').exists())
        finally:analysis.NBOOT=old
    def test_degenerate_pairs(self):
        x,d=analysis.pair_summary([],'reader1');self.assertEqual(x['planned_pairs'],0)
    def test_metrics_single_class(self):self.assertIsNone(analysis.metrics([1,1],[.5,.7])['auroc'])
    def test_one_cluster(self):self.assertIsNone(analysis.cluster_delta_auc([0,1],[0,1],[0,1],['a','a']))
if __name__=='__main__':unittest.main()
