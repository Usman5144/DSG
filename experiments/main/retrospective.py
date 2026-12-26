"""Recompute archived results; this is not a held-out decision-utility evaluation."""
import zipfile,json,collections,sys,csv
from pathlib import Path
from core import filehash,write_json

def score(rows):
    n=len(rows); pos=sum(r['J']==1 for r in rows); neg=n-pos
    return n,pos,neg

def ba(y,p):
    t=sum(a==1 for a in y);f=len(y)-t
    return .5*(sum(a==b==1 for a,b in zip(y,p))/t+sum(a==b==0 for a,b in zip(y,p))/f) if t and f else None

def run(inp,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(inp) as z:
        rows=[json.loads(l) for l in z.read('combined_scores.jsonl').splitlines()]
        manifest=json.loads(z.read('analysis_manifest.json'))
    valid=[r for r in rows if r.get('J') in (0,1) and r.get('unit_recall') is not None and r.get('status')=='COMPLETE']
    by_task=collections.defaultdict(list)
    for r in valid:by_task[r['task_id']].append(r)
    predictions=[];folds=[]
    for task,test in sorted(by_task.items()):
        train=[r for t,rr in by_task.items() if t!=task for r in rr];y=[r['J'] for r in train]
        if len(set(y))<2:threshold=None;constant=y[0];mode='single-class train fold; constant'
        else:
            options=sorted({0,1+1e-9,*[r['unit_recall'] for r in train]})
            threshold=max(options,key=lambda v:(ba(y,[int(r['unit_recall']>=v) for r in train]),v));constant=None;mode='dev-threshold balanced accuracy'
        folds.append({'heldout_task':task,'training_size':len(train),'train_positive':sum(y),'train_negative':len(y)-sum(y),'test_size':len(test),'threshold':threshold,'constant':constant,'mode':mode})
        for r in test:predictions.append({'task':task,'J':r['J'],'recall':r['unit_recall'],'full_recall':int(r['unit_recall']==1.),'posthoc_two_thirds':int(r['unit_recall']>=2/3-1e-12),'leave_task_out':constant if threshold is None else int(r['unit_recall']>=threshold)})
    results={}
    for method in ('full_recall','posthoc_two_thirds','leave_task_out'):
        y=[x['J'] for x in predictions];p=[x[method] for x in predictions]
        results[method]={'n':len(y),'tp':sum(a==b==1 for a,b in zip(y,p)),'tn':sum(a==b==0 for a,b in zip(y,p)),'fp':sum(a==0 and b==1 for a,b in zip(y,p)),'fn':sum(a==1 and b==0 for a,b in zip(y,p)),'balanced_accuracy':ba(y,p),'accuracy':sum(a==b for a,b in zip(y,p))/len(y)}
    report={'source_archive_sha256':filehash(inp),'scope':'Existing AI-assisted justification labels; shared evidence annotations and post-hoc analysis; not external utility or true held-out model evaluation.','planned':len(rows),'completed':sum(r['status']=='COMPLETE' for r in rows),'determinate_J':len(valid),'negative_tasks':sorted({r['task_id'] for r in valid if r['J']==0}),'negative_answers':sum(r['J']==0 for r in valid),'baseline_results':results,'folds':folds}
    write_json(out/'historical_baselines.json',report)
    with (out/'historical_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
    print(json.dumps({k:v for k,v in report.items() if k!='folds'},indent=2))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
