#!/usr/bin/env python3
"""Export derived scores, calibration, diagnostics, and provenance; no text, credentials, or weights."""
import argparse,json,sqlite3,zipfile
from pathlib import Path
from prepare import fsha,jdump,require
def main():
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    w=a.work;analysis=w/'analysis'
    summary=json.loads((analysis/'summary.json').read_text());require(not summary['synthetic_test_only'],'cannot export synthetic test')
    tmp=a.out.with_suffix('.tmp.zip')
    files={p:'analysis/'+p.name for p in analysis.iterdir() if p.is_file()}
    for n in ['input_manifest.json']:
        files[w/'inputs'/n]='provenance/'+n
    for pat in ['*_assets.json','*_pip_freeze.txt','pin_*.json']:
        for p in w.glob(pat):files[p]='provenance/'+p.name
    # Export only new numeric scores and hashed IDs, not the full work directory.
    for method in ('align','mini','bart'):
        db=w/(method+'.sqlite3')
        if db.exists():
            with sqlite3.connect('file:'+str(db.resolve())+'?mode=ro',uri=True) as conn:
                rows=conn.execute('SELECT response_id,result FROM scores ORDER BY response_id').fetchall()
                meta=dict(conn.execute('SELECT key,value FROM metadata'))
            dest=w/(method+'_numeric_scores.json');jdump(dest,{'metadata':meta,'scores':[{'response_id':k,**json.loads(v)} for k,v in rows]});files[dest]='scores/'+dest.name
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p,n in files.items():z.write(p,n)
        z.writestr('SHA256_MANIFEST.json',json.dumps({n:fsha(p) for p,n in files.items()},indent=2,sort_keys=True))
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'export CRC failed')
    tmp.replace(a.out);print(('PASS' if summary['complete'] else 'PARTIAL')+': '+str(a.out));print('SHA256:',fsha(a.out))
if __name__=='__main__':main()
