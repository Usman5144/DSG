import argparse,zipfile,hashlib,json,sqlite3
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=a.out
assert json.loads((d/'analysis.json').read_text())['status']=='COMPLETE'
# Portable SQLite backup (safe even if the journal exists).
target=d/'scores_export.sqlite3'
with sqlite3.connect(f'file:{d/"scores.sqlite3"}?mode=ro',uri=True) as src,sqlite3.connect(target) as dst:src.backup(dst)
files=['receipt.json','MODEL_CARD.md','analysis.json','scores_export.sqlite3']
z=d.parent/'DSG_P1_RESULTS.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
 for n in files:f.write(d/n,n)
 f.writestr('SHA256.json',json.dumps({n:hashlib.sha256((d/n).read_bytes()).hexdigest() for n in files},indent=2))
print(z,hashlib.sha256(z.read_bytes()).hexdigest())
