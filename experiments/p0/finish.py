"""Resumable coordinator for the frozen P0 audit; local user executes network calls."""
import argparse, getpass, hashlib, json, math, os, subprocess, sys, zipfile
from pathlib import Path
from audit import frozen, jobs, load_complete, read, write

D = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=Path.home()/'Downloads'/'DSG_P0_AUDIT_RESULTS')
parser.add_argument('--check',action='store_true')
a = parser.parse_args()
out = a.out.expanduser().resolve()
flows = [('A','assessor1'),('A','assessor2'),('B','decomposer'),('C','assessor1'),('C','assessor2')]
aa,_,bb = frozen()
assert len(aa)==200 and len(bb)==157
print(f'PASS frozen audit: {len(aa)} briefs; {len(bb)} reference tasks; 240 planned requests (batch 4).',flush=True)
import numpy, sklearn
if a.check:
    print('PASS dependencies. No external calls made.')
    sys.exit(0)
out.mkdir(parents=True,exist_ok=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def current_manifest(flows):
    result={}
    for phase,role in flows:
        folder=out/(phase+'_'+role)
        load_complete(folder,jobs(phase,out),phase)
        for p in sorted(folder.glob('*.json')):
            result[str(p.relative_to(out))]=digest(p)
    return result
def freeze(name,fs):
    p=out/name; m=current_manifest(fs)
    if p.exists():assert read(p)==m,'STOP: previously frozen annotations changed'
    else:write(p,m)
def check_frozen(name,fs):
    p=out/name
    assert p.exists() and read(p)==current_manifest(fs),'STOP: frozen manifest missing or changed'
def archive():
    p=out.parent/'DSG_P0_AUDIT_RESULTS.zip'
    tmp=p.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():z.write(f,arcname=str(Path(out.name)/f.relative_to(out)))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(p)
    print('PASS completed and exported',p,'SHA256:',digest(p),flush=True)
if (out/'semantic_analysis.json').exists() and (out/'ALL_FROZEN.json').exists():
    check_frozen('ALL_FROZEN.json',flows)
    subprocess.run([sys.executable,str(D/'analyze.py'),'--out',str(out)],check=True)
    archive();sys.exit(0)
def require(word, message):
    if input(message+'\nType '+word+' to continue: ').strip()!=word:
        print('Paused safely. Run the same command to resume.');sys.exit(0)
config=out/'coordinator.json'
if config.exists():
    conf=read(config);print('Resuming locked model choices:',conf['models'],flush=True)
else:
    endpoint=os.environ.get('DSG_AUDIT_BASE_URL','').strip() or input('Approved OpenAI-compatible HTTPS base URL (including /v1 if required): ').strip()
    endpoint=endpoint.rstrip('/')
    assert endpoint.startswith('https://'),'Use a trusted HTTPS gateway'
    models={role:input('Exact approved gateway model ID for '+role+': ').strip() for role in ('assessor1','assessor2','decomposer')}
    assert all(models.values()) and len(set(models.values()))==3,'Choose three distinct model IDs from independent families'
    print('Use independent model families; do not select based on audit outcomes. Model aliases alone do not establish independence.')
    require('CONFIRM','Confirm the chosen model families are distinct and the gateway is authorized to receive the blinded research inputs. This is an LLM-assisted audit, not human annotation.')
    conf={'base_url':endpoint,'models':models,'audit_type':'LLM-assisted','batch':4,'max_tokens':4096}
    write(config,conf)
env=os.environ.copy()
env['DSG_AUDIT_BASE_URL']=conf['base_url']
env['DSG_AUDIT_API_KEY']=env.get('DSG_AUDIT_API_KEY') or getpass.getpass('Gateway API key (hidden; not stored): ')
assert env['DSG_AUDIT_API_KEY']
def score(phase,role,pilot=False):
    cmd=[sys.executable,'-u',str(D/'audit.py'),'score','--phase',phase,'--role',role,'--model',conf['models'][role],'--out',str(out),'--batch',str(conf['batch']),'--max-tokens',str(conf['max_tokens'])]
    if pilot:cmd+=['--limit','1']
    subprocess.run(cmd,env=env,check=True)
def pilot(phase,role):
    folder=out/(phase+'_'+role)
    if not list(folder.glob('batch_*.json')):score(phase,role,True)
def progress():
    for ph,role in flows:
        folder=out/(ph+'_'+role)
        print(ph,role,len(list(folder.glob('batch_*.json'))),'validated batches of',40 if ph=='B' else 50)
if not (out/'AB_FROZEN.json').exists():
    if not (out/'AB_PILOT_APPROVAL.json').exists():
        require('PILOT','Authorize up to three pilot requests (one per A/B role; no retries).')
        for ph,role in flows[:3]:pilot(ph,role)
        progress()
        require('RUN','Pilots passed structural validation. Inspect batch_0000.json files in A_assessor1, A_assessor2 and B_decomposer without unblinding if desired. Authorize remaining A/B batches (up to 137 requests after the three pilot requests).')
        write(out/'AB_PILOT_APPROVAL.json',{'approved':True})
    else:
        require('RUN','Authorize resuming remaining A/B requests with the same locked settings.')
    for ph,role in flows[:3]:score(ph,role)
    freeze('AB_FROZEN.json',flows[:3])
check_frozen('AB_FROZEN.json',flows[:3])
if not (out/'B_REVIEW.json').exists():
    b=load_complete(out/'B_decomposer',jobs('B',out),'B')
    # This review export contains ONLY blinded references and decomposition; no verdict labels or private mapping.
    review=out/'BLIND_B_REVIEW.json'
    write(review,[{'input':j,'decomposition':b[j['id']]} for j in jobs('B',out)])
    print('Reference-only review file:',review)
    print('A/B annotation hashes locked. No benchmark labels revealed.')
    require('REVIEWED','Inspect the reference-only decomposition for adequacy and consistency, ideally with a separate reviewer. Keep audit verdicts and key hidden. Do not change frozen batches. If corrections are required, stop and record them before C.')
    note=input('Record who reviewed it and how (or explicitly state single-model decomposition, not independently adjudicated): ').strip()
    assert note,'Review provenance is required'
    write(out/'B_REVIEW.json',{'note':note,'review_file_sha256':digest(review)})
if not (out/'C_PILOT_APPROVAL.json').exists():
    require('PILOT','Authorize up to two Phase C pilot requests.')
    for ph,role in flows[3:]:pilot(ph,role)
    progress()
    require('RUN','Phase C pilots passed structural validation. Authorize the remaining coverage batches (up to 98 requests).')
    write(out/'C_PILOT_APPROVAL.json',{'approved':True})
else:
    require('RUN','Authorize resuming remaining Phase C batches.')
for ph,role in flows[3:]:score(ph,role)
check_frozen('AB_FROZEN.json',flows[:3])
freeze('ALL_FROZEN.json',flows)
subprocess.run([sys.executable,str(D/'analyze.py'),'--out',str(out)],check=True)
archive()
