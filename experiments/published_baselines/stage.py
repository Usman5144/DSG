#!/usr/bin/env python3
"""Stage official public checkpoints only. No remote inference."""
import argparse,json,os,subprocess
from pathlib import Path
from prepare import fsha,jdump,require
REPOS={
 'align': [('yzha/AlignScore',['AlignScore-large.ckpt']),('roberta-large',['config.json','pytorch_model.bin','vocab.json','merges.txt','tokenizer.json','tokenizer_config.json'])],
 'mini': [('lytang/MiniCheck-Flan-T5-Large',['config.json','pytorch_model.bin','model.safetensors','generation_config.json','spiece.model','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json'])],
 'bart': [('facebook/bart-large-cnn',['config.json','model.safetensors','pytorch_model.bin','generation_config.json','vocab.json','merges.txt','tokenizer.json','tokenizer_config.json','special_tokens_map.json'])]
}
URLS={'align':'https://github.com/yuh-zha/AlignScore.git','mini':'https://github.com/Liyan06/MiniCheck.git','bart':'https://github.com/neulab/BARTScore.git'}
def git(repo,*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
def verify(p,work):
    v=json.loads(p.read_text());require(git(work/'code'/v['method'],'rev-parse','HEAD')==v['code_commit'],'code changed')
    require(not git(work/'code'/v['method'],'status','--porcelain','--untracked-files=no'),'tracked source modified')
    for x in v['models']:
        for f,h in x['files'].items():require(fsha(Path(x['snapshot'])/f)==h,'checkpoint changed: '+f)
    return v
def main():
    from huggingface_hub import HfApi,snapshot_download
    p=argparse.ArgumentParser();p.add_argument('method',choices=REPOS);p.add_argument('work',type=Path);a=p.parse_args()
    work=a.work.resolve();work.mkdir(parents=True,exist_ok=True)
    meta=work/(a.method+'_assets.json')
    if meta.exists():verify(meta,work);print('PASS: verified existing assets',a.method);return
    repo=work/'code'/a.method
    repo.parent.mkdir(exist_ok=True)
    if not repo.exists():subprocess.run(['git','clone','--depth','1',URLS[a.method],str(repo)],check=True)
    require(git(repo,'remote','get-url','origin')==URLS[a.method],'unexpected code origin')
    require(not git(repo,'status','--porcelain','--untracked-files=no'),'dirty code checkout')
    rev=git(repo,'rev-parse','HEAD');print('Official source:',a.method,rev,flush=True)
    cache=work/'hf'; cache.mkdir(exist_ok=True)
    models=[]
    api=HfApi()
    for name,patterns in REPOS[a.method]:
        # Pin the revision BEFORE downloading. A small lock preserves it after interruption.
        pin=work/('pin_'+name.replace('/','__')+'.json')
        if pin.exists():item=json.loads(pin.read_text())
        else:
            info=api.model_info(name,revision='main',token=False)
            files=[s.rfilename for s in info.siblings]
            selected=[f for f in patterns if f in files]
            if a.method!='align' and 'model.safetensors' in selected and 'pytorch_model.bin' in selected:selected.remove('pytorch_model.bin')
            # The old AlignScore environment needs the original PyTorch state dict.
            require('AlignScore-large.ckpt' in selected or 'config.json' in selected and any(f in selected for f in ('pytorch_model.bin','model.safetensors')),'expected weight file absent: '+name)
            license_=getattr(info.card_data,'license',None) if info.card_data else None
            item={'repo':name,'revision':info.sha,'selected':selected,'license':license_}
            jdump(pin,item)
        require(item['repo']==name,'pin repo mismatch')
        path=Path(snapshot_download(repo_id=name,revision=item['revision'],cache_dir=str(cache),allow_patterns=item['selected'],token=False,max_workers=2))
        # Official MiniCheck and AlignScore APIs reference repository names. On this dedicated
        # cache alone, bind the default ref to the recorded immutable revision.
        refs=path.parent.parent/'refs';refs.mkdir(exist_ok=True);(refs/'main').write_text(item['revision'])
        for f in item['selected']: require((path/f).is_file(),'missing asset '+f)
        models.append({**item,'snapshot':str(path),'files':{f:fsha(path/f) for f in item['selected']}})
    jdump(meta,{'method':a.method,'code_url':URLS[a.method],'code_commit':rev,'models':models})
    print('PASS: staged and hashed',a.method,flush=True)
if __name__=='__main__':main()
