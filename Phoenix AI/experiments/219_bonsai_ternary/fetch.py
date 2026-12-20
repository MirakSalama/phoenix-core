"""Download one copy of each requested PTQ1_0 text GGUF. Validate before exposing it to Bionic."""
import hashlib, json, os, shutil, sys, time
from pathlib import Path
root=Path(__file__).resolve().parent
models=Path(__file__).resolve().parents[4]/Path('BionicData/models/prism-ml')
sizes={'2':429183456,'4':949549920,'9':1997486976,'27':5993834848}
def names(n):
    base=f"Ternary-Bonsai-{'2.5' if n=='27' else '2'}-{n}B"
    return base+('-GGUF' if n=='27' else '-gguf'),base+'-PTQ1_0.gguf'
def get(n):
    import requests
    repo,name=names(n)
    folder=models/repo
    url='https://huggingface.co/prism-ml/'+repo
    meta=requests.get('https://huggingface.co/api/models/prism-ml/'+repo+'?blobs=true',timeout=30)
    meta.raise_for_status()
    data=meta.json()
    f,=[f for f in data['siblings'] if f['rfilename']==name]
    digest=f['lfs']['sha256']
    if f['size']!=sizes[n] or len(digest)!=64:raise ValueError('Check size before downloading')
    record=dict(repo=repo,name=name,revision=data['sha'],sha256=digest,bytes=f['size'])
    folder.mkdir(parents=True,exist_ok=True)
    final=folder/name
    part=root/(name+'.partial')
    if not final.exists():
        start=part.stat().st_size if part.exists() else 0
        if shutil.disk_usage(root).free < sizes[n]-start+3000000000:raise ValueError('Insufficient space')
        if start<sizes[n]:
            print(n,'start',start,flush=True)
            with requests.get(url+'/resolve/'+data['sha']+'/'+name+'?download=true',headers={'Range':f'bytes={start}-'} if start else {},stream=True,timeout=(25,110)) as r:
                if r.status_code not in (200,206):raise RuntimeError('Download HTTP '+str(r.status_code))
                if start and (r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-')):raise ValueError('Resume unsupported')
                with part.open('ab' if start else 'xb') as h:
                    for block in r.iter_content(1024*1024):
                        if h.tell()+len(block)>sizes[n]:raise ValueError('Unexpected extra bytes')
                        h.write(block)
    p=final if final.exists() else part
    if p.stat().st_size!=sizes[n]:raise ValueError('Incomplete '+str(p.stat().st_size))
    with p.open('rb') as h:
        if hashlib.file_digest(h,'sha256').hexdigest()!=digest:raise ValueError('SHA256 mismatch')
    if p!=final:part.rename(final)
    (root/(n+'B.json')).write_text(json.dumps(record,indent=2))
    print(n,'verified',final.stat().st_size,flush=True)
if __name__=='__main__':
    import requests
    for n in sys.argv[1:]:
        try:get(n)
        except requests.RequestException as err:
            print(n,type(err).__name__,getattr(err.response,'status_code',None),flush=True)
            sys.exit(1)
