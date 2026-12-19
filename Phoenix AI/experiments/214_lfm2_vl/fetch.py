"""Get the pinned checkpoint with the published size and SHA256. No remote code."""
import hashlib,json,urllib.request as u
from pathlib import Path
H=Path(__file__).resolve().parent
M=H/'model'
M.mkdir(exist_ok=True)
rev=json.loads((H.parents[2]/'Phoenix Core/research/lfm2-vl-450m/metadata.json').read_text())['revision']
slug="LiquidAI/LFM2-VL-450M"
api=json.load(u.urlopen('https://huggingface.co/api/models/'+slug+'/revision/'+rev+'?blobs=true',timeout=25))
assert api['sha']==rev
(M/'manifest.json').write_text(json.dumps(api['siblings'],indent=2))
for f in api['siblings']:
    name=f['rfilename']
    if name not in ['model.safetensors','config.json','generation_config.json','chat_template.jinja','tokenizer_config.json','special_tokens_map.json','tokenizer.json','preprocessor_config.json','processor_config.json','LICENSE']: continue
    n=f['size']
    assert 0<n<1000000000
    dst=M/name
    if not dst.exists():
        print('fetch',name,n,flush=True)
        tmp=dst.with_suffix('.part')
        with u.urlopen('https://huggingface.co/'+slug+'/resolve/'+rev+'/'+name,timeout=90) as inp,tmp.open('wb') as out:
            assert inp.status==200
            while b:=inp.read(1024*1024):
                assert out.tell()+len(b)<=n
                out.write(b)
    else: tmp=dst
    assert tmp.stat().st_size==n
    if 'lfs' in f:
        with tmp.open('rb') as fp: assert hashlib.file_digest(fp,'sha256').hexdigest()==f['lfs']['sha256']
    else:
        assert hashlib.sha1(f'blob {n}\0'.encode()+tmp.read_bytes()).hexdigest()==f['blobId']
    if tmp!=dst: tmp.replace(dst)
print('verified',rev)
