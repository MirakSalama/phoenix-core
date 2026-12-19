"""Read-only compatibility inventory. Fetch the public header only with --metadata."""
from pathlib import Path
import hashlib, json, math, sys, urllib.request
HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2]/'Phoenix AI/dist/Phoenix-AI-Portable-win-x64/Models/lfm25-350m'
REPO = 'https://huggingface.co/LiquidAI/LFM2-VL-450M'

def fetch():
    def read(url, limit, offset=None):
        req = urllib.request.Request(url)
        if offset is not None:
            end = offset+limit-1
            req.add_header('Range',f'bytes={offset}-{end}')
        with urllib.request.urlopen(req,timeout=20) as f:
            if offset is not None and (f.status!=206 or
                    not f.headers.get('Content-Range','').startswith(f'bytes {offset}-{end}/')):
                raise ValueError('Refusing non-range response')
            return f.read(limit)
    rev=json.loads(read(REPO.replace('.co/','.co/api/models/'),512000))['sha']
    url=REPO+'/resolve/'+rev+'/model.safetensors'
    n=int.from_bytes(read(url,8,0),'little')
    if not 0<n<=1048576: raise ValueError('Unexpected header length')
    header=read(url,n,8)
    return dict(revision=rev,header_sha256=hashlib.sha256(header).hexdigest(),
                header=json.loads(header),config=json.loads(read(REPO+'/raw/'+rev+'/config.json',32768)))

def specs(header):
    return {k:(v['dtype'],v['shape']) for k,v in header.items() if k!='__metadata__'}

def compare(data):
    with (LOCAL/'model.safetensors').open('rb') as f:
        size=int.from_bytes(f.read(8),'little')
        local=specs(json.loads(f.read(size)))
    remote=specs(data['header'])
    text={k.replace('model.language_model.','model.',1):v for k,v in remote.items()
          if k.startswith('model.language_model.')}
    total=sum(math.prod(shape) for _,shape in remote.values())
    parts={}
    for prefix in ('language_model','vision_tower','multi_modal_projector'):
        items=[v for k,v in remote.items() if k.startswith('model.'+prefix+'.')]
        parts[prefix]=dict(tensors=len(items),parameters=sum(math.prod(s) for _,s in items))
    result=dict(revision=data['revision'],parameters=total,parts=parts,
                local_tensors=len(local),matching=sum(local.get(k)==v for k,v in text.items()),
                incompatible=sorted(k for k in local.keys()|text.keys() if local.get(k)!=text.get(k)),
                share_by_parameter=parts['language_model']['parameters']/total,
                language_layer_order=data['config']['text_config']['layer_types']==json.loads((LOCAL/'config.json').read_text())['layer_types'])
    (HERE/'comparison.json').write_text(json.dumps(result,indent=2))
    print({**result,'incompatible':result['incompatible'][:4]})

if __name__=='__main__':
    path=HERE/'metadata.json'
    if '--metadata' in sys.argv:
        data=fetch()
        path.write_text(json.dumps(data,indent=1))
    compare(json.loads(path.read_text()))
