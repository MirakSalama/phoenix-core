import sys, math
from pathlib import Path
from collections import Counter
import fetch
sys.path.insert(0,str(fetch.root.parent/'032_bionic_xdna1_bonsai'))
import inspect_header as gg
def scan(p):
 with p.open('rb') as f:
    assert f.read(4)==b'GGUF'
    ver,n,k=[gg.unpack(f,form) for form in ('I','Q','Q')]
    meta={}
    for _ in range(k):
        key=gg.string(f)
        kind=gg.unpack(f,'I')
        if key.startswith('prism.hadamard.') and kind==9:
            typ=gg.unpack(f,'I')
            meta[key]=[gg.value(f,typ) for _ in range(gg.unpack(f,'Q'))]
        else:
            meta[key]=gg.value(f,kind)
    t={}
    for i in range(n):
        name=gg.string(f)
        dims=tuple(gg.unpack(f,'Q') for _ in range(gg.unpack(f,'I')))
        t[name]=(dims,gg.unpack(f,'I'),gg.unpack(f,'Q'))
    return meta,t,(f.tell()+31)//32*32
def location(n):
 r,b=fetch.names(n)
 p=fetch.models/r/b
 return p if p.exists() else fetch.root/(b+'.partial')
if __name__=='__main__':
 for n in sys.argv[1:]:
    p=location(n)
    m,t,a=scan(p)
    print(n,p.stat().st_size,Counter(v[1] for v in t.values()))
    print(' '.join(k.split('.',1)[1]+'='+str(v) for k,v in m.items() if k.startswith('qwen') and len(str(v))<30))
    for name,(dims,dtype,off) in t.items():
        if not name.startswith('blk.') or name.startswith(('blk.0.','blk.3.')): print(name,dims,dtype)
