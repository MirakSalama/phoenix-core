"""Check dispatch counts and scheduled payloads against the recorded image runs."""
import json,sys
from pathlib import Path
from collections import Counter
from math import ceil
def schedule(version,width):
    c=Counter()
    cols=width//4
    ticks=144 if version==214 else 216
    rows=16 if version==214 else 64
    def mat(label,g,m,k,n,num=1):
        depth=ceil(k/24) if version==214 else k//16+4
        per=ticks//depth
        blocks=g*(m//rows)*(n//32)
        c[label]+=num*ceil(blocks/(per*cols))
    def element(m,d,num=1):c['element']+=num*ceil(m*d/(512*ticks*cols))
    def norm(m,d,num=1):c['norm']+=num*ceil(m/(cols*(ticks//(3*(d//768)))))
    element(256,768,2)
    mat('patch',1,256,768,768)
    norm(256,768,25)
    mat('attention projections',1,256,768,768,48)
    mat('attention scores',12,256,64,256,12)
    element(256,256*12,12)
    mat('attention values',12,256,256,64,12)
    element(256,768,24)
    mat('mlp up',1,256,768,3072,12)
    element(256,3072,12)
    mat('mlp down',1,256,3072,768,12)
    norm(64,3072)
    mat('projector',1,64,3072,2560)
    element(64,2560)
    mat('projector',1,64,2560,1024)
    calls=sum(c.values())
    return dict(calls=calls,by_stage=dict(c),input=calls*cols*ticks*4096,output=calls*cols*ticks*1024)
if __name__=='__main__':
    result={f'{w}-{v}':schedule(v,w) for w in (20,16) for v in (214,215)}
    if len(sys.argv)==2:
        d=Path(sys.argv[1])
        summary=json.loads((d/'summary.json').read_text())
        for key,s in result.items():
            assert s['calls']==summary[key]['calls']
            assert s['input']+s['output']==summary[key]['scheduled_bytes']
        (d/'traffic.json').write_text(json.dumps(result,indent=2))
    for label,s in result.items():print(label,s['calls'],s['by_stage'])
