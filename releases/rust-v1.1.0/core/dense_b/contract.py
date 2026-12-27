"""Dense causal decoder packet contract, separate from existing calibrated programs."""
from pathlib import Path
from onboard22 import digest
import json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROGRAM=ROOT/'dev/core2/dense-b'
TIERS=(64,256,1024,2048)
def streams():
    desc={f'v{n}':(n,0) for n in (256,1024,2048,2560)}
    desc.update({f'a{t}':(1024,t*2) for t in TIERS})
    for rows,cols in ((1024,1024),(1792,1024),(5120,1024),(1024,2560),(8192,1024)):
        desc[f'm{rows}_{cols}']=(rows,cols//16)
        if rows <= 5120:desc[f'b{rows}_{cols}']=(2*rows,cols//32)
    desc.update({f'p{t}':(2048,t*2) for t in TIERS})
    desc['f5120_1024']=(5120,64)
    return desc

def source_tag():
    return ''.join(digest(p)[:10] for p in (HERE/'decoder.cc',HERE/'build.py',HERE/'contract.py',
                    ROOT.parent/'Phoenix AI/experiments/kernels/x8/x8_math.h'))
def verify():
    record=json.loads((PROGRAM/'streams.json').read_bytes())
    if (record['tag']!=source_tag() or record['binary']!=digest(PROGRAM/'layer.xclbin')
        or record['streams']!={n:digest(PROGRAM/(n+'.bin')) for n in streams()}):
        raise ValueError('Dense B program integrity mismatch')
    return record['binary']

