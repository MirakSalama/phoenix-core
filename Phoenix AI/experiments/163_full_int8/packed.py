from pathlib import Path
import numpy as np
import json, gc
from layout import layout,segments,HEAD_LEN
import lfm3_x8_model as x
import npu_direct as nd
h=Path(__file__).resolve().parent

def matrix(block,k):
    rows=block.reshape(-1,k).astype(np.float32)
    if len(rows)%16:rows=np.pad(rows,((0,16-len(rows)%16),(0,0)))
    scales=(np.max(np.abs(rows),axis=1)/127).astype(x.bfloat16)
    scales[scales==0]=1
    weights=np.rint(rows/scales.astype(np.float32)[:,None]).clip(-127,127).astype(np.int8)
    w=weights.reshape(-1,2,8,k//64,4,16).transpose(0,3,4,1,5,2)
    payload=np.ascontiguousarray(w).reshape(-1).view(x.bfloat16)
    padded=np.zeros(((len(scales)+511)//512)*512,x.bfloat16)
    padded[:len(scales)]=scales
    return padded,payload

def convert(src,dest,kind):
    for raw,dst in zip(src.reshape(8,-1),dest.reshape(8,-1),strict=True):
        a,b,c,d,g=np.split(raw,np.cumsum(x.segments(kind))[:-1])
        tail=2048 if kind==x.CONV else 0
        pair=c[4096:].reshape(960,2,2048).transpose(1,0,2)
        parts=[a[:2560],*matrix(a[2560:len(a)-tail],2048),a[len(a)-tail:],*matrix(b,2048),
               c[:4096],*matrix(pair,2048),*matrix(d,7680),g]
        pos=0
        for arr in parts:
            dst[pos:pos+arr.size].view(np.uint16)[:]=arr.view(np.uint16)
            pos+=arr.size
        assert pos==len(dst)

class Packed(x.X8Lfm3):
    def __init__(self,log,tiers=x.TIERS):
        self.tiers=(1024,)
        self.capacity=1024
        self.blocked_token=-1
        self.config=json.loads((x.MODEL/'config.json').read_text())
        assert tuple(self.config['layer_types'])==tuple(x.KIND_NAMES[k] for k in x.KINDS)
        self.program=nd.Program(h/'full.xclbin')
        self.entries={(1024,select):self.program.entry(h/('full.bin' if select else 'body.bin')) for select in [True,False]}
        layers,lengths=layout(x.KINDS)
        self.weights=tuple(nd.Buffer(n) for n in lengths)
        self.io,self.kv=nd.Buffer(x.IO_LEN),nd.Buffer(x.KV_LEN)
        ck=x.BF16Checkpoint(x.MODEL/'model.safetensors')
        self.table=ck.map('model.embed_tokens.weight')
        gamma=ck.load('model.embedding_norm.weight')
        w=self.weights[0].array
        for k in range(8):
            off=k*HEAD_LEN
            for j in range(0,16000,512):
                start=k*16000+j
                for arr in matrix(self.table[start:start+min(512,16000-j)],2048):
                    w[off:off+arr.size].view(np.uint16)[:]=arr.view(np.uint16)
                    off+=arr.size
            assert off==(k+1)*HEAD_LEN
            p=8*HEAD_LEN+k*2560
            w[p:p+2048]=gamma
            w[p+2048:p+2560]=0
            w[p+2548:p+2554]=np.array([x.OUTPUT,0,k*16000],np.int32).view(x.bfloat16)
        # Release the packing map. Only the requested input embedding rows are read later.
        self.table=ck.map('model.embed_tokens.weight')
        for i,(bank,start) in enumerate(layers):
            kind=x.KINDS[i]
            raw=np.empty(8*sum(x.segments(kind)),x.bfloat16)
            x._pack_layer(i,ck,raw)
            convert(raw,self.weights[bank].array[start:start+8*sum(segments(kind))],kind)
            del raw
        for buf in self.weights:buf.to_device()
        self.phases=self._phases()
        self.reset()
