from pathlib import Path
import sys,os,time,json,traceback,importlib
h=Path(__file__).resolve().parent
e=h.parent
app=e.parent/'dist/Phoenix-AI-Portable-win-x64/App'
sys.path[:0]=[str(h),str(e)]
os.environ.update(PHOENIX_MODEL_DIR=str(app.parent/'Models'),PHOENIX_NPU_PROGRAMS=str(h))
import gemma4_x8_model as x,npu_direct as nd,numpy as np
from layout import install
from tokenizers import Tokenizer
from ml_dtypes import bfloat16
import textwrap
s=(e/'162_int8/pack.py').read_text()
exec(textwrap.dedent(s[s.index('    def matrix'):s.index('    for src')]).replace('x.bfloat16','bfloat16'))
def convert(i,ck,dst,ple):
    splits=raw(i)
    original=np.empty(8*sum(splits),bfloat16)
    x._pack_layer(i,ck,original,ple)
    for a,out in zip(original.reshape(8,-1),dst.reshape(8,-1)):
        q,n,o,p,d,u,v,z=np.split(a,np.cumsum(splits)[:-1])
        gate=p[3072:].reshape(-1,2,1536).transpose(1,0,2)
        out[:]=np.concatenate([q[:2048],*matrix(q[2048:],1536),n,*matrix(o,8*x.head_size(i)),p[:3072],*matrix(gate,1536),*matrix(d,x.width(i)),u,v,z])
def layer(tag):
    global raw
    fast=tag=='layer'
    raw=install(x,True,fast)
    ck=x.BF16Checkpoint(x.MODEL/'model.safetensors')
    m=x.X8Gemma4.__new__(x.X8Gemma4)
    m.capacity=64;m.tiers=(64,)
    m.program=nd.Program(h/(tag+'.xclbin'))
    m.entries={(64,False):m.program.entry(h/(tag+'.bin'))}
    m.weights=tuple(nd.Buffer(n) for n in x.W_LEN)
    m.io,m.kv=nd.Buffer(x.IO_LEN),nd.Buffer(x.KV_LEN)
    m.io.array.fill(0);m.kv.array.fill(0);m.kv.to_device()
    m.table=ck.map(x.PREFIX+'embed_tokens.weight')
    m.ple_table=ck.map(x.PREFIX+'embed_tokens_per_layer.weight')
    m.ple_rows=m.io.array[x.PLE_BASE:].reshape(35,512)
    m.ple_rows[:,:256]=ck.map(x.PREFIX+'per_layer_projection_norm.weight')
    m.pad=0;m.placeholders=set()
    m.phases=m._phases(json.loads((x.MODEL/'config.json').read_text())['text_config']['rope_parameters'])
    proj=ck.map(x.PREFIX+'per_layer_model_projection.weight').reshape(35,256,1536)
    (convert if fast else x._pack_layer)(0,ck,m.weights[0].array,proj[0])
    m.weights[0].to_device()
    tok=Tokenizer.from_file(str(x.MODEL/'tokenizer.json'))
    ids=tok.encode('The order moved from Tuesday to Friday. What is the new delivery day? Explain 17 + 35. Write a short function to sort three invoices. القاهرة مدينة جميلة. '*3).ids[:64]
    assert len(ids)==64
    samples=[];outputs=[];cache=[]
    for rep in range(4):
        m.reset()
        for pos,token in enumerate(ids):
            start=time.perf_counter_ns()
            m.step(token,False)
            samples.append((time.perf_counter_ns()-start)/1e6)
            m.io.from_device()
            outputs.append(np.concatenate([m.io.array[x.slot(8,k):x.slot(8,k)+192] for k in range(8)]).astype('f'))
            cache.append(m.kv.from_device(pos*1024,512).astype('f').copy())
    np.savez(h/(sys.argv[2]+'.npz'),ms=samples,y=outputs,kv=cache,ids=ids,n=sum(x.W_LEN)*2-2048)
    nd.finish()
if __name__=='__main__':
    try:layer(sys.argv[1])
    except BaseException:traceback.print_exc();nd.finish(1)
