from pathlib import Path
import os,sys,time,json,importlib,traceback,subprocess
here=Path(__file__).resolve().parent
app=here.parent.parent/'dist/Phoenix-AI-Portable-win-x64/App'
partial='--seven' in sys.argv
fused=not partial and '--split' not in sys.argv
if 'run' not in sys.argv:
    log=here/('seven.log' if partial else 'run.log')
    with open(log,'w') as f:
        r=subprocess.run([str(app/'runtime/python/python.exe'),'-B','-u',__file__,'run',*sys.argv[1:]],stdout=f,stderr=subprocess.STDOUT,timeout=90)
    print('\n'.join(log.read_text().splitlines()[-7:]))
    sys.exit(r.returncode)
sys.path.insert(0,str(here.parent))
os.environ.update(PHOENIX_MODEL_DIR=str(app.parent/'Models'),PHOENIX_NPU_PROGRAMS=str(app/'cache/phoenix-portable-programs'),NPU_CHAT_X8_MODEL='lfm25-230m')
import npu_direct as nd
import numpy as np
import lfm25_x8_model as base
import x16 as x
from tokenizers import Tokenizer
chat=importlib.import_module('010_lfm25_npu_chat')
tok=Tokenizer.from_file(str(base.MODEL/'tokenizer.json'))
class Wide(base.X8Model):
    def __init__(self,table):
        self.table=table
        first=4 if fused else 0
        self.prog=nd.Program(here/f'decode{first}.xclbin',here/f'decode{first}.bin')
        self.parts=[self.prog] if fused else [self.prog]+[self.prog.entry(here/f'decode{i}.bin') for i in (1,2,3)]
        if fused: self.body=self.prog.entry(here/'decode5.bin')
        self.times=[]
        packed=np.empty(x.W_LEN,dtype=x.bfloat16)
        x.pack_weights(base.BF16Checkpoint(base.MODEL/'model.safetensors'),packed)
        self.weights=[]
        for block in np.split(packed,[] if fused else [x.LAYER_OFFSETS[7],x.LAYER_OFFSETS[13],x.HEAD_OFFSET]):
            buf=nd.Buffer(block.size)
            buf.write(block)
            self.weights.append(buf)
        self.inter=nd.Buffer(x.VOCAB*x.HIDDEN)
        self.inter.write(table.array.reshape(8,2,8192,512).transpose(0,2,1,3))
        self.io=nd.Buffer(x.IO_LEN)
        self.caches=nd.Buffer(x.CACHES_LEN)
        self.reset()
    def reset(self):
        self.position=0
        self.io.write(np.zeros(x.IO_LEN,dtype=x.bfloat16))
    def step(self,t,select=True):
        assert self.position<64
        self._set_token_aux(self.position,64)
        try:
            args=(self.table.view(t*1024,1024),self.io,self.caches,
                  self.caches.view(self.position*128,x.APPEND_LEN),self.inter)
            times=[]
            for i,op in enumerate(self.parts if select else [self.body]):
                start=time.perf_counter()
                op(self.weights[i],*args)
                times.append(1000*(time.perf_counter()-start))
                if partial: break
            self.times.append(times)
        except RuntimeError:
            print('stalled at',i,'position',self.position,'previous timings',times)
            raw=self.io.from_device().view(np.uint16)
            np.save(here/('seven-stalled.npy' if partial else 'stalled.npy'),raw)
            print('nonempty tiles per stage',[(raw[x.SLOT(s,0):x.SLOT(s+1,0)].reshape(16,512)!=0).any(1).sum().item() for s in range(1,7)])
            raise
        self.position+=1
        if partial or not select: return
        return int(self.io.from_device(x.SLOT(6,0),2).view(np.int32)[0])
def snapshot(m):
    z=x if isinstance(m,Wide) else base.x8
    raw=m.io.from_device(z.SLOT(4,0),2*z.CORES*512).reshape(2,z.CORES,512)
    hidden=raw[0,:,:1024//z.CORES].flatten().view(np.uint16)
    ids=raw[1,:,2:4].copy().view(np.int32).flatten()
    print(z.CORES,'position',m.position,'candidates',ids.tolist())
    assert np.array_equal(ids//z.VOCAB_ROWS,np.arange(z.CORES))
    return hidden
def run(m,p,n):
    m.reset()
    tokens=tok.encode(chat.render_chat([dict(role='user',content=p)]),add_special_tokens=False).ids
    assert len(tokens)+n<=64
    for t in tokens: t=m.step(t)
    ans=[t]
    start=time.perf_counter()
    while len(ans)<n and ans[-1]!=7:
        ans.append(m.step(ans[-1]))
    elapsed=time.perf_counter()-start
    return dict(prompt=p,ids=ans,answer=tok.decode(ans).strip(),steps=len(ans)-1,seconds=elapsed)
def main():
    nd.require_phoenix()
    a=base.X8Model(tiers=(64,))
    b=Wide(a.table)
    if partial:
        from statistics import median
        ctrl=nd.Program(here/'control.xclbin',here/'control.bin')
        a.entries[64,False]=ctrl
        data={8:[],16:[]}
        ids=tok.encode('Explain how a small language model works on a laptop. Give me three examples of real tasks.').ids[:16]
        for size,m,z in [(8,a,base.x8),(16,b,x),(16,b,x),(8,a,base.x8)]:
            m.reset()
            outputs=[]
            for t in ids:
                start=time.perf_counter()
                if size==8: m.step(t,select=False)
                else: m.step(t)
                ms=1000*(time.perf_counter()-start)
                raw=m.io.from_device(z.SLOT(4,0),z.CORES*512).reshape(z.CORES,512)
                outputs.append(raw[:,:1024//size].copy().view(np.uint16).flatten())
                data[size].append(ms)
            print(size,len(outputs),flush=True)
            if len(data[8])==len(ids) and not data[16]: ref=np.array(outputs)
            print('exact values',int(np.sum(ref==outputs)),ref.size)
            assert np.array_equal(ref,outputs)
        for size,v in data.items(): print(size,'median ms',median(t for i,t in enumerate(v) if i%len(ids)))
        (here/'seven.json').write_text(json.dumps(dict(ids=ids,ms=data,exact=True),indent=2))
        return
    for t in [1,17,91,256,1023]:
        for m in [a,b]:
            print('check',type(m).__name__,t)
            value=m.step(t)
            hidden=snapshot(m)
            if m is a: ref,expected=hidden,value
            else:
                print('mismatches',np.count_nonzero(hidden!=ref),value,expected)
                assert value==expected and np.array_equal(hidden,ref)
    results={8:[],16:[]}
    checks=[('What is 7 plus 5? Answer with only the number.','12'),('What is the capital of France? Answer with just the city name.','Paris'),('Write only the next number in this sequence: 2, 4, 6, 8,','10')]
    speed='Count from 1 to 50, separated by commas.'
    for size,m in [(8,a),(16,b),(16,b),(8,a)]:
        if not results[size]:
            for p,answer in checks:
                row=run(m,p,12)
                row['correct']=row['answer'].rstrip('.').lower()==answer.lower()
                results[size].append(row)
        for _ in range(2):
            results[size].append(run(m,speed,32))
        (here/'results.json').write_text(json.dumps(results,indent=2))
    for size,rows in results.items():
        times=rows[len(checks):]
        print(size,'tok/s',round(sum(r['steps'] for r in times)/sum(r['seconds'] for r in times),3),'correct',sum(r['correct'] for r in rows[:3]),[r['answer'] for r in rows[:3]],'sample',times[0]['answer'])
    print('identical',all(u['ids']==v['ids'] for u,v in zip(results[8],results[16])),'tokens',sum(len(r['ids']) for r in results[8]))
    print('stage ms',np.median(b.times,axis=0))
    (here/'timings.json').write_text(json.dumps(b.times))
    if fused:
        records={}
        for size,m,z in [(8,a,base.x8),(16,b,x)]:
            ms={True:[],False:[]}
            for j,sel in enumerate([True,False,False,True]*4):
                m.reset()
                start=time.perf_counter()
                v=m.step(17,select=sel)
                elapsed=1000*(time.perf_counter()-start)
                raw=m.io.from_device(z.SLOT(4,0),z.CORES*512).reshape(z.CORES,512)
                state=raw[:,:1024//size].copy().view(np.uint16).flatten()
                if size==8 and j==0: reference=state
                assert np.array_equal(reference,state)
                if j>=4: ms[sel].append(elapsed)
            records[size]=dict(body=ms[False],full=ms[True],weights_bytes=2*z.W_LEN,table_bytes=2*z.VOCAB*z.HIDDEN)
            print(size,'body/full ms',np.median(ms[False]),np.median(ms[True]),2*z.W_LEN)
        (here/'memory.json').write_text(json.dumps(records,indent=2))
try: main()
except Exception:
    traceback.print_exc()
    nd.finish(1)
nd.finish()
