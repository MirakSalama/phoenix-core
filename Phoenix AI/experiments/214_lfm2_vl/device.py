"""Device-only language path. An image slot refers to a position, not a vocabulary row."""
import os,sys,json,re,ctypes,importlib
from time import perf_counter as clock
from pathlib import Path
H=Path(__file__).resolve().parent
M=H/'model'
P=H.parents[1]/'dist/Phoenix-AI-Portable-win-x64/Models'
sys.path.insert(0,str(H.parent))
os.environ.update(PHOENIX_MODEL_DIR=str(P),PHOENIX_NPU_PROGRAMS=str(P/'lfm25-350m/npu-programs'),NPU_CHAT_X8_MODEL='lfm25-350m')
import numpy as np
from ml_dtypes import bfloat16 as bf
import lfm25_x8_model as base
import npu_direct as nd
from tokenizers import Tokenizer
x=base.x8
power=importlib.import_module('019_npu_power_modes')
def verify(dest,phase,cols):
    s=power.xrt('examine','--report','aie-partitions')
    (dest/(phase+'.log')).write_text(s)
    found=re.findall(r'Columns:\s*\[([0-9, ]+)\]',s)
    assert found and all([int(i) for i in line.split(',')]==cols for line in found),found
    assert re.search(r'\|\s*'+str(os.getpid())+r'\s*\|',s) and power.current_mode()=='performance'
    return len(found)

def mem():
    info=(ctypes.c_size_t*10)()
    info[0]=ctypes.sizeof(info)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(info),info[0])
    return dict(peak_mib=info[1]/2**20,working_mib=info[2]/2**20)

class VLCheckpoint(base.BF16Checkpoint):
    def map(self,key):
        assert key.startswith('model.')
        return super().map('model.language_model.'+key[6:])

class VL(base.X8Model):
    def __init__(self):
        super().__init__(tiers=(256,),checkpoint=VLCheckpoint(M/'model.safetensors'))
        assert x.WIDE and x.PREFILL_BATCH==2 and self.prefill_entries
        self.tok=Tokenizer.from_file(str(M/'tokenizer.json'))
        self.bypass=nd.Buffer(x.HIDDEN)

    def mixed_pair(self,rows):
        # Same ABI as lfm25_x8_model.prefill_batch. Keep the tied output head intact.
        pos=self.position
        assert len(rows)==2 and pos+2<=self.capacity
        for i in range(2):
            start=x.PAUX(i)
            a=self.io.array[start:start+132]
            a[:64],a[64:128]=base.rotary(pos+i)
            a[128:]=np.array([pos,64],dtype='i4').view(bf)
        self.io.to_device(x.PAUX(0),2*x.OBJ)
        self.io.write(np.stack(rows),x.PEMB(0))
        self.prefill_entries[256](self.weights,self.io,self.caches,self.caches.view(pos*128,x.APPEND_LEN_P))
        self.position+=2

    def answer(self,ids,features,limit=12):
        assert len(ids)+self.position+limit<=self.capacity and ids[-1]!=396
        n=ids.count(396)
        assert n==(0 if features is None else len(features))
        if n: assert features.shape==(n,1024) and features.dtype==np.dtype(bf)
        slots=iter(features if n else ())
        lookup=self.table.array.reshape(x.VOCAB,x.HIDDEN)
        start=clock()
        body=ids[:-1]
        for i in range(0,len(body)-1,2):
            pair=body[i:i+2]
            if 396 in pair:self.mixed_pair([next(slots) if t==396 else lookup[t] for t in pair])
            else:self.prefill_batch(pair)
        if len(body)%2:
            if body[-1]==396:
                pos=self.position
                self.bypass.write(next(slots))
                self._set_token_aux(pos,256)
                self.entries[256,False](self.weights,self.bypass,self.io,self.caches,self.caches.view(pos*128,x.APPEND_LEN),self.table)
                self.position+=1
            else:self.step(body[-1],False)
        out=[self.step(ids[-1])]
        first=clock()
        while len(out)<limit and out[-1]!=7:out.append(self.step(out[-1]))
        end=clock()
        return dict(ids=out,text=self.tok.decode(out),input=len(ids),positions=self.position,
                    first_ms=(first-start)*1000,wall_ms=(end-start)*1000,
                    decode_tps=(len(out)-1)/(end-first) if len(out)>1 else None,**mem())

def language(dest,source):
    start=clock()
    model=VL()
    load=clock()-start
    ctx=verify(dest,'language_start',[1,2,3,4])
    tests=json.loads((H/'bf16-control/cases.json').read_text())
    results={}
    for name,case in tests.items():
        if case['parent']:
            assert prev==case['parent']
            ids=[last]+case['suffix']
            features=None
        else:
            model.reset()
            ids=case['prompt']
            features=np.load(source/(name+'.npy'),allow_pickle=False).view(bf) if 396 in ids else None
        r=model.answer(ids,features)
        r['exact']=r['ids']==case['answer']
        results[name]=r
        last=r['ids'][-1]
        prev=name
        print(name,r['text'],r['ids'],r['exact'],flush=True)
    verify(dest,'language_end',[1,2,3,4])
    (dest/'answers.json').write_text(json.dumps(dict(rows=results,load_s=load,contexts=ctx,pid=os.getpid(),**mem()),indent=2))
    nd.finish()

if __name__=='__main__':
    assert __debug__ and power.current_mode()=='performance'
    nd.require_phoenix()
    language(Path(sys.argv[1]),Path(sys.argv[2]))
