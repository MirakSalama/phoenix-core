"""Reuse 219's exact matrix layout and vector arithmetic in one 16-tile program."""
from pathlib import Path
from grouped import Grouped, HERE as commands
from ternary import nd,np,here as baseline
import time

root=Path(__file__).resolve().parent

class Combined(Grouped):
    combined=False

    def use_combined(self,enabled):
        if enabled==self.combined:return
        if enabled:
            if not hasattr(self,'shared'):
                self.original=self.gemv,self.batched
                program=nd.Program(root/f'combined{self.k}.xclbin',baseline/f'ternary{self.k}.bin')
                self.shared=program,{g:program.entry(commands/f'ternary{self.k}-{g}.bin') for g in (2,4)}
                self.elementwise=program.entry(root/f'combined{self.k}.bin')
                self.header=nd.Buffer(9*self.rw,np.uint16)
                self.header.array.fill(0)
                self.header.array[-1]=1
                self.header.to_device()
                self.chunks=(8192+self.rw-1)//self.rw
                self.payload=nd.Buffer(16*self.chunks*self.rw,np.uint16)
                self.result=nd.Buffer(16*1024,np.float32)
                self.local=np.zeros((16,self.chunks*self.rw//2),'f')
            self.gemv,self.batched=self.shared
        else:self.gemv,self.batched=self.original
        self.combined=enabled

    def _dispatch(self,op,lanes):
        # Alternate packets between the two rows on each memory stream.
        self.local[lanes:,0]=0
        self.payload.array.reshape(8,self.chunks,2,self.rw)[:]=self.local.view('u2').reshape(8,2,self.chunks,self.rw).transpose(0,2,1,3)
        self.payload.to_device()
        self.elementwise(self.payload,self.header,self.result)
        self.calls[f'shared{op}']+=1
        return self.result.from_device().reshape(8,64,2,16).transpose(0,2,1,3).reshape(16,1024)[:lanes]

    def run(self,op,count=0,flag=0):
        if not self.combined or op not in (2,3,4,14):return super().run(op,count,flag)
        start=time.perf_counter()
        self.control.view('i4')[:,:3]=(op,count,flag)
        end={2:count,3:1288,4:3200+count,14:1024+count}[op]
        self.local[:8,:16+end]=self.src.array.reshape(8,4096)[:,:16+end]
        result=self._dispatch(op,8)
        self.timings['transform' if op==14 else 'vector']+=time.perf_counter()-start
        return result

    def feed(self,gate,up):
        if not self.combined:return super().feed(gate,up)
        start=time.perf_counter()
        out=np.empty(len(gate),np.uint16)
        for i in range(0,len(gate),16384):
            n=min(16384,len(gate)-i)//16
            self.local[:,:3].view('i4')[:]=(5,n,0)
            self.local[:,16:16+n]=gate[i:i+16*n].reshape(16,n)
            self.local[:,16+n:16+2*n]=up[i:i+16*n].reshape(16,n)
            out[i:i+16*n]=self._dispatch(5,16).view('u2')[:,:n].flatten()
        self.timings['vector']+=time.perf_counter()-start
        return out
