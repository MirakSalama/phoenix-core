"""Additional schedules for the unmodified 219 NPU arithmetic kernels."""
from pathlib import Path
import time
from ternary import Ternary, nd, np, ROWS

HERE=Path(__file__).resolve().parent

class Grouped(Ternary):
    matrix_group=1
    vector_group=False

    def prepare_groups(self):
        self.large=nd.Buffer(4*ROWS*self.rw,np.uint16)
        self.scores=nd.Buffer(4*ROWS,np.float32)
        self.views={}
        self.batched={g:self.gemv.entry(HERE/f'ternary{self.k}-{g}.bin') for g in (2,4)}
        self.vectors={g:self.vector.entry(HERE/f'vector-{g}.bin') for g in (2,3,4,5,6,8)}
        self.inputs=nd.Buffer(8*8*4096,np.float32)
        self.outputs=nd.Buffer(8*8*1280,np.float32)

    def project(self,w,x):
        if self.matrix_group==1 or len(w)<2*ROWS or w.dtype==np.float32:
            return super().project(w,x)
        start=time.perf_counter()
        assert w.dtype==x.dtype==np.uint16 and len(x)<=self.k and w.shape[1]*128==len(x)*17
        self.x.array[:len(x)]=x
        self.x.array[len(x):self.k]=0
        self.x.to_device()
        out=np.empty(len(w),np.float32)
        offset=0
        while offset<len(w):
            remaining=(len(w)-offset)//ROWS
            group=4 if self.matrix_group==4 and remaining>=4 else 2 if remaining>=2 else 1
            chunk=w[offset:offset+group*ROWS]
            cached=self.bank.get(chunk.ctypes.data) if self.use_bank and len(x)==self.k and len(chunk)==group*ROWS else None
            if cached is None:
                cached=self.large
                view=cached.array.reshape(-1,self.rw)[:len(chunk)]
                view[:,:w.shape[1]]=chunk
                view[:,w.shape[1]:]=0
                cached.to_device(0,group*ROWS*self.rw)
            else:
                if group>1:
                    key=(chunk.ctypes.data,group)
                    if key not in self.views:
                        parent=cached.parent
                        begin=(chunk.ctypes.data-parent.array.ctypes.data)//2
                        self.views[key]=nd.Buffer(group*ROWS*self.rw,np.uint16,parent=parent,offset_elems=begin)
                    cached=self.views[key]
                self.calls['resident']+=group
            launch=self.gemv if group==1 else self.batched[group]
            launch(cached,self.x,self.scores)
            self.calls['matrix']+=1
            out[offset:offset+len(chunk)]=self.scores.from_device(0,len(chunk))
            offset+=len(chunk)
        self.timings['matrix']+=time.perf_counter()-start
        return out

    def packets(self,g,op,count):
        # Each of the eight lanes drains its own independent packets in order.
        packets=self.inputs.array[:8*g*4096].reshape(8,g,4096).transpose(1,0,2)
        packets[:,:,:3].view('i4')[:]=(op,count,0)
        return packets
    def execute(self,g,op):
        start=time.perf_counter()
        self.inputs.to_device(0,8*g*4096)
        self.vectors[g](self.inputs,self.outputs)
        y=self.outputs.from_device(0,8*g*1280).reshape(8,g,1280).transpose(1,0,2)
        self.calls[f'op{op}']+=1
        self.timings['vector']+=time.perf_counter()-start
        return y

    def fp32(self,w,x):
        if not self.vector_group:return super().fp32(w,x)
        g=len(w)//8
        assert g in (2,4,6) and w.shape==(g*8,len(x))
        a=self.packets(g,13,0)
        payload=a[:,:,16:]
        payload[:,:,4000]=0
        for i in range(0,len(x),2560):
            v=x[i:i+2560]
            a[:,:,1].view('i4')[:]=len(v)
            payload.view('u2')[:,:,:len(v)]=v
            payload[:,:,1280:1280+len(v)]=w[:,i:i+len(v)].reshape(g,8,-1)
            payload[:,:,4000]=self.execute(g,13)[:,:,0]
        return payload[:,:,4000].flatten()

    def convolve(self,history,current,kernel):
        if not self.vector_group:return super().convolve(history,current,kernel)
        g=len(current)//2048
        assert 2048*g==len(current) and g in (3,4,5)
        x=self.packets(g,6,256)[:,:,16:]
        for j,v in enumerate((*history,current)):
            x[:,:,j*256:(j+1)*256]=v.reshape(g,8,256)
        x[:,:,1024:2048]=kernel.reshape(g,8,1024)
        y=self.execute(g,6)[:,:,:256].flatten()
        history.append(current)
        return y

    def feed(self,gate,up):
        if not self.vector_group or len(gate)<=8192:return super().feed(gate,up)
        g=(len(gate)+8191)//8192
        x=self.packets(g,5,1024)[:,:,16:]
        for j,v in enumerate((gate,up)):
            x[:,:,j*1024:(j+1)*1024]=np.pad(v,(0,g*8192-len(v))).reshape(g,8,1024)
        return self.execute(g,5).view('u2')[:,:,:1024].flatten()[:len(gate)]

    def select(self,logits):
        if not self.vector_group:return super().select(logits)
        a=self.packets(8,12,3880)
        a[:,:,3].view('i4')[:]=np.arange(0,len(logits),3880,dtype='i4').reshape(8,8)
        a[:,:,16:3896]=logits.reshape(8,8,3880)
        result=self.execute(8,12)
        self.data[:,:64]=result[:,:,0].flatten()
        self.data[:,64:128]=result[:,:,1].flatten()
        return int(self.run(12,64,1)[0,1])
