"""Family implementation. Only packing, sync, orchestration and QA on host."""
import ctypes
from pathlib import Path
from collections import Counter
from time import perf_counter as now
from fused import Fused
from grouped import HERE as commands
from ternary import nd,np,program,here,old,pack_into,tensor
from ternary_model import Model
from layout225 import LUT
root=Path(__file__).resolve().parent
pack=ctypes.CDLL(str(root/'pack.dll')).pack
pack.argtypes=[ctypes.c_void_p]*3+[ctypes.c_size_t]*4
pack.restype=ctypes.c_bool

class Embeddings:
    def __init__(self,raw):self.raw=raw
    def __getitem__(self,index):
        row=self.raw[index]
        out=np.empty(len(row)*17,'u2')
        pack_into(row,out)
        return out

class Matrix:
    def __init__(self,raw,k):
        rows,pitch,_=raw.shape
        self.parts=[]
        self.width=k//128
        for offset in range(0,pitch,self.width):
            count=min(self.width,pitch-offset)
            pieces=[]
            batch=16384 if rows==248320 else rows
            for r in range(0,rows,batch):
                n=min(batch,rows-r)
                assert n%256==0 and n<=17408 and raw.flags.c_contiguous
                buf=nd.Buffer(n*self.width*18,np.uint16)
                if not pack(raw.ctypes.data+28*(r*pitch+offset),buf.array.ctypes.data,LUT.ctypes.data,n,pitch,count,self.width):
                    raise ValueError('Nonfinite scale')
                buf.to_device()
                pieces.append((n,buf))
            self.parts.append((128*count,pieces))
    def __getitem__(self,idx):
        # 219 slices residuals in old-format words at whole activation boundaries.
        row,col=idx
        assert row==slice(None) and col.start%(17*self.width)==0 and col.stop-col.start==self.width*17
        return self.parts[col.start//(17*self.width)]

class Device(Fused):
    def __init__(self,k,q,kv,v):
        nd.require_phoenix()
        assert (k,v) in ((2560,32),(4096,32),(5120,48))
        self.calls,self.timings=Counter(),Counter()
        self.k,self.v,self.rw=k,v,k//128*18
        self.heads=np.repeat(np.arange(kv),q//kv)
        self.vector=program(here/'vector')
        self.attention=program(old/'attention')
        self.state=program(root/f'state{v}')
        self.src=nd.Buffer(8*4096,np.float32)
        self.dst=nd.Buffer(8*1280,np.float32)
        self.control=self.src.array.reshape(8,4096)[:,:16]
        self.data=self.src.array.reshape(8,4096)[:,16:]
        self.states={}
        self.spare=nd.Buffer(v*133*128,np.float32)
        self.pending_norm=self.pending_rotation=None
    def prepare_groups(self):
        self.vectors={g:self.vector.entry(commands/f'vector-{g}.bin') for g in (2,3,4,5,6,8)}
        self.inputs=nd.Buffer(8*8*4096,np.float32)
        self.outputs=nd.Buffer(8*8*1280,np.float32)
        p=nd.Program(root/f'p{self.k}.xclbin',root/f'p{self.k}-0.bin')
        self.elementwise=p
        self.matrix={int(f.stem.split('-')[1]):p.entry(f) for f in root.glob(f'p{self.k}-*.bin')}
        self.header=nd.Buffer(9*self.rw,np.uint16)
        self.header.array.fill(0)
        self.header.array[-1]=1
        self.header.to_device()
        self.chunks=(8192+self.rw-1)//self.rw
        self.payload=nd.Buffer(16*self.chunks*self.rw,np.uint16)
        self.local=np.zeros((16,self.chunks*self.rw//2),'f')
        self.result=nd.Buffer(16*1024,np.float32)
        self.x=nd.Buffer(9*self.rw,np.uint16)
        self.x.array.fill(0)
        self.scores=nd.Buffer(17408,np.float32)
    def use_combined(self,enabled):
        assert enabled
        self.combined=True
    def project(self,w,x):
        if isinstance(w,np.ndarray):
            assert w.dtype==np.float32
            return self.fp32(w,x)
        if isinstance(w,Matrix):
            assert len(w.parts)==1
            w=w.parts[0]
        width,parts=w
        assert x.dtype==np.uint16 and len(x)==width<=self.k
        start=now()
        self.x.array[:width]=x
        self.x.array[width:self.k]=0
        output=np.empty(sum(n for n,_ in parts),'f')
        offset=last=0
        for n,bank in parts:
            if last!=n:
                self.x.array[-1]=n//256
                self.x.to_device()
                last=n
            self.matrix[n](bank,self.x,self.scores)
            self.calls['matrix']+=1
            output[offset:offset+n]=self.scores.from_device(0,n)
            offset+=n
        self.timings['matrix']+=now()-start
        return output
    def delta(self,state,qkv,alpha,beta,dt,a,z,gamma):
        v=self.v
        self.data[:,:512]=qkv[:4096].reshape(8,512)
        normalized=self.run(7)[:,:512].reshape(2,16,128).copy()
        for i,arr in enumerate((alpha,beta,dt,a)):
            self.data[:,6*i:6*(i+1)]=np.pad(arr,(0,48-v)).reshape(8,6)
        params=self.run(8)[:,:12].reshape(48,2)
        start=now()
        key=id(state)
        first=key not in self.states
        src=nd.Buffer(v*133*128,np.float32) if first else self.states[key]
        dst=self.spare
        hdr=src.array.reshape(v//2,133,2,128)
        hdr[:,:2]=np.tile(normalized.transpose(1,0,2),(v//16,1,1)).reshape(-1,2,2,128).transpose(0,2,1,3)
        hdr[:,2]=qkv[4096:].reshape(-1,2,128)
        hdr[:,3,:,:2]=params[:v].reshape(-1,2,2)
        if first:
            hdr[:,4:132]=state[:v].reshape(-1,2,128,128).transpose(0,2,1,3)
            src.to_device()
        else:
            for i in range(v//2):src.to_device(i*133*256,4*256)
        self.state(src,dst)
        self.calls['state']+=1
        self.states[key],self.spare=dst,src
        for i in range(v//2):dst.from_device((i*133+132)*256,256)
        self.data[:,:768]=np.pad(dst.array.reshape(-1,133,256)[:,132].flatten(),(0,6144-v*128)).reshape(8,768)
        self.data[:,768:1536]=np.pad(z,(0,6144-v*128)).reshape(8,768)
        self.data[:,1536:1664]=gamma
        self.timings['state']=self.timings.get('state',0)+now()-start
        return self.run(9).view(np.uint16)[:,:768].flatten()[:v*128]

class Family(Model):
    def __init__(self,path,m,t,off,d):
        self.depth=m['qwen35.block_count']
        self.d=d
        self.weights={}
        for name,desc in t.items():
            dims,kind,start=desc
            if kind==0:
                self.weights[name]=tensor(path,off,desc)
                continue
            assert kind==143 and dims[0]%128==0
            raw=np.memmap(path,mode='r',offset=off+start,dtype='u1',shape=(dims[1],dims[0]//128,28))
            if name=='token_embd.weight':
                self.weights[name]=Embeddings(raw)
                if 'output.weight' not in t:self.weights['output.weight']=Matrix(raw,d.k)
            else:self.weights[name]=Matrix(raw,d.k)
        self.reset()
    def reset(self):
        self.d.states.clear()
        self.d.pending_norm=self.d.pending_rotation=None
        super().reset()
    def flush(self):
        for _,cache in self.layers:
            if isinstance(cache,list):continue
            state=cache[1]
            bank=self.d.states[id(state)]
            state[:self.d.v]=bank.from_device().reshape(-1,133,2,128)[:,4:132].transpose(0,2,1,3).reshape(-1,128,128)
