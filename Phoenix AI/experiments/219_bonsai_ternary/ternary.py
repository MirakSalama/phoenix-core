"""PTQ1_0 layout conversion on load. Model arithmetic runs on XDNA 1 only."""
from pathlib import Path
from collections import deque
import sys, json, time, traceback, ctypes
import numpy as np
from layout import scan, location, fetch
here=fetch.root
old=here.parent/'050_bonsai_native'
sys.path.insert(0,str(old))
from device import Device, nd, program
from bonsai import tokenizer,encode
ROWS=2048

def repack(raw):
    # Group 128. Five successive base-3 digits per byte across 16 then 8 lanes.
    # The last two bytes use four digits. Copy the binary16 scale bit for bit.
    b=raw.reshape(-1,28)
    result=np.empty((len(b),17),np.uint16)
    table=(((np.arange(256,dtype=np.uint16)[:,None]*np.array([1,3,9,27,81],np.uint16))&255)*3>>8).astype('u1')
    for i in range(0,len(b),32768):
        q=b[i:i+32768]
        block=result[i:i+len(q)]
        block[:,0]=q[:,26:].copy().view('<u2')[:,0]
        a=table[q[:,:26]]
        trits=np.concatenate([a[:,:16].transpose(0,2,1).reshape(-1,80),a[:,16:24].transpose(0,2,1).reshape(-1,40),
                             a[:,24:26,:4].transpose(0,2,1).reshape(-1,8)],axis=1)
        block[:,1:9]=np.packbits(trits==2,axis=1,bitorder='little').view('<u2')
        block[:,9:]=np.packbits(trits!=1,axis=1,bitorder='little').view('<u2')
    return result

def tensor(path,base,entry,target=None):
    dims,typ,offset=entry
    if typ==0:
        return np.memmap(path,mode='r',offset=base+offset,dtype='<f4',shape=dims[::-1]).copy()
    if typ!=143 or len(dims)!=2 or dims[0]%128:raise ValueError((typ,dims))
    raw=np.memmap(path,mode='r',offset=base+offset,dtype=np.uint8,shape=(dims[1],dims[0]//128,28))
    if target is None:target=np.empty((dims[1],dims[0]//128*17),np.uint16)
    if not (here/'pack.dll').is_file():
        target[:]=repack(raw).reshape(target.shape)
    else:
        pack_into(raw,target)
    return target

def pack_into(raw,target):
    if raw.dtype!=np.uint8 or target.dtype!=np.uint16 or not raw.flags.c_contiguous or not target.flags.c_contiguous or not target.flags.writeable:
        raise ValueError('Invalid packed ternary buffers')
    if raw.size%28 or target.size!=raw.size//28*17:raise ValueError('Wrong layout size')
    if not hasattr(pack_into,'fn'):
        fn=ctypes.CDLL(str(here/'pack.dll')).pack
        fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]
        fn.restype=None
        pack_into.fn=fn
    pack_into.fn(raw.ctypes.data,target.ctypes.data,raw.size//28)

class Ternary(Device):
    def __init__(self,k,q,kv,v):
        # Reuse the native attention/state kernels. Replace the old matrix and vector programs.
        from collections import Counter
        nd.require_phoenix()
        self.calls=Counter()
        self.bank={}
        self.slots=0
        self.use_bank=True
        self.timings=Counter()
        self.k=k
        self.heads=np.repeat(np.arange(kv),q//kv)
        self.v=v
        self.rw=((k//128)*17+7)//8*8
        self.gemv=program(here/f'ternary{k}')
        self.vector=program(here/'vector')
        self.attention=program(old/'attention')
        self.state=program(old/'state')
        self.src=nd.Buffer(8*4096,np.float32)
        self.dst=nd.Buffer(8*1280,np.float32)
        self.control=self.src.array.reshape(8,4096)[:,:16]
        self.data=self.src.array.reshape(8,4096)[:,16:]
        self.state_in=nd.Buffer(48*132*128,np.float32)
        self.state_out=nd.Buffer(48*129*128,np.float32)
        self.state_in.array.fill(0)
        self.w=nd.Buffer(ROWS*self.rw,np.uint16)
        self.x=nd.Buffer(9*self.rw,np.uint16)
        self.x.array.fill(0)
        self.y=nd.Buffer(ROWS,np.float32)
    def run(self,op,count=0,flag=0):
        start=time.perf_counter()
        result=super().run(op,count,flag)
        self.timings['transform' if op==14 else 'vector']+=time.perf_counter()-start
        return result
    def load(self,path,base,entry):
        # Reuse 053's XRT buffers. Pack directly into them so there is no second copy.
        dims,kind,_=entry
        if self.use_bank and kind==143 and dims[0]==self.k and ROWS<=dims[1]<=32768 and self.slots<384:
            rows=dims[1]
            groups=min(rows//ROWS,384-self.slots)
            words=self.k//128*17
            if groups:
                parent=nd.Buffer(rows*self.rw,np.uint16)
                arr=parent.array.reshape(rows,self.rw)[:,:words]
                if words==self.rw:tensor(path,base,entry,arr)
                else:
                    parent.array.fill(0)
                    arr[:]=tensor(path,base,entry)
                parent.to_device()
                for j in range(groups):
                    buf=nd.Buffer(ROWS*self.rw,np.uint16,parent=parent,offset_elems=j*ROWS*self.rw)
                    self.bank[buf.array.ctypes.data]=buf
                self.slots+=groups
                return arr
        return tensor(path,base,entry)
    def configure(self,m):
        h={k.split('.')[-1]:v for k,v in m.items() if k.startswith('prism.hadamard.')}
        assert h['transform']=='normalized-sylvester-walsh-hadamard' and h['sign_mode']=='explicit'
        self.block=b=h['block_size']
        assert 0<b<=4096 and (b&(b-1))==0
        signs=np.array(h['sign_values'],np.float32)
        assert len(signs)==sum(h['sign_widths']) and np.all(abs(signs)==1)
        self.signs=dict(zip(h['sign_widths'],np.split(signs,np.cumsum(h['sign_widths'])[:-1])))
        self.grouped=h.get('gdn_v_grouped',False)
        assert h['inverse_weight_names']==['token_embd.weight']
        self.rotated=set(h['weight_names'])
        if h.get('tied_output'):self.rotated.add('output.weight')
    def rotate(self,x,inverse=False):
        # Large transforms factor as H_outer x H_inner with only a transpose on host.
        signs=self.signs[len(x)]
        b=self.block
        assert len(x)%b==0
        inner=min(b,1024)
        outer=b//inner
        def transpose(z):
            return z.reshape(-1,outer,inner).transpose(0,2,1).flatten()
        def stage(values,sg,block,flags):
            width=min(1024,max(block,((len(values)+8*block-1)//(8*block))*block))
            dest=np.empty(len(values),np.uint16 if flags&4 else np.float32)
            self.control[:,3]=1/np.sqrt(block)
            self.control.view(np.int32)[:,4]=block
            for i in range(0,len(values),8*width):
                n=min(8*width,len(values)-i)
                rows=(n+width-1)//width
                for j,src in ((0,values),(1024,sg)):
                    if src is not None:
                        section=src[i:i+n]
                        if n%width:section=np.pad(section,(0,width-n%width))
                        self.data[:rows,j:j+width]=section.reshape(rows,width)
                result=self.run(14,width,flags).view(dest.dtype)
                dest[i:i+n]=result[:rows,:width].flatten()[:n]
            return dest
        if x.dtype==np.uint16:x=(x.astype(np.uint32)<<16).view(np.float32)
        if outer==1:return stage(x,signs,inner,2 if inverse else 5)
        y=stage(x,signs,inner,0 if inverse else 1)
        y=stage(transpose(y),transpose(signs) if inverse else None,outer,2 if inverse else 4)
        return y.reshape(-1,inner,outer).transpose(0,2,1).flatten()
    def embed(self,row):
        b=(self.k//128+7)//8
        buf=self.data.view(np.uint16)[:,:b*17]
        buf.fill(0)
        view=buf.copy().reshape(-1)
        view[:len(row)]=row
        buf[:]=view.reshape(buf.shape)
        return self.run(1,b)[:,:b*128].flatten()[:self.k]
    def norm(self,x,gamma):
        n=self.k//8
        self.data[:,:n]=x.reshape(8,n)
        self.data[:,640:640+n]=gamma.reshape(8,n)
        self.data[:,1280:1288]=self.run(2,n)[:,0]
        return self.run(3,n,np.float32(1/self.k).view(np.int32))[:,:n].view(np.uint16)[:,:n].flatten()
    def fp32(self,w,x):
        assert len(w)%8==0 and w.shape[1]==len(x)
        result=np.empty(len(w),np.float32)
        for j in range(0,len(w),8):
            self.data[:,4000]=0
            for i in range(0,len(x),2560):
                m=len(x[i:i+2560])
                self.data.view(np.uint16)[:,:m]=x[i:i+m]
                self.data[:,1280:1280+m]=w[j:j+8,i:i+m]
                self.data[:,4000]=self.run(13,m)[:,0]
            result[j:j+8]=self.data[:,4000]
        return result
    def project(self,w,x):
        if w.dtype==np.float32:return self.fp32(w,x)
        start=time.perf_counter()
        assert w.dtype==x.dtype==np.uint16 and len(x)<=self.k and w.shape[1]*128==len(x)*17
        self.x.array[:len(x)]=x
        self.x.array[len(x):self.k]=0
        self.x.to_device()
        target=self.w.array.reshape(ROWS,self.rw)
        out=np.empty(len(w),np.float32)
        if w.shape[1]<self.rw:target[:,w.shape[1]:]=0
        for i in range(0,len(w),ROWS):
            b=w[i:i+ROWS]
            cached=self.bank.get(b.ctypes.data) if self.use_bank and len(b)==ROWS and len(x)==self.k else None
            if cached is None:
                target[:len(b),:w.shape[1]]=b
                self.w.to_device()
                cached=self.w
            else:self.calls['resident']+=1
            self.gemv(cached,self.x,self.y)
            self.calls['matrix']+=1
            self.y.from_device()
            out[i:i+len(b)]=self.y.array[:len(b)]
        self.timings['matrix']+=time.perf_counter()-start
        return out
    def residual(self,x,w,packed):
        n=self.k//8
        self.data[:,:n]=x.reshape(8,n)
        for i in range(1,5):self.data[:,i*640:i*640+n]=0
        count=0
        for i in range(0,len(packed),self.k):
            v=self.project(w[:,i//128*17:(i+self.k)//128*17],packed[i:i+self.k])
            count+=1
            assert count<=5
            self.data[:,640*count:640*count+n]=v.reshape(8,n)
        return self.run(4,n,count)[:,:n].flatten()
    def feed(self,gate,up):
        out=np.empty(len(gate),np.uint16)
        for i in range(0,len(gate),8192):
            n=min(8192,len(gate)-i)//8
            self.data[:,:n]=gate[i:i+8*n].reshape(8,n)
            self.data[:,n:2*n]=up[i:i+8*n].reshape(8,n)
            out[i:i+8*n]=self.run(5,n).view(np.uint16)[:,:n].flatten()
        return out
    def convolve(self,history,current,kernel):
        out=np.empty(len(current),np.float32)
        for i in range(0,len(current),2048):
            n=min(2048,len(current)-i)//8
            for j,x in enumerate((*history,current)):
                self.data[:,j*n:(j+1)*n]=x[i:i+8*n].reshape(8,n)
            self.data[:,4*n:8*n]=kernel[i:i+8*n].reshape(8,4*n)
            out[i:i+8*n]=self.run(6,n)[:,:n].flatten()
        history.append(current)
        return out
    def delta(self,state,qkv,alpha,beta,dt,a,z,gamma):
        # Only the first v value heads contain real work. The original program has 48 slots.
        pad=lambda x,n:np.pad(x,(0,n-len(x)))
        return super().delta(state,pad(qkv,10240),pad(alpha,48),pad(beta,48),pad(dt,48),
                             pad(a,48),pad(z,6144),gamma)[:self.v*128]
    def rotary(self,heads,gamma,pos):
        h=len(heads)
        pad=24 if h>8 and h<=24 else 8
        if h>24:return np.concatenate([self.rotary(heads[i:i+8],gamma,pos) for i in range(0,h,8)])
        return super().rotary(np.pad(heads,((0,pad-h),(0,0))),gamma,pos)[:h]
    def attend(self,query,gate,cache):
        import device
        parts=[]
        for i in range(0,len(query),24):
            q=query[i:i+24]
            widths=((0,24-len(q)),(0,0))
            device.HEADS=np.pad(self.heads[i:i+24],(0,24-len(q)))
            parts.append(super().attend(np.pad(q,widths),np.pad(gate[i:i+24],widths),cache)[:len(q)*256])
        return np.concatenate(parts)
