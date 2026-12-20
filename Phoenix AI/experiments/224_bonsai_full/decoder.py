"""Experiment 224. One command per Bonsai 2B layer, same ternary arithmetic."""
from pathlib import Path
from collections import Counter
import time
from ternary import nd, np, Ternary, tensor, program, here
from device import FREQUENCIES
from stream import Stream,pack
from ternary_model import Model

root=Path(__file__).resolve().parent

class Edges(Ternary):
    """Use the original embedding and final index reduction. No unused contexts."""
    def __init__(self,m):
        nd.require_phoenix()
        self.calls,self.timings=Counter(),Counter()
        self.k,self.v=2048,16
        self.configure(m)
        self.vector=program(here/'vector')
        self.src=nd.Buffer(8*4096,np.float32)
        self.dst=nd.Buffer(8*1280,np.float32)
        self.control=self.src.array.reshape(8,4096)[:,:16]
        self.data=self.src.array.reshape(8,4096)[:,16:]
        self.head=program(root/'head')
        self.input=nd.Buffer(17*136,np.float32)
        self.input.array.fill(0)
        self.results=nd.Buffer(123*16*128,np.float32)

    def bind(self,path,t,off):
        assert 'output.weight' not in t and 'output.weight' in self.rotated
        assert t['token_embd.weight'][:2]==((2048,248320),143)
        self.table=nd.Buffer(15552*16*136,np.float32)
        a=self.table.array.reshape(8,15552,2,136)
        for start,v in ((0,tensor(path,off,t['output_norm.weight'])),(16,self.signs[2048])):
            temp=np.zeros(16*136,'f')
            temp[:2048]=v
            a[:,start:start+16,:,:]=temp.reshape(1,16,1,136)
        self.embedding=a[:,32:].view('u2')
        # Repack one lane at a time instead of keeping a duplicate vocabulary.
        dims,kind,base=t['token_embd.weight']
        for j in range(16):
            entry=((2048,15520),kind,base+j*15520*16*28)
            self.embedding[j//2,:,j%2]=tensor(path,off,entry)
        self.table.to_device()

    def score(self,h):
        self.input.array[:2048]=h
        self.input.to_device()
        self.head(self.table,self.input,self.src,self.results)
        out=self.results.from_device().reshape(8,123,2,128)
        self.winners=out[:,122,:,:2].reshape(16,2)
        return out[:,:122].transpose(0,2,1,3).reshape(16,-1)[:,:15520].flatten()

    def select(self,logits):
        self.data[:,:16]=self.winners[:,0]
        self.data[:,64:80]=self.winners[:,1]
        return int(self.run(12,16,1)[0,1])

def attention_bank(w,d):
    # Same 223 late stages, different inputs and projection in stage zero.
    bank=nd.Buffer((805+128+803+384)*16*136,np.float32)
    a=bank.array
    a.fill(0)
    base=0
    def part(n):
        nonlocal base
        count=16*n*136
        dst=a[base:base+count].reshape(8,n,2,136).transpose(0,2,1,3)
        base+=count
        return dst
    def common(dst,key):
        for start,v in [(0,w[key+'.weight']),(16,d.signs[2048])]:
            tmp=np.zeros(16*136,'f')
            tmp[:2048]=v
            dst[:,:,start:start+16]=tmp.reshape(16,136)
    def rows(dst,v):
        assert v.dtype==np.uint16 and v.shape[-1]==272
        dst.view('u2')[:]=v.reshape(8,2,-1,272)
    z=part(805)
    common(z,'attn_norm')
    q=w['attn_q.weight'].reshape(8,512,272)
    k=w['attn_k.weight'].reshape(2,256,272)
    v=w['attn_v.weight'].reshape(2,256,272)
    for j in range(8):
        for half in range(2):
            r=z[j,half].view('u2')
            r[32:288]=q[j,:256]
            r[288:416]=q[j,256+128*half:384+128*half]
            r[416:672]=k[j//4]
            r[672:800]=v[j//4,128*half:128*(half+1)]
    params=np.zeros((16,680),'f')
    params[:,:256]=w['attn_q_norm.weight']
    params[:,256:512]=w['attn_k_norm.weight']
    params[:,512:544]=FREQUENCIES
    params[:,544:672]=d.signs[2048].reshape(16,128)
    z[:,:,800:]=params.reshape(8,2,5,136)
    rows(part(128),w['attn_output.weight'])
    z=part(803)
    common(z,'post_attention_norm')
    signs=np.zeros((16,408),'f')
    signs[:,:384]=d.signs[6144].reshape(16,384)
    z[:,:,32:35]=signs.reshape(8,2,3,136)
    rows(z[:,:,35::2],w['ffn_gate.weight'])
    rows(z[:,:,36::2],w['ffn_up.weight'])
    z=part(384)
    for j,v in enumerate(np.split(w['ffn_down.weight'],3,axis=1)):
        rows(z[:,:,128*j:128*j+128],v)
    assert base==len(a)
    bank.to_device()
    return bank

class Attention:
    def __init__(self,io,variant):
        self.io=io
        self.program=program(root/(variant+'att64'))
        self.tiers={c:self.program.entry(root/f'att{c}.bin') for c in (64,256,1024)}
        self.buffers={}
        self.output=nd.Buffer(3*16*128,np.float32)

    def step(self,h,w,cache):
        pos=len(cache)
        assert pos<1024
        cap=next(c for c in self.tiers if c>=pos)
        if cap not in self.buffers:
            self.buffers[cap]=nd.Buffer(cap*3*16*136,np.float32)
            self.buffers[cap].array.fill(0)
            self.buffers[cap].to_device()
        buf=self.buffers[cap]
        if pos:
            kv=np.stack(cache).transpose(1,0,2)
            f=np.zeros((2,2,pos,408),'f')
            f[:,:,:,:256]=kv[:,None,:,:256]
            f[:,:,:,256:384]=kv[:,:,256:].reshape(2,pos,2,128).transpose(0,2,1,3)
            view=buf.array.reshape(2,4,cap,3,2,136)
            view[:,:,:pos]=f.reshape(2,2,pos,3,136).transpose(0,2,3,1,4)[:,None]
            buf.to_device()
        self.io.array[:2048]=h
        self.io.array[2048:2050]=pos,3*cap
        self.io.to_device(0,17*136)
        self.tiers[cap](w,self.io,buf,self.output)
        y=self.output.from_device().reshape(8,3,2,128)[::4]
        cache.append(np.concatenate([y[:,:2,0].reshape(2,256),y[:,2].reshape(2,256)],axis=1))
        return self.io.from_device(4*6656,2048).copy()

class Decoder(Model):
    def __init__(self,path,m,t,off,*,wide=False):
        variant='wide' if wide else ''
        self.depth=m['qwen35.block_count']
        assert self.depth==24 and m['qwen35.attention.head_count']==8 and m['qwen35.attention.head_count_kv']==2
        self.d=Edges(m)
        self.d.bind(path,t,off)
        self.weights={}
        self.stream=Stream.__new__(Stream)
        self.stream.program=program(root/(variant+'rec'))
        self.stream.io=nd.Buffer(5*6656,np.float32)
        self.stream.io.array.fill(0)
        self.stream.inputs=nd.Buffer(137*16*136,np.float32)
        self.stream.inputs.array.fill(0)
        self.stream.output=nd.Buffer(131*16*128,np.float32)
        self.att=Attention(self.stream.io,variant)
        self.banks=[]
        for i in range(self.depth):
            prefix=f'blk.{i}.'
            w={k[len(prefix):]:tensor(path,off,desc) for k,desc in t.items() if k.startswith(prefix)}
            assert all(prefix+k in self.d.rotated for k,v in w.items() if v.dtype==np.uint16)
            self.banks.append((attention_bank if i%4==3 else pack)(w,self.d))
            del w
        self.elapsed=Counter()
        self.reset()

    def step(self,token,predict):
        d=self.d
        j,row=divmod(token,15520)
        h=d.rotate(d.embed(d.embedding[j//2,row,j%2]),True)
        for i,(_,cache) in enumerate(self.layers):
            att=i%4==3
            t=time.perf_counter()
            h=(self.att if att else self.stream).step(h,self.banks[i],cache)
            self.elapsed['attention' if att else 'recurrent']+=time.perf_counter()-t
        self.position+=1
        if predict:
            t=time.perf_counter()
            y=d.select(d.score(h))
            self.elapsed['head']+=time.perf_counter()-t
            return y
