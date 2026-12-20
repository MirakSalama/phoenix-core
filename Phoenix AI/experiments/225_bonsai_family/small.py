"""225 shared recurrent, attention and vocabulary projections for Bonsai 2B."""
from decoder import Decoder, Edges, attention_bank, Counter, tensor, pack, here
from rolling import Rolling,program,nd,np,root,bank225,convert
class Scores(Edges):
    def __init__(self,m):
        self.calls,self.timings=Counter(),Counter()
        self.k,self.v=2048,16
        self.configure(m)
        self.vector=program(here/'vector')
        self.src=nd.Buffer(8*4096,np.float32)
        self.dst=nd.Buffer(8*1280,np.float32)
        self.control=self.src.array.reshape(8,4096)[:,:16]
        self.data=self.src.array.reshape(8,4096)[:,16:]
        self.head=program(root/'head')
        self.input=nd.Buffer(17*144,np.float32)
        self.input.array.fill(0)
        self.results=nd.Buffer(123*16*128,np.float32)

    def bind(self,path,t,off):
        assert 'output.weight' not in t and 'output.weight' in self.rotated
        dims,kind,base=t['token_embd.weight']
        assert dims==(2048,248320) and kind==143
        self.table=nd.Buffer(15552*16*144,np.float32)
        a=self.table.array.reshape(8,15552,2,144)
        a[:,:32].fill(0)
        for start,v in ((0,tensor(path,off,t['output_norm.weight'])),(16,self.signs[2048])):
            temp=np.zeros(16*136,'f')
            temp[:2048]=v
            a[:,start:start+16,:,:136]=temp.reshape(1,16,1,136)
        self.embedding=a[:,32:].view('u2')
        for j in range(8):
            rows=tensor(path,off,((2048,31040),kind,base+j*31040*16*28))
            convert(self.embedding[j],rows.reshape(2,15520,272).transpose(1,0,2).copy())
        self.table.to_device()
        self.original=np.memmap(path,mode='r',dtype='u1',offset=off+base,shape=(248320,16,28))

    def embed(self,row):
        # Pull only the original embedding row for 219's exact inverse rotation.
        from ternary import pack_into
        delta=(row.ctypes.data-self.embedding.ctypes.data)//576
        pair,within=divmod(delta,15552*2)
        token=(pair*2+within%2)*15520+within//2
        raw=np.empty(272,'u2')
        pack_into(self.original[token],raw)
        return super().embed(raw)

class Attention225:
    def __init__(self,io):
        self.io=io
        self.program=program(root/'att64')
        self.tiers={c:self.program.entry(root/f'att{c}.bin') for c in (64,256,1024)}
        self.buffers={}
        self.output=nd.Buffer(3*16*128,np.float32)
    def step(self,h,w,cache):
        pos=len(cache)
        assert pos<1024
        cap=next(c for c in self.tiers if c>=pos)
        if cap not in self.buffers:
            self.buffers[cap]=nd.Buffer(cap*3*16*144,np.float32)
            self.buffers[cap].array.fill(0)
            self.buffers[cap].to_device()
        buf=self.buffers[cap]
        if pos:
            kv=np.stack(cache).transpose(1,0,2)
            f=np.zeros((2,2,pos,408),'f')
            f[:,:,:,:256]=kv[:,None,:,:256]
            f[:,:,:,256:384]=kv[:,:,256:].reshape(2,pos,2,128).transpose(0,2,1,3)
            view=buf.array.reshape(2,4,cap,3,2,144)
            view[:,:,:pos,:,:,:136]=f.reshape(2,2,pos,3,136).transpose(0,2,3,1,4)[:,None]
            buf.to_device()
        self.io.array[:2048]=h
        self.io.array[2048:2050]=pos,3*cap
        self.io.to_device(0,17*144)
        self.tiers[cap](w,self.io,buf,self.output)
        y=self.output.from_device().reshape(8,3,2,128)[::4]
        cache.append(np.concatenate([y[:,:2,0].reshape(2,256),y[:,2].reshape(2,256)],axis=1))
        return self.io.from_device(4*6912,2048).copy()

class Small(Decoder):
    def __init__(self,path,m,t,off):
        nd.require_phoenix()
        self.depth=m['qwen35.block_count']
        assert self.depth==24
        self.d=Scores(m)
        self.d.bind(path,t,off)
        self.weights={}
        self.stream=Rolling('fast',True)
        self.att=Attention225(self.stream.io)
        self.banks=[]
        for i in range(self.depth):
            prefix=f'blk.{i}.'
            w={k[len(prefix):]:tensor(path,off,desc) for k,desc in t.items() if k.startswith(prefix)}
            assert all(prefix+k in self.d.rotated for k,v in w.items() if v.dtype==np.uint16)
            att=i%4==3
            self.banks.append(bank225((attention_bank if att else pack)(w,self.d),att))
        self.elapsed=Counter()
        self.reset()
    def reset(self):
        self.stream.clear()
        super().reset()
    def flush(self):
        for _,cache in self.layers:
            if not isinstance(cache,list):self.stream.flush(cache[1])
