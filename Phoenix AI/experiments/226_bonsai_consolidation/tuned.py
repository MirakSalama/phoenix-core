"""226. Keep 225's ternary matrix orders. Fuse work around recurring state."""
from pathlib import Path
from collections import Counter
from time import perf_counter as clock
from large import Family,Device,nd,np,here,old,program,commands,root as prior
root=Path(__file__).resolve().parent

class Tuned(Device):
    def __init__(self,k,q,kv,v):
        nd.require_phoenix()
        assert (k,q,kv,v) in ((2560,16,4,32),(4096,16,4,32),(5120,24,4,48))
        self.calls,self.timings=Counter(),Counter()
        self.k,self.v,self.rw=k,v,k//128*18
        self.heads=np.repeat(np.arange(kv),q//kv)
        self.vector=program(here/'vector')
        self.attention=program(old/'attention')
        self.state=program(root/f'd{k}')
        self.src=nd.Buffer(8*4096,np.float32)
        self.dst=nd.Buffer(8*1280,np.float32)
        self.control=self.src.array.reshape(8,4096)[:,:16]
        self.data=self.src.array.reshape(8,4096)[:,16:]
        self.states={}
        self.spare=nd.Buffer(v*129*128,np.float32)
        self.pending_norm=self.pending_rotation=None
        self.g=g=v//16
        self.dyn=nd.Buffer(2048*(k//256+4*(2+g)+g),np.float32)
        self.dyn.array.fill(0)
        self.banks={}

    def prepare_groups(self):
        self.vectors={g:self.vector.entry(commands/f'vector-{g}.bin') for g in (2,3,4,5,6,8)}
        self.inputs=nd.Buffer(8*8*4096,np.float32)
        self.outputs=nd.Buffer(8*8*1280,np.float32)
        p=nd.Program(root/f'p{self.k}.xclbin',root/f'p{self.k}-0.bin')
        self.elementwise=p
        self.matrix={int(f.stem.split('-')[1]):p.entry(f) for f in prior.glob(f'p{self.k}-*.bin')}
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

    def bind(self,w):
        g=self.g
        tail=2+4*(2+g)
        bank=nd.Buffer((tail+2*g*self.k//128)*2048,np.float32)
        bank.array.fill(0)
        lanes=bank.array.reshape(8,-1,2,128).transpose(0,2,1,3)
        lanes[:,:,0]=w['ssm_norm.weight']
        lanes[:,:,1,:g]=w['ssm_dt.bias'].reshape(g,8,2).transpose(1,2,0)
        lanes[:,:,1,g:2*g]=w['ssm_a'].reshape(g,8,2).transpose(1,2,0)
        kernel=w['ssm_conv1d.weight'].reshape(g+2,8,2,4,128)
        lanes[:,:,2:tail]=kernel.transpose(1,2,0,3,4).reshape(8,2,-1,128)
        for i,name in enumerate(('ssm_alpha.weight','ssm_beta.weight')):
            rows=w[name].reshape(g,8,2,-1,128).transpose(1,2,0,3,4)
            n=g*self.k//128
            lanes[:,:,tail+i*n:tail+(i+1)*n]=rows.reshape(8,2,n,128)
        bank.to_device()
        self.banks[id(w['ssm_norm.weight'])]=bank

    def recurrence(self,w,cache,x,qkv,z):
        history,state=cache
        g=self.g
        start=clock()
        lanes=self.dyn.array.reshape(8,-1,2,128).transpose(0,2,1,3)
        n=self.k//256
        lanes[:,:,:n,:].view('u2')[:]=x.reshape(n,256)
        for j,a in enumerate((*history,qkv)):
            lanes[:,:,n+j:n+4*(g+2):4]=a.reshape(g+2,8,2,128).transpose(1,2,0,3)
        lanes[:,:,-g:]=z.reshape(g,8,2,128).transpose(1,2,0,3)
        self.dyn.to_device()
        key=id(state)
        if key not in self.states:
            b=nd.Buffer(self.spare.count,np.float32)
            b.array.reshape(8,g,129,2,128)[:,:,:128]=state[:self.v].reshape(g,8,2,128,128).transpose(1,0,3,2,4)
            b.to_device()
            self.states[key]=b
        src,dst=self.states[key],self.spare
        self.state(self.dyn,self.banks[id(w['ssm_norm.weight'])],src,dst)
        self.states[key],self.spare=dst,src
        history.append(qkv)
        self.calls['pipeline']+=1
        for i in range(8*g):dst.from_device((i*129+128)*256,256)
        y=dst.array.reshape(8,g,129,2,128)[:,:,128].view('u2')[:,:,:,:128].transpose(1,0,2,3).flatten()
        self.timings['pipeline']+=clock()-start
        return y

    def flush_one(self,state):
        a=self.states[id(state)].from_device().reshape(8,self.g,129,2,128)
        state[:self.v]=a[:,:,:128].transpose(1,0,3,2,4).reshape(self.v,128,128)

    def rotary(self,heads,gamma,pos):
        if len(heads)!=16:return super().rotary(heads,gamma,pos)
        # Reuse op10's independent heads without the extra eight padded queries.
        self.data[:,:512]=heads.reshape(8,512)
        self.data[:,768:1024]=gamma
        from device import FREQUENCIES
        self.data[:,1024:1056]=FREQUENCIES
        self.control[:,2]=pos
        return self.run(10,2,self.control.view('i4')[0,2])[:,:512].reshape(16,256).copy()

    def attend(self,query,gate,cache):
        if len(query)!=16:return super().attend(query,gate,cache)
        packed=np.empty((16,256),'u2')
        for h in (0,8):
            self.data[:,:256]=query[h:h+8]
            self.data[:,256:512]=gate[h:h+8]
            self.data[:,512:770]=0
            self.data[:,768]=-1e30
            for start in range(0,len(cache),6):
                chunk=cache[start:start+6]
                final=start+len(chunk)==len(cache)
                for j,kv in enumerate(chunk):
                    self.data[:,784+512*j:784+512*(j+1)]=kv[self.heads[h:h+8]]
                result=self.run(11,len(chunk),int(final))
                if final:packed[h:h+8]=result.view('u2')[:,:256]
                else:self.data[:,512:770]=result[:,:258]
        return packed.flatten()

class Engine(Family):
    def __init__(self,path,m,t,off,d):
        super().__init__(path,m,t,off,d)
        for i,(w,cache) in enumerate(self.layers):
            if isinstance(cache,list):continue
            for key in ('ssm_alpha','ssm_beta'):
                assert f'blk.{i}.{key}.weight' not in d.rotated
            d.bind(w)
    def flush(self):
        for _,cache in self.layers:
            if not isinstance(cache,list):self.d.flush_one(cache[1])

    def step(self,token,predict):
        d=self.d
        h=d.rotate(d.embed(self.weights['token_embd.weight'][token]),True)
        for index,(w,cache) in enumerate(self.layers):
            x=d.norm(h,w['attn_norm.weight'])
            rotated=d.rotate(x)
            def project(name):
                key=name+'.weight'
                return d.project(w[key],rotated if f'blk.{index}.{key}' in d.rotated else x)
            def residual(key,values):
                assert f'blk.{index}.{key}' in d.rotated
                return d.residual(h,w[key],d.rotate(values))
            if index%4==3:
                q=project('attn_q').reshape(-1,2,256)
                key=project('attn_k').reshape(-1,256)
                value=project('attn_v').reshape(-1,256)
                query=d.rotary(q[:,0],w['attn_q_norm.weight'],self.position)
                key=d.rotary(key,w['attn_k_norm.weight'],self.position)
                cache.append(np.concatenate((key,value),axis=1))
                z=d.attend(query,q[:,1],cache)
                h=residual('attn_output.weight',z)
            else:
                history,state=cache
                qkv=project('attn_qkv')
                z=project('attn_gate')
                y=d.recurrence(w,cache,x,qkv,z)
                if d.grouped:
                    # Only the output weights expect adjacent repeats of each key head.
                    y=y.reshape(-1,16,128).transpose(1,0,2).flatten()
                h=residual('ssm_out.weight',y)
            x=d.norm(h,w['post_attention_norm.weight'])
            rotated=d.rotate(x)
            h=residual('ffn_down.weight',d.feed(project('ffn_gate'),project('ffn_up')))
        self.position+=1
        if predict:
            x=d.norm(h,self.weights['output_norm.weight'])
            if 'output.weight' in d.rotated:x=d.rotate(x)
            return d.select(d.project(self.weights['output.weight'],x))
