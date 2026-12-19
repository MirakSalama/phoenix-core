"""SigLIP2 256-patch grid on 16/20 XDNA tiles. NumPy moves rows and packs DMA.
All linear algebra, normalization, activations, residuals and softmax are device ops.
"""
from device import H,M,base,nd,mem,verify,bf,clock,np,json,sys,os,Path,power
import traceback,hashlib

class Vision:
    def __init__(self,width):
        assert width in [16,20]
        self.n=width//4
        tag='sixteen' if width==16 else 'twenty'
        self.program=nd.Program(H/(tag+'.xclbin'),H/(tag+'.bin'))
        self.a=nd.Buffer(self.n*144*1024,np.int32)
        self.b=nd.Buffer(self.n*144*256,np.int32)
        self.p=self.a.array.reshape(self.n,144,1024)
        self.calls=0
        ck=base.BF16Checkpoint(M/'model.safetensors')
        self.w={k.removeprefix('model.vision_tower.vision_model.').removeprefix('model.multi_modal_projector.'):ck.load(k)
                for k in ck.header if k.startswith(('model.vision_tower.','model.multi_modal_projector.'))}
        assert len(self.w)==203

    def execute(self):
        self.a.to_device()
        self.program(self.a,self.b)
        self.calls+=1
        return self.b.from_device().view(bf).reshape(self.n,144,4,128)

    def simple(self,op,x,other=None):
        assert x.size%512==0
        u=x.reshape(-1,512)
        y=np.empty_like(u,dtype=bf)
        for i in range(0,len(u),self.n*144):
            v=u[i:i+self.n*144]
            self.p[:,:,0]=0
            pk=self.p.reshape(-1,1024)[:len(v)]
            pk[:,0]=op
            pk.view(bf)[:,16:528]=v
            if other is not None: pk.view(bf)[:,528:1040]=other.reshape(-1,512)[i:i+len(v)]
            y[i:i+len(v)]=self.execute().reshape(-1,512)[:len(v)]
        return y.reshape(x.shape)

    def mat(self,a,b,bias=None):
        # Batched [heads, rows, depth] x [heads, depth, features].
        old=a.shape
        if a.ndim==2:a,b=a[None],b[None]
        g,m,k=a.shape
        n=b.shape[-1]
        assert b.shape==(g,k,n) and m%16==n%32==0
        steps=(k+23)//24
        if steps*24!=k:
            a=np.pad(a,((0,0),(0,0),(0,steps*24-k)))
            b=np.pad(b,((0,0),(0,steps*24-k),(0,0)))
        aa=a.reshape(g,m//16,4,4,steps,3,8).transpose(0,1,4,2,5,3,6).reshape(g,m//16,steps,384)
        bb=b.reshape(g,steps,3,8,n//32,8,4).transpose(0,4,1,2,5,3,6).reshape(g,n//32,steps,768)
        count=g*(m//16)*(n//32)
        per=144//steps
        assert per>0
        span=self.n*per
        # Reuse the same start/end flags and inactive padding on every call.
        self.p[:,:,:4]=0
        pk=self.p[:,:per*steps].reshape(self.n,per,steps,1024)
        pk[:,:,:,0]=1
        pk[:,:,0,1]=1
        pk[:,:,-1,2]=1
        payload=pk.view(bf)
        offs=payload[:,:,-1,1168:1296]
        if bias is None:offs.fill(0)
        else:bias=bias.reshape(n//32,8,4)
        result=np.empty((count,4,8,4,4),dtype=bf)
        indices=np.arange(count+span)
        for i in range(0,count,span):
            idx=indices[i:i+span].reshape(self.n,per)%count
            h=idx//((m//16)*(n//32))
            r=idx//(n//32)%(m//16)
            c=idx%(n//32)
            payload[:,:,:,16:400]=aa[h,r]
            payload[:,:,:,400:1168]=bb[h,c]
            if bias is not None:offs.reshape(self.n,per,8,4,4)[:]=bias[c][:,:,:,None,:]
            z=self.execute()[:,steps-1:per*steps:steps]
            valid=min(span,count-i)
            result[i:i+valid]=z.reshape(span,4,8,4,4)[:valid]
        y=result.reshape(g,m//16,n//32,4,8,4,4).transpose(0,1,3,5,2,4,6).reshape(*old[:-1],n)
        return y

    def linear(self,x,k):return self.mat(x,self.w[k+'.weight'].T,self.w[k+'.bias'])

    def ln(self,x,k):
        n,d=x.shape
        assert d in (768,3072)
        chunks=d//768
        steps=3*chunks
        per=144//steps
        span=per*self.n
        gamma,beta=[self.w[k+'.'+t].reshape(chunks*2,384) for t in ('weight','bias')]
        self.p[:,:,:4]=0
        pk=self.p.reshape(self.n,per,steps,1024)
        pk[:,:,:chunks,0]=2
        pk[:,:,0,1]=1
        pk[:,:,chunks-1,2]=1
        pk[:,:,:chunks,3]=int(chunks==4)
        pk[:,:,chunks:,0]=3
        payload=pk.view(bf)
        payload[:,:,chunks:,400:784]=gamma
        payload[:,:,chunks:,784:1168]=beta
        out=np.empty_like(x)
        for i in range(0,n,span):
            batch=x[(np.arange(span)+i)%n]
            payload[:,:,:chunks,16:784]=batch.reshape(self.n,per,chunks,768)
            payload[:,:,chunks:,16:400]=batch.reshape(self.n,per,chunks*2,384)
            out[i:i+span]=self.execute().reshape(self.n,per,steps,4,128)[:,:,chunks:,:,:96].reshape(span,d)[:min(span,n-i)]
        return out

    def patches(self,rgb):
        assert rgb.shape==(256,256,3) and rgb.dtype==np.uint8
        x=rgb.reshape(16,16,16,16,3).transpose(0,2,1,3,4).reshape(256,768)
        x=self.linear(self.simple(6,x),'embeddings.patch_embedding')
        return self.simple(5,x,self.w['embeddings.position_embedding.weight'])

    def block(self,x,index):
        p='encoder.layers.'+str(index)+'.'
        a=self.ln(x,p+'layer_norm1')
        q,k,v=[self.linear(a,p+'self_attn.'+name+'_proj').reshape(256,12,64).transpose(1,0,2) for name in 'qkv']
        scores=self.mat(q,k.transpose(0,2,1))
        probs=self.simple(4,scores)
        u=self.mat(probs,v).transpose(1,0,2).reshape(256,768)
        x=self.simple(5,self.linear(u,p+'self_attn.out_proj'),x)
        a=self.linear(self.ln(x,p+'layer_norm2'),p+'mlp.fc1')
        return self.simple(5,self.linear(self.simple(7,a),p+'mlp.fc2'),x)

    def project(self,x):
        x=x.reshape(8,2,8,2,768).transpose(0,2,1,3,4).reshape(64,3072)
        x=self.linear(self.ln(x,'layer_norm'),'linear_1')
        return self.linear(self.simple(7,x),'linear_2')

def store(dest,key,v):
    raw=v.view(np.uint16)
    np.save(dest/(key+'.npy'),raw,allow_pickle=False)
    return hashlib.sha256(raw.tobytes()).hexdigest()

def run(dest,t,stage,names):
    assert __debug__ and power.current_mode()=='performance'
    nd.require_phoenix()
    start=clock()
    net=Vision(t)
    stats=dict(load_s=clock()-start,tiles=t,pid=os.getpid(),rows={})
    cols=list(range(5)) if t==20 else [1,2,3,4]
    verify(dest,'start',cols)
    for name in names:
        rgb=np.load(H/'fixtures'/(name+'-rgb.npy'),allow_pickle=False)
        basecalls=net.calls
        start=clock()
        x=net.patches(rgb)
        if stage=='block':
            store(dest,'patch',x)
            store(dest,'block',net.block(x,0))
            y=net.project(np.load(H/'fixtures/encoded.npy',allow_pickle=False).view(bf))
        else:
            assert stage=='full'
            for i in range(12):x=net.block(x,i)
            y=net.project(net.ln(x,'post_layernorm'))
        elapsed=clock()-start
        row=dict(image_s=elapsed,calls=net.calls-basecalls,sha=store(dest,name,y),**mem())
        stats['rows'][name]=row
        print(name,row,flush=True)
    verify(dest,'end',cols)
    (dest/'vision.json').write_text(json.dumps(stats,indent=2))
    nd.finish()

if __name__=='__main__':
    try:run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4:])
    except BaseException:
        traceback.print_exc()
        nd.finish(1)
