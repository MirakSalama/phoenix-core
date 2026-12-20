"""Device buffers and immutable lane layout for the 16-head PTQ1_0 layer."""
from ternary import nd,np
from pathlib import Path
root=Path(__file__).resolve().parent
PARTS=(590,128,803,384)
def pack(w,d):
    assert (d.k,d.block,d.v)==(2048,512,16)
    bank=nd.Buffer(sum(PARTS)*16*136,np.float32)
    a=bank.array
    a.fill(0)
    base=0
    def part(n):
        nonlocal base
        count=16*n*136
        # Pair consecutive heads on each stream and alternate their packets.
        dst=a[base:base+count].reshape(8,n,2,136).transpose(0,2,1,3)
        base+=count
        return dst
    def common(dst,key):
        for start,v in [(0,w[key+'.weight']),(16,d.signs[2048])]:
            tmp=np.zeros(16*136,'f')
            tmp[:2048]=v
            dst[:,:,start:start+16]=tmp.reshape(16,136)
    def fill(dst,v):
        tmp=np.zeros((16,dst.shape[2]*136),'f')
        tmp[:,:v.size//16]=v.reshape(16,-1)
        dst[:]=tmp.reshape(dst.shape)
    def rows(dst,v):
        assert v.dtype==np.uint16 and v.shape[-1]==272
        dst.view('u2')[:]=v.reshape(8,2,-1,272)
    z=part(590)
    common(z,'attn_norm')
    for j,v in enumerate([*np.split(w['attn_qkv.weight'],3),w['attn_gate.weight']]):
        rows(z[:,:,32+128*j:160+128*j],v)
    for off,key in ((544,'ssm_alpha'),(560,'ssm_beta')):
        fill(z[:,:,off:off+16],w[key+'.weight'])
    aux=np.zeros((16,14*136),'f')
    aux[:,:1536]=w['ssm_conv1d.weight'].reshape(3,16,128,4).transpose(1,0,2,3).reshape(16,-1)
    aux[:,1536:1664]=w['ssm_norm.weight']
    aux[:,1664:1792]=d.signs[2048].reshape(16,128)
    aux[:,1792]=w['ssm_dt.bias'].reshape(16)
    aux[:,1793]=w['ssm_a'].reshape(16)
    fill(z[:,:,576:],aux)
    rows(part(128),w['ssm_out.weight'])
    z=part(803)
    common(z,'post_attention_norm')
    fill(z[:,:,32:35],d.signs[6144])
    rows(z[:,:,35::2],w['ffn_gate.weight'])
    rows(z[:,:,36::2],w['ffn_up.weight'])
    z=part(384)
    for j,v in enumerate(np.split(w['ffn_down.weight'],3,axis=1)):
        rows(z[:,:,128*j:128*j+128],v)
    assert base==len(a)
    bank.to_device()
    return bank

class Stream:
    def __init__(self):
        self.program=nd.Program(root/'layer.xclbin',root/'layer.bin')
        self.io=nd.Buffer(5*6656,np.float32)
        self.io.array.fill(0)
        self.inputs=nd.Buffer(137*16*136,np.float32)
        self.inputs.array.fill(0)
        self.output=nd.Buffer(131*16*128,np.float32)

    def step(self,h,bank,cache):
        history,state=cache
        self.io.array[:2048]=h
        self.io.to_device(0,6656)
        a=self.inputs.array.reshape(8,137,2,136)
        raw=np.zeros((16,9*136),'f')
        for i,v in enumerate(history):
            raw[:,384*i:384*(i+1)]=v.reshape(3,16,128).transpose(1,0,2).reshape(16,384)
        a[:,:9]=raw.reshape(8,2,9,136).transpose(0,2,1,3)
        a[:,9:,:,:128]=state[:16].reshape(8,2,128,128).transpose(0,2,1,3)
        self.inputs.to_device()
        self.program(bank,self.io,self.inputs,self.output)
        y=self.output.from_device().reshape(8,131,2,128)
        history.append(y[:,:3].transpose(1,0,2,3).flatten())
        state[:16]=y[:,3:].transpose(0,2,1,3).reshape(16,128,128)
        return self.io.from_device(4*6656,2048).copy()
