from pathlib import Path
from ternary import program,nd,np
from stream import PARTS,Stream
from layout225 import convert
root=Path(__file__).resolve().parent

def bank225(bank,att=False):
    parts=(805,*PARTS[1:]) if att else PARTS
    first=parts[0]
    out=nd.Buffer(sum(parts)*16*144,np.float32)
    a=bank.array.reshape(-1,136)
    b=out.array.reshape(-1,144)
    b.fill(0)
    for lo,hi,rows in [(0,32,first),(800 if att else 544,first,first),(0,35,803)]:
        i=0 if rows==first else (first+128)*16
        b[i:i+16*rows].reshape(8,rows,2,144)[:,lo:hi,:,:136]=a[i:i+16*rows].reshape(8,rows,2,136)[:,lo:hi]
    for start,n,lo,hi in [(0,first,32,800 if att else 544),(first,128,0,128),(first+128,803,35,803),(first+931,384,0,384)]:
        for k in range(8):
            base=start*16+k*2*n
            s=slice(base+2*lo,base+2*hi)
            convert(b[s].view('u2'),a[s].view('u2'))
    out.to_device()
    return out

class Rolling:
    def __init__(self,key,resident):
        self.program=program(root/key)
        self.pitch=p=136 if key=='reuse' else 144
        self.stride=6656 if p==136 else 6912
        self.io=nd.Buffer(5*self.stride,np.float32)
        self.io.array.fill(0)
        self.resident=resident
        self.buffers={}
        self.history=np.empty((16,9*136),'f')
        self.history.fill(0)
    def clear(self):
        self.buffers.clear()
    def step(self,h,bank,cache):
        p=self.pitch
        history,state=cache
        key=id(state) if self.resident else 0
        fresh=key not in self.buffers
        if fresh:
            self.buffers[key]=tuple(nd.Buffer(137*16*p,np.float32) for _ in range(2))
        src,dst=self.buffers[key]
        self.io.write(h)
        a=src.array.reshape(8,137,2,p)
        for i,v in enumerate(history):
            self.history[:,384*i:384*(i+1)]=v.reshape(3,16,128).transpose(1,0,2).reshape(16,384)
        a[:,:9,:,:136]=self.history.reshape(8,2,9,136).transpose(0,2,1,3)
        if fresh or not self.resident:
            a[:,9:,:,:128]=state[:16].reshape(8,2,128,128).transpose(0,2,1,3)
            src.to_device()
        else:
            for k in range(8):src.to_device(k*137*2*p,18*p)
        self.program(bank,self.io,src,dst)
        if self.resident:
            for k in range(8):dst.from_device((k*137+6)*2*p,6*p)
            self.buffers[key]=(dst,src)
        else:
            dst.from_device()
            self.read_state(dst,state)
        y=dst.array.reshape(8,137,2,p)
        history.append(y[:,6:9,:,:128].transpose(1,0,2,3).flatten())
        return self.io.from_device(4*self.stride,2048).copy()
    def read_state(self,buf,state):
        state[:16]=buf.array.reshape(8,137,2,self.pitch)[:,9:,:,:128].transpose(0,2,1,3).reshape(16,128,128)
    def flush(self,state):
        if self.resident:
            src,_=self.buffers[id(state)]
            src.from_device()
            self.read_state(src,state)
