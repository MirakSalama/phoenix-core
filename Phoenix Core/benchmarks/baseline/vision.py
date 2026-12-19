"""Frozen YOLO engine from Experiment 208. Keep archived programs and their hashes intact."""
from pathlib import Path
import numpy as np
import npu_direct as nd
H=Path(__file__).resolve().parents[3]/"Phoenix AI/experiments/208_vision_calibration"
model="yolo"
T=144
class Engine:
 def __init__(self,tiles):
  tag='twenty' if tiles==20 else 'sixteen'
  self.n=tiles//4
  self.prog=nd.Program(H/(tag+'.xclbin'),H/(tag+'.bin'))
  self.a,self.b=[nd.Buffer(self.n*T*1024,np.int32) for _ in range(2)]
  self.p=self.a.array.reshape(self.n,T,1024)
  self.bytes=self.p.view(np.int8)
  self.calls=0
 def send(self):
  self.a.to_device()
  self.prog(self.a,self.b)
  self.calls+=1
  return self.b.from_device().view('i1').reshape(self.n,T,4096)[:,:,3072:].reshape(self.n,T,4,256)
 def conv(self,x,l):
  h,w,c=x.shape
  W=l['w'].reshape(len(l['w']),-1)
  assert W.shape[1]==c
  y=len(W);r=(w*h+31)//32;n=(y+31)//32;k=(c+39)//40
  assert k<=T
  a=np.zeros((r,32,k*40),'i1')
  a.reshape(-1,k*40)[:w*h,:c]=x.reshape(-1,c)
  a=a.reshape(r,8,4,k,5,8).transpose(0,3,1,4,2,5).copy().reshape(r,k,1280)
  b=np.zeros((n,32,k*40),'i1')
  b.reshape(-1,k*40)[:y,:c]=W
  b=b.reshape(n,4,8,k,5,8).transpose(0,3,1,4,5,2).copy().reshape(n,k,1280)
  bias=np.zeros((n,32),'i4')
  bias.ravel()[:y]=l['b']
  out=np.empty((r*n,32,32),'i1')
  per=T//k
  p=self.p
  p.fill(0)
  p[:,:,3:6]=[round(l['scale']*2**30),l.get('z',0),l.get('offset',0)]
  self.bytes[:,:,192:448]=l['lut']
  col=np.repeat(np.arange(self.n),per)
  ix=np.tile(np.arange(per)*k,self.n)
  for start in range(0,r*n,len(ix)):
   ids=np.arange(start,min(r*n,start+len(ix)))
   u,v=col[:len(ids)],ix[:len(ids)]
   idx=(u[:,None],v[:,None]+np.arange(k))
   p[:,:,:3]=0
   p[idx+(0,)]=1
   p[u,v,1]=1
   p[u,v+k-1,2]=1
   p[u,v+k-1,16:48]=bias[ids%n]
   self.bytes[idx+(slice(448,1728),)]=a[ids//n]
   self.bytes[idx+(slice(1728,3008),)]=b[ids%n]
   out[ids]=self.send()[u,v+k-1].reshape(-1,32,32)
  return out.reshape(r,n,32,32).transpose(0,2,1,3).reshape(r*32,n*32)[:w*h,:y].reshape(h,w,y)
 def simple(self,mode,x,shape,l=None,other=None,lut=None):
  width={2:96,3:96,4:1024,5:1024,6:128}[mode]
  length=int(np.prod(shape))
  x=x.reshape(length,-1)
  step=self.n*T*width
  out=np.empty(length,'i1')
  self.p.fill(0)
  p=self.p.reshape(-1,1024)
  raw=p.view('i1')
  if mode==2:
   c=shape[-1]
   p[:,3:6]=[round(l['scale']*2**30),l['z'],l['offset']]
  if mode==4:p[:,6:8]=np.rint(np.array(l['ratios'])*65536)
  if mode==5:raw[:,192:448]=lut
  for i in range(0,length,step):
   count=min(step,length-i)
   m=(count+width-1)//width
   p[:,0]=0;p[:m,0]=mode
   def put(dst,data):
    data=data.reshape(-1)
    size=dst.shape[1]
    whole,left=divmod(len(data),size)
    dst[:whole]=data[:whole*size].reshape(whole,size)
    if left:dst[whole,:left]=data[-left:]
   offset=64 if mode==3 else 448
   put(raw[:,offset:offset+width*x.shape[1]],x[i:i+count])
   if mode==2:
    j=np.arange(i,i+count)%c
    put(p[:,16:112],l['b'][j])
    put(raw[:,1600:2464],l['w'][j])
   if mode==4:put(raw[:,1728:2752],other.reshape(-1)[i:i+count])
   out[i:i+count]=self.send().reshape(-1,4,256)[:m,:,:width//4].flatten()[:count]
  return out.reshape(shape)
 def forward(self,graph,x):
  values={0:x,'172':x}
  def rescale(v,r):
   return v if r==1 else self.simple(5,v,v.shape,lut=graph['maps'][r])
  for layer in graph['layers']:
   op=layer['op'];ins=[values[i] for i in layer['inputs']]
   x=ins[0]
   if op in ('dw','conv','MaxPool'):
    k=5 if op=='MaxPool' else layer['w'].shape[1]
    step=layer.get('step',1)
    if k>1:
     pad=k//2
     left=0 if model=='mobile' and step==2 else pad
     t=np.pad(x,((left,pad),(left,pad),(0,0)),constant_values=layer.get('pad',-128 if op=='MaxPool' else 0))
     windows=np.lib.stride_tricks.sliding_window_view(t,(k,k),axis=(0,1))[::step,::step]
     if op=='conv':x=windows.transpose(0,1,3,4,2).reshape(*windows.shape[:2],-1)
    if op=='conv':v=self.conv(x,layer)
    elif op=='dw':v=self.simple(2,windows,windows.shape[:3],layer)
    else:v=rescale(self.simple(3,windows,x.shape),layer['ratios'][0])
   elif op=='mean':
    assert x.shape[:2]==(4,4)
    v=self.simple(6,x.transpose(2,0,1),(1,1,x.shape[2]))
   elif op=='Add':v=self.simple(4,x,x.shape,layer,ins[1])
   elif op=='Concat':v=np.concatenate([rescale(z,r) for z,r in zip(ins,layer['ratios'])],axis=2)
   elif op=='Slice':v=x[:,:,layer['lo']:layer['hi']]
   elif op=='Resize':v=x.repeat(2,axis=0).repeat(2,axis=1)
   else:raise ValueError(op)
   values[layer['out']]=v
  return [values[j] for j in graph['outputs']]
 def decode(self,graph,raw):
  p=self.p.reshape(-1,1024)
  buf=p.view('i1')
  p.fill(0)
  p[:,16:272]=graph['exp']
  if model=='mobile':
   p[0,0]=8
   buf[0,1088:2089]=raw[0].flatten()
   return self.send()[0,0].flatten()[:1001].view('u1')
  results=[]
  buf[:,1088:1344]=graph['sigmoid'].view('i1')
  for stride,v in zip((8,16,32),raw):
   h,w,c=v.shape
   assert h==w and h*stride==640 and c==144
   for j in range(0,h*w,len(p)*8):
    data=v.reshape(-1,c)[j:j+len(p)*8]
    n=len(data)
    assert n%8==0
    m=n//8
    p[:,0]=0;p[:m,0]=7;p[:m,1]=stride
    buf[:m,1344:2496]=data.reshape(m,-1)
    idx=np.arange(j,j+n)
    p[:m,624:640]=(np.stack([idx%w,idx//w],axis=1)*16*stride+8*stride).reshape(m,-1)
    results.append(self.send().reshape(-1,4,256)[:m,:,:176].copy().reshape(n,88))
  return np.concatenate(results)
