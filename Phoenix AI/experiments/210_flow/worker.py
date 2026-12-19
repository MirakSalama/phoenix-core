"""Identical input packets across schedules. Host only packs and checks output."""
from pathlib import Path
import json,sys,os,hashlib,ctypes,time,importlib,traceback,re
H=Path(__file__).resolve().parent
E=H.parent
sys.path[:0]=[str(E),str(E/'209_intelligence')]
from registry import TEXT,V
import numpy as np,npu_direct as nd
power=importlib.import_module('019_npu_power_modes')
model,arm=sys.argv[1:3]
dest=H/'runs'/model/arm
text=model=='lfm'
clock=time.perf_counter_ns
def verify(phase):
 report=power.xrt('examine','--report','aie-partitions')
 (dest/(phase+'.log')).write_text(report)
 assert 'Columns: [1, 2, 3, 4]' in report and str(os.getpid()) in report and power.current_mode()=='performance'
def sample():
 if text:
  with TEXT.open('rb') as f:
   length=int.from_bytes(f.read(8),'little')
   meta=json.loads(f.read(length))['model.embed_tokens.weight']
  assert meta['dtype']=='BF16' and meta['shape']==[65536,1024]
  table=np.memmap(TEXT,mode='r',offset=8+length+meta['data_offsets'][0],shape=(16,8,256,1024),dtype='i4')
  hidden=np.load(E/'209_intelligence/runs/lfm8/hidden.npy')
  data=np.zeros((16,8,257,1024),'i4')
  data[:,:,0,16:528]=hidden.view('i4')
  data[:,:,1:]=table
  return data
 im=np.load(V/'yolo-bus.npy')
 x=np.lib.stride_tricks.sliding_window_view(np.pad(im,((1,1),(1,1),(0,0))),(3,3),axis=(0,1))[::2,::2]
 data=np.zeros((1,8,402,256),'i4')
 d=data[0].view('i1')
 d[:,2:].reshape(8,400,32,32)[:,:,:,:27]=x.transpose(0,1,3,4,2).reshape(8,400,32,27)
 with np.load(V/'yolo.npz') as w:
  data[0,:,0,16:64]=w['b_0']
  d[:,0,256:512]=w['lut_0']
  kernel=np.zeros((48,32),'i1')
  kernel[:,:27]=w['w_0'].reshape(48,27)
  d[:,0,512:]=kernel.ravel()[:512]
  d[:,1]=kernel.ravel()[512:]
 return data
def reference():
 # Import only the established 208 engine, without its harness.
 original=(V/'device.py').read_text()
 ns={'H':V,'tiles':20,'model':'yolo','np':np,'nd':nd,'T':144}
 exec(original[original.index('class Engine:'):original.index('def run():')],ns)
 engine=ns['Engine']()
 report=power.xrt('examine','--report','aie-partitions')
 assert 'Columns: [0, 1, 2, 3, 4]' in report and str(os.getpid()) in report
 (dest/'start.log').write_text(report)
 layer=json.loads((V/'yolo.json').read_text())['layers'][0]
 with np.load(V/'yolo.npz') as w:
  for key in ['w','lut','b']:layer[key]=w[layer[key][1:]]
 graph={'layers':[layer],'outputs':[layer['out']]}
 im=np.load(V/'yolo-bus.npy')
 times=[]
 for i in range(8):
  start=clock()
  out=engine.forward(graph,im)[0]
  times.append((clock()-start)/1e6)
 assert power.current_mode()=='performance'
 np.save(dest/'result.npy',out)
 (dest/'times.json').write_text(json.dumps(times))
 nd.finish()
def run():
 nd.require_phoenix()
 assert power.current_mode()=='performance'
 if arm=='original':reference()
 data=sample()
 depth=1 if arm=='single' else 2
 name=model+str(depth)
 pr=nd.Program(H/(name+'.xclbin'),H/(name+'.bin'))
 a=nd.Buffer(data[0].size,np.int32)
 b=nd.Buffer(8*(257*8 if text else 402*384),np.int32)
 verify('start')
 header=1 if text else 2
 output=np.empty((len(data),b.count),'i4')
 rows=[]
 def trial(mode,tick):
  data[:,:,0,:3]=[0x65432132,0x45218923,mode]
  data[:,:,0,3]=np.arange(8*len(data)).reshape(-1,8)+1000*tick
  device=0
  t=clock()
  for j,x in enumerate(data):
   a.array[:]=x.ravel()
   a.to_device()
   t0=clock()
   pr(a,b)
   device+=clock()-t0
   output[j]=b.from_device()
  dt=clock()-t
  o=output.reshape(len(data),8,data.shape[2],-1)
  tags=data[:,:,0,3,None,None]
  assert (o[:,:,:header]==tags).all()
  if mode==3:
   assert (o[:,:,header:,0]==(data[:,:,header:,0]^tags[...,0])).all()
   return dict(ms=dt/1e6,xrt=device/1e6)
  if text:
   r=o[:,:,1:].reshape(16,8,256,2,4)
   assert (r[...,1]==np.arange(256)[:,None]).all() and (r[...,2]==tags).all() and (r[...,3]==[0,1]).all()
   result=r[...,0].copy().view('f').ravel()
   assert np.isfinite(result).all() and result.std()>0
  else:result=o[:,:,2:].copy().view('i1').reshape(320,320,48)
  sha=hashlib.sha256(result.tobytes()).hexdigest()
  if not rows:np.save(dest/'result.npy',result)
  return dict(ms=dt/1e6,xrt=device/1e6,sha=sha)
 modes={'single':[1],'paired':[1,2]}[arm]
 for i in range(10):
  for mode in (modes[::-1] if i%2 else modes):
   rows.append(dict(mode=mode,index=i,**trial(mode,i*10+mode)))
  rows.append(dict(mode=3,index=i,**trial(3,i*10+3)))
 verify('end')
 info=(ctypes.c_size_t*10)();info[0]=ctypes.sizeof(info)
 assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(info),info[0])
 (dest/'results.json').write_text(json.dumps(dict(rows=rows,peak_mib=info[1]/2**20,submissions=len(data),scheduled=data.nbytes+output.nbytes),indent=2))
 nd.finish()
if __name__=='__main__':
 try:run()
 except BaseException:traceback.print_exc();nd.finish(1)

