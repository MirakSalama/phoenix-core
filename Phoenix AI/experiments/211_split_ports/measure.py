from pathlib import Path
import sys,os,json,time,hashlib,traceback,ctypes,struct
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'210_flow'))
layout,folder=sys.argv[1:3]
dest=Path(folder)
sys.argv[1:]=['lfm','paired']
import worker as w
import numpy as np
nd=w.nd
w.dest=dest
def run():
 nd.require_phoenix()
 assert w.power.current_mode()=='performance'
 original=layout=='original'
 root=E/'210_flow' if original else H
 name='lfm2' if original else layout
 routes=[]
 if not original:
  d=(H/(layout+'.bin')).read_bytes()
  assert len(d)==1152
  for k in range(4):
   for offset,size,kind in [(0,4112,'out'),(148,526336,'in')]:
    j=16+268*k+offset
    assert d[j]==1 and struct.unpack_from('<I',d,j+16)[0]==size
    col=struct.unpack_from('<I',d,j+8)[0]>>25
    assert col==(k if layout=='shared' else 2*(k//2)+int(kind=='out'))
    routes.append([kind,col+1,size])
 raw=w.sample()
 start=time.perf_counter_ns()
 data=raw if original else raw.reshape(16,4,2,257,1024).transpose(0,1,3,2,4).copy()
 pack=(time.perf_counter_ns()-start)/1e6
 header=data[:,:,0] if original else data[:,:,0,:,:]
 header[...,:3]=[0x65432132,0x45218923,1]
 header[...,4]=0
 program=nd.Program(root/(name+'.xclbin'),root/(name+'.bin'))
 a=nd.Buffer(raw[0].size,np.int32)
 b=nd.Buffer(8*257*8,np.int32)
 output=np.empty((16,b.count),'i4')
 w.verify('start')
 ref=np.load(E/'210_flow/runs/lfm/single/result.npy')
 rows=[]
 for i in range(12):
  mode=(1 if i%2==0 else 3)
  header[...,2]=mode
  tags=np.arange(128,dtype='i4').reshape(16,8)+1000*(i+1)
  header[...,3]=tags.reshape(header.shape[:-1])
  device=0
  t=time.perf_counter_ns()
  for j,block in enumerate(data):
   a.array[:]=block.ravel()
   a.to_device()
   t0=time.perf_counter_ns()
   program(a,b)
   device+=time.perf_counter_ns()-t0
   output[j]=b.from_device()
  end=time.perf_counter_ns()
  y=output.reshape(16,8,257,8) if original else output.reshape(16,4,257,2,8).transpose(0,1,3,2,4).reshape(16,8,257,8)
  assert (y[:,:,0]==tags[:,:,None]).all(),'stale headers'
  r=y[:,:,1:].reshape(16,8,256,2,4)
  if mode==1:
   assert (r[...,1]==np.arange(256)[:,None]).all() and (r[...,2]==tags[:,:,None,None]).all() and (r[...,3]==[0,1]).all()
   val=r[...,0].copy().view('f').ravel()
   assert val.tobytes()==ref.tobytes(),np.count_nonzero(val!=ref)
  else:
   assert (r[...,0]==(raw[:,:,1:,::512]^tags[:,:,None,None])).all(),'marker'
  rows.append(dict(mode=mode,ms=(end-t)/1e6,xrt=device/1e6))
 w.verify('end')
 info=(ctypes.c_size_t*10)();info[0]=ctypes.sizeof(info)
 assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(info),info[0])
 (dest/'result.json').write_text(json.dumps(dict(layout=layout,routes=routes,inputs=data.nbytes,outputs=output.nbytes,sha=hashlib.sha256(ref.tobytes()).hexdigest(),pack_ms=pack,peak_mib=info[1]/2**20,rows=rows),indent=1))
 nd.finish()
try:
 if not __debug__:raise RuntimeError('Checks required')
 run()
except BaseException:traceback.print_exc();nd.finish(1)
