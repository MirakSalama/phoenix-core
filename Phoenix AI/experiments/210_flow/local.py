"""Local compute slope. Same trained first packet per stream, minimal boundary traffic."""
from pathlib import Path
import sys,os,json,traceback,time,statistics
H=Path(__file__).resolve().parent
root=H.parent/'210_local_control'
model=sys.argv[1]
if len(sys.argv)==2:
 import subprocess as sp
 sys.path.insert(0,str(H.parent/'207_phoenix_core'))
 import core
 with core.performance():
  for m in ['lfm','yolo']:
   r=sp.run([core.p.PYTHON,'-B',__file__,m,'device'],stdout=sp.PIPE,stderr=sp.STDOUT,timeout=35,creationflags=sp.CREATE_NO_WINDOW)
   print(m,r.returncode,r.stdout.decode()[-400:])
 sys.exit()
sys.argv[1:]=[model,'resident']
import worker as w
import numpy as np
nd=w.nd
def run():
 w.dest.mkdir(parents=True,exist_ok=True)
 nd.require_phoenix()
 program=nd.Program(root/(model+'2.xclbin'),root/(model+'2.bin'))
 w.verify('start')
 text=model=='lfm'
 n=256 if text else 400
 h=1 if text else 2
 src=w.sample()[0,:,:h+1].copy()
 src[:,0,:4]=[0x65432132,0x45218923,1,777]
 a=nd.Buffer(src.size,np.int32)
 b=nd.Buffer(8*(h+1)*(8 if text else 384),np.int32)
 reference=np.load(H/'runs'/model/'single/result.npy').reshape(-1,8,n,2 if text else 1536)[0,:,0]
 measures=[]
 for i in range(10):
  pair={}
  for factor in ([1,n+1] if i%2 else [n+1,1]):
   src[:,0,5]=factor
   a.write(src.ravel())
   start=time.perf_counter_ns()
   program(a,b)
   pair[factor]=(time.perf_counter_ns()-start)/1e6
   out=b.from_device().reshape(8,h+1,-1)[:,-1]
   if text:
    assert (out[:,1]==factor-1).all()
    out=out[:,::4].copy().view('f')
   else:out=out.copy().view('i1')
   assert np.array_equal(out,reference)
  measures.append(pair)
 median=statistics.median(x[n+1]-x[1] for x in measures[1:])*(16 if text else 1)
 w.verify('end')
 (w.dest/'local.json').write_text(json.dumps(dict(ms=median,paired=measures),indent=1))
 print(model,round(median,3),flush=True)
 nd.finish()
try:run()
except BaseException:traceback.print_exc();nd.finish(1)

