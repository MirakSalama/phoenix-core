from pathlib import Path
import sys,hashlib,shutil,os
import numpy as np
import aie.iron as iron
from aie.iron import Buffer,CompileTime,In,Out,ObjectFifo,Program,Runtime,TaskGroup,Worker
from aie.iron.device import Tile,NPU1
from aie.iron.kernel import ExternalFunction
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern
from aie.utils import config
H=Path(__file__).resolve().parent
model=sys.argv[1]
iron.set_current_device(NPU1())
text=model=='lfm'
width,out,headers,count=(1024,8,1,256) if text else (256,384,2,400)
def arr(n):return np.ndarray[(n,),np.dtype[np.int32]]
X,Y,S=arr(width),arr(out),arr(1024)
n,m=(headers+count)*width,count*out
def upper(src,forward,results,state,copy,fn):
 for _ in range_(count+headers):
  a=src.acquire(1)
  b=forward.acquire(1)
  copy(a,b)
  forward.release(1)
  r=results.acquire(1)
  fn(a,state,r,0)
  src.release(1)
  results.release(1)
def lower(src,results,dst,state,tmp,fn,merge):
 for _ in range_(count+headers):
  a=src.acquire(1)
  fn(a,state,tmp,1)
  src.release(1)
  r=results.acquire(1)
  z=dst.acquire(1)
  merge(r,tmp,state,z)
  results.release(1)
  dst.release(1)
m=(headers+count)*out
@iron.jit
def design(src:In,dst:Out,*,tag:CompileTime[str],depth:CompileTime[int]):
 def kernel(name,types):
  return ExternalFunction(name,source_file=str(H/(model+name+'.cc')),arg_types=types,include_dirs=[config.cxx_header_path(),str(H)],compile_flags=['-O2'])
 copy=kernel('relay',[X,X])
 fn=kernel('work',[X,S,Y,np.int32])
 merge=kernel('merge',[Y,Y,S,Y])
 workers=[];inputs=[];outputs=[]
 for k in range(8):
  c=k//2
  a=ObjectFifo(X,name=f'a{k}',depth=depth)
  b=ObjectFifo(X,name=f'b{k}',depth=depth)
  r=ObjectFifo(Y,name=f'r{k}',depth=2)
  z=ObjectFifo(Y,name=f'z{k}',depth=2)
  inputs.append(a.prod(tile=Tile(c,0)))
  outputs.append(z.cons(tile=Tile(c,0)))
  workers.append(Worker(upper,[a.cons(),b.prod(),r.prod(),Buffer(S),copy,fn],tile=Tile(c,4+k%2),stack_size=3072))
  workers.append(Worker(lower,[b.cons(),r.cons(),z.prod(),Buffer(S),Buffer(Y),fn,merge],tile=Tile(c,2+k%2),stack_size=3072))
 def seq(x,y,ps,cs):
  g=TaskGroup()
  for k in range(8):
   def tap(s):return TensorAccessPattern((8*s,),s*k,[1,1,1,s],[0,0,0,1])
   cs[k].drain(y,tap=tap(m),group=g,wait=True)
   ps[k].fill(x,tap=tap(n),group=g)
  g.finish()
 return Program(iron.get_current_device(),Runtime(seq,[arr(8*n),arr(8*m),inputs,outputs]),workers=workers).resolve_program()
for depth in [2,1]:
 name=model+str(depth)
 tag='flow210'+name+hashlib.sha256(Path(__file__).read_bytes()+(H/'flow.h').read_bytes()+(H/(model+'.cc')).read_bytes()).hexdigest()[:10]
 files=design.specialize(tag=tag,depth=depth).compilable.compile()
 for src,ext in zip(files,['.xclbin','.bin']):shutil.copyfile(src,H/(name+ext))
 print(name,'compiled',flush=True)

