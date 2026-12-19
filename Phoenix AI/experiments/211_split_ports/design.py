from pathlib import Path
import sys,hashlib,shutil
import numpy as np
import aie.iron as iron
from aie.iron import Buffer,CompileTime,In,Out,ObjectFifo,Program,Runtime,TaskGroup,Worker
from aie.iron.device import Tile,NPU1
from aie.iron.kernel import ExternalFunction
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern
from aie.utils import config
H=Path(__file__).resolve().parent
iron.set_current_device(NPU1())
name=sys.argv[1]
def arr(n):return np.ndarray[(n,),np.dtype[np.int32]]
X,Y=arr(1024),arr(8)
N,M=257*2048,257*16
def upper(src,forward,results,state,copy,fn):
 a=src.acquire(1)
 b=forward.acquire(1)
 copy(a,b)
 copy(a,state)
 forward.release(1)
 src.release(1)
 for _ in range_(128):
  a=src.acquire(1)
  r=results.acquire(1)
  fn(a,state,r,0)
  results.release(1)
  src.release(1)
  a=src.acquire(1)
  b=forward.acquire(1)
  copy(a,b)
  forward.release(1)
  src.release(1)
def lower(src,results,dst,state,fn):
 a=src.acquire(1)
 for i in range_(1024):state[i]=a[i]
 src.release(1)
 z=dst.acquire(1)
 for i in range_(8):z[i]=state[3]
 dst.release(1)
 for _ in range_(128):
  r=results.acquire(1)
  z=dst.acquire(1)
  for i in range_(8):z[i]=r[i]
  dst.release(1)
  results.release(1)
  a=src.acquire(1)
  z=dst.acquire(1)
  fn(a,state,z,1)
  src.release(1)
  dst.release(1)
@iron.jit
def design(src:In,dst:Out,*,tag:CompileTime[str],split:CompileTime[int]):
 def kernel(key,types):
  return ExternalFunction(key,source_file=str(H/(key+'.cc')),arg_types=types,include_dirs=[config.cxx_header_path(),str(H)],compile_flags=['-O2'])
 copy=kernel('relay',[X,X])
 fn=kernel('calc',[X,X,Y,np.int32])
 workers=[];inputs=[];outputs=[]
 for c in range(4):
  # Physical 1,3 receive and 2,4 return. Adjacent columns minimize lateral distance.
  left=c-c%2 if split else c
  right=left+1 if split else c
  im,om=Tile(left,1),Tile(right,1)
  x=ObjectFifo(arr(2048),name=f'x{c}',depth=2)
  y=ObjectFifo(arr(16),name=f'y{c}',depth=2)
  inputs.append(x.prod(tile=Tile(left,0)))
  outputs.append(y.cons(tile=Tile(right,0)))
  parts=x.cons(tile=im).split([0,1024],tile=im,obj_types=[X,X],names=[f'a{c}0',f'a{c}1'])
  sinks=y.prod(tile=om).join([0,8],tile=om,obj_types=[Y,Y],names=[f'z{c}0',f'z{c}1'])
  for j in range(2):
   k=c*2+j
   f=ObjectFifo(X,name=f'f{k}',depth=2)
   r=ObjectFifo(Y,name=f'r{k}',depth=2)
   workers.append(Worker(upper,[parts[j].cons(),f.prod(),r.prod(),Buffer(X),copy,fn],tile=Tile(c,4+j),stack_size=2048))
   workers.append(Worker(lower,[f.cons(),r.cons(),sinks[j].prod(),Buffer(X),fn],tile=Tile(c,2+j),stack_size=2048))
 def seq(a,b,ps,cs):
  g=TaskGroup()
  for c in range(4):
   def tap(s):return TensorAccessPattern((4*s,),s*c,[1,1,1,s],[0,0,0,1])
   cs[c].drain(b,tap=tap(M),group=g,wait=True)
   ps[c].fill(a,tap=tap(N),group=g)
  g.finish()
 return Program(iron.get_current_device(),Runtime(seq,[arr(4*N),arr(4*M),inputs,outputs]),workers=workers).resolve_program()
tag='ports211'+name+hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__),H/'calc.cc',H/'relay.cc'])).hexdigest()[:10]
files=design.specialize(tag=tag,split=int(name=='split')).compilable.compile()
for src,ext in zip(files,['.xclbin','.bin']):shutil.copyfile(src,H/(name+ext))
print(name,files,flush=True)
