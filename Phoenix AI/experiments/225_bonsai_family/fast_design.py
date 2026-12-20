# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
from pathlib import Path
import shutil
import numpy as np
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern as Tap
from aie.iron import Buffer,In,Out,ObjectFifo,Runtime,TaskGroup,Worker,Program
from aie.iron.device import NPU1,Tile
from aie.iron.controlflow import range_
from aie.iron.kernel import ExternalFunction
from aie.utils import config

variant='fast'
here=Path(__file__).resolve().parent
e=here.parent
src=here/(variant+'.cc')
def arr(n):return np.ndarray[(n,),np.dtype[np.float32]]
packet=arr(144)
row=arr(128)
mem=arr(6656)
ctl=np.ndarray[(4,),np.dtype[np.int32]]
parts=(590,128,803,384)
W=sum(parts)*16*144
I=5*6912
S=137*16*144
O=S
def lin(n,start,length):return Tap((n,),start,[1,1,1,length],[0,0,0,1])
def core(inp,out,m,c,dummy,tmp,fn):
    for i in range_(616):
        x=inp.acquire(1)
        fn(x,tmp,m,c,0,i)
        inp.release(1)
    for i in range_(3):
        y=out.acquire(1)
        fn(dummy,y,m,c,1,i)
        out.release(1)
    for i in range_(128):
        x=inp.acquire(1)
        y=out.acquire(1)
        fn(x,y,m,c,2,i)
        inp.release(1)
        out.release(1)
    y=out.acquire(1)
    fn(dummy,y,m,c,3,0)
    out.release(1)
    for _ in range_(3):
        for i in range_(c[1]):
            x=inp.acquire(1)
            fn(x,tmp,m,c,4,i)
            inp.release(1)
        for i in range_(c[2]):
            y=out.acquire(1)
            fn(dummy,y,m,c,5,i)
            out.release(1)

@iron.jit
def design(weights:In,io:Out,states:In,updated:Out):
    fn=ExternalFunction('layer',source_file=str(src),arg_types=[packet,row,mem,ctl,np.int32,np.int32],
        include_dirs=[config.cxx_header_path(),str(e/'kernels/x8')],
        compile_flags=['-Oz','-mllvm','-enable-pipeliner=false','-fno-unroll-loops'])
    ins=[ObjectFifo(arr(288),depth=2,name=f'in{k}') for k in range(8)]
    outs=[ObjectFifo(arr(256),depth=2,name=f'out{k}') for k in range(8)]
    workers=[]
    for k in range(8):
        tile=Tile(k//2,1)
        a=ins[k].cons(tile=tile).split([0,144],tile=tile,obj_types=[packet,packet],names=[f'a{k}',f'b{k}'])
        b=outs[k].prod(tile=tile).join([0,128],tile=tile,obj_types=[row,row],names=[f'c{k}',f'd{k}'])
        for j in range(2):
            t=2*k+j
            args=[a[j].cons(),b[j].prod(),Buffer(mem),Buffer(ctl,initial_value=np.array([t,0,0,0],'i4')),Buffer(packet),Buffer(row),fn]
            workers.append(Worker(core,args,tile=Tile(t//4,2+t%4),dynamic_objfifo_lowering=True,stack_size=2048))
    def sequence(w,x,s,y,prods,cons):
        base=0
        for stage,num in enumerate(parts):
            g=TaskGroup()
            for k in range(8):
                broadcast=lin(I,stage*6912,(47 if stage==3 else 17)*144)
                prods[k].fill(x,tap=broadcast,group=g)
                prods[k].fill(x,tap=broadcast,group=g)
                prods[k].fill(w,tap=lin(W,base+k*num*288,num*288),group=g)
                if stage==0:
                    prods[k].fill(s,tap=lin(S,k*137*288,137*288),group=g)
                    cons[k].drain(y,tap=Tap((O,),(k*137+6)*288,[1,131,2,128],[0,288,144,1]),group=g,wait=True)
                blocks=3 if stage==2 else 1
                scatter=Tap((I,),(stage+1)*6912+k*blocks*256,[1,blocks,2,128],[0,128,128*blocks,1])
                cons[k].drain(x,tap=scatter,group=g,wait=True)
            g.finish()
            base+=num*16*144
    rt=Runtime(sequence,[arr(W),arr(I),arr(S),arr(O),[ins[k].prod(tile=Tile(k//2,0)) for k in range(8)],
                         [outs[k].cons(tile=Tile(k//2,0)) for k in range(8)]])
    return Program(iron.get_current_device(),rt,workers=workers).resolve_program()

iron.set_current_device(NPU1())
binary,cmd=design.specialize().compilable.compile()
shutil.copy2(binary,here/(variant+'.xclbin'))
shutil.copy2(cmd,here/(variant+'.bin'))
