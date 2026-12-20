# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Adapt 221 to full projection rows and fused vector operations."""
import sys,shutil
from aie.iron import CompileTime
from pathlib import Path
import aie.iron as iron
from aie.iron import Buffer, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1,Tile
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern
from aie.utils import config
import numpy as np


from pathlib import Path
here=Path(__file__).resolve().parent
width=5120
rw=720
size=8640
chunks=size//rw
source=here/f'p{width}.cc'
def tap(total,start,n):
    return TensorAccessPattern((total,),start,[1,1,1,n],[0,0,0,1])

@iron.jit
def combined(data:In,header:In,result:Out,*,rows:CompileTime[int]):
    row=np.ndarray[(rw,),np.dtype[np.uint16]]
    buf=np.ndarray[(((size+31)//32)*32+2048,),np.dtype[np.uint16]]
    block=np.ndarray[(16,),np.dtype[np.float32]]
    control=np.ndarray[(2,),np.dtype[np.int32]]
    op=ExternalFunction('dispatch',source_file=str(source),
        arg_types=[row,buf,block,control,np.int32,np.int32],
        include_dirs=[config.cxx_header_path(),str(here),str(here.parent/'kernels/x8')])
    inputs=[ObjectFifo(np.ndarray[(2*rw,),np.dtype[np.uint16]],depth=2,name=f'input{k}') for k in range(8)]
    outputs=[ObjectFifo(np.ndarray[(32,),np.dtype[np.float32]],depth=2,name=f'scores{k}') for k in range(8)]
    def core(inp,out,x,ctl,dummy,scratch,fn,mode):
        for j in range_(9):
            packet=inp.acquire(1)
            fn(packet,x,scratch,ctl,mode,j)
            inp.release(1)
        for _ in range_(ctl[0]):
            y=out.acquire(1)
            for j in range_(16):
                packet=inp.acquire(1)
                fn(packet,x,y,ctl,1,j)
                inp.release(1)
            out.release(1)
        for _ in range_(ctl[1]):
            for j in range_(chunks):
                packet=inp.acquire(1)
                fn(packet,x,scratch,ctl,4,j)
                inp.release(1)
            for j in range_(64):
                y=out.acquire(1)
                fn(dummy,x,y,ctl,5,j)
                out.release(1)
    workers=[]
    for k in range(8):
        mem=Tile(k//2,1)
        ins=inputs[k].cons(tile=mem).split([0,rw],tile=mem,obj_types=[row,row],names=[f'wi{k}a',f'wi{k}b'])
        outs=outputs[k].prod(tile=mem).join([0,16],tile=mem,obj_types=[block,block],names=[f'yo{k}a',f'yo{k}b'])
        for i in range(2):
            j=k*2+i
            workers.append(Worker(core,[ins[i].cons(),outs[i].prod(),Buffer(buf,name=f'x{j}'),
                Buffer(control,name=f'ctl{j}'),Buffer(row,name=f'dummy{j}'),Buffer(block,name=f'scratch{j}'),op,2+i],
                tile=Tile(j//4,2+j%4),dynamic_objfifo_lowering=True))

    if rows==0:
        def sequence(w,x,y,sources,sinks):
            transaction=TaskGroup()
            for k in range(8):
                for _ in range(2):sources[k].fill(x,tap=tap(9*rw,0,9*rw),group=transaction)
                sources[k].fill(w,tap=tap(16*size,2*k*size,2*size),group=transaction)
                sinks[k].drain(y,tap=tap(16384,2048*k,2048),wait=True,group=transaction)
            transaction.finish()
        rt=Runtime(sequence,[np.ndarray[(16*size,),np.dtype[np.uint16]],np.ndarray[(9*rw,),np.dtype[np.uint16]],
            np.ndarray[(16384,),np.dtype[np.float32]],[inputs[k].prod(tile=Tile(k//2,0)) for k in range(8)],
            [outputs[k].cons(tile=Tile(k//2,0)) for k in range(8)]])
    else:
        def sequence(w,x,y,sources,sinks):
            transaction=TaskGroup()
            for k in range(8):
                for _ in range(2):sources[k].fill(x,tap=tap(9*rw,0,9*rw),group=transaction)
                sources[k].fill(w,tap=tap(rows*rw,k*(rows//8)*rw,(rows//8)*rw),group=transaction)
                scatter=TensorAccessPattern((rows,),k*(rows//8),[1,rows//256,2,16],[0,32,1,2])
                sinks[k].drain(y,tap=scatter,wait=True,group=transaction)
            transaction.finish()
        rt=Runtime(sequence,[np.ndarray[(rows*rw,),np.dtype[np.uint16]],np.ndarray[(9*rw,),np.dtype[np.uint16]],
            np.ndarray[(rows,),np.dtype[np.float32]],[inputs[k].prod(tile=Tile(k//2,0)) for k in range(8)],
            [outputs[k].cons(tile=Tile(k//2,0)) for k in range(8)]])
    return Program(iron.get_current_device(),rt,workers=workers).resolve_program()

iron.set_current_device(NPU1())
for n in [0, 16384, 1024, 2560, 5120, 6144, 10240, 12288, 17408]:
    binary,cmd=combined.specialize(rows=n).compilable.compile()
    if not n:shutil.copy2(binary,here/f'p{width}.xclbin')
    shutil.copy2(cmd,here/f'p{width}-{n}.bin')
    print(width,n,flush=True)
