# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Keep 219/220 matrix DMA and row order. Add a vector entry on the same tiles."""
import sys,shutil
from pathlib import Path
import aie.iron as iron
from aie.iron import Buffer, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1,Tile
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern
from aie.utils import config
import numpy as np

here=Path(__file__).resolve().parent
old=here.parent/'219_bonsai_ternary'
width=int(sys.argv[1])
assert width in (2048,2560,4096,5120)
rw=((width//128)*17+7)//8*8
chunks=(8192+rw-1)//rw
size=chunks*rw
source=here/f'combined{width}.cc'
# Keep the exact 219 math. Strip unused operations for the tile program store.
v=(old/'vector.cc').read_text()
v=v[:v.index('    } else if (op==13)')]+v[v.index('    } else if(op==2)'):]
v=v[:v.index('    } else if(op==6)')]+'    }\n}\n#endif\n'
source.write_text(f'#define RW {rw}\n#define SIZE {size}\n#include "../219_bonsai_ternary/ternary{width}.cc"\n#define MATRIX ternary{width}\n'+v+(here/'dispatch.h').read_text())

def tap(total,start,n):
    return TensorAccessPattern((total,),start,[1,1,1,n],[0,0,0,1])

@iron.jit
def combined(data:In,header:In,result:Out):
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
    return Program(iron.get_current_device(),rt,workers=workers).resolve_program()

iron.set_current_device(NPU1())
binary,commands=combined.specialize().compilable.compile()
shutil.copy2(binary,here/f'combined{width}.xclbin')
shutil.copy2(commands,here/f'combined{width}.bin')
