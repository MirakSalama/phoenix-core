from pathlib import Path
import sys,shutil
import aie.iron as iron
from aie.iron import Buffer,In,Out,ObjectFifo,Runtime,TaskGroup,Worker,Program
from aie.iron.controlflow import range_
from aie.iron.device import NPU1,Tile
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern as Tap
from aie.utils import config
import numpy as np
here=Path(__file__).resolve().parent
e=here.parent
prev=e/'225_bonsai_family'
name=sys.argv[1]
iron.set_current_device(NPU1())

def shared(width):
    # Preserve the 225 geometry and all its instruction lists. Recompile only
    # the shared tile binary using the vector butterflies validated in 224.
    src=(prev/f'p{width}.cc').read_text()
    lanes=(e/'224_bonsai_full/lanes.inc').read_text().replace('h<16','h<16 && h<block').replace('h<512','h<block')
    fn='''[[gnu::noinline]] static void transform(float *x,int n,int block){
'''+lanes+'}\n'
    a=src.index('extern "C" void bonsai_vector')
    src=src[:a]+fn+src[a:]
    for h,b in [('block','block'),('count','count')]:
        a=src.index('        for(int h=1;h<'+h+';')
        z=src.index('            float t=y[i]*src[3];',a)
        src=src[:a]+'        transform(y,count,'+b+');\n        for(int i=0;i<count;i++) {\n'+src[z:]
    (here/f'p{width}.cc').write_text(src)
    design=(prev/f'{width}_design.py').read_text()
    design=design[:design.index('for n in [')]+'for n in [0]:\n'+design[design.index('    binary,cmd=combined.specialize'):]
    exec(compile(design,str(here/f'{width}_design.py'),'exec'),globals())
if name not in ('p2560','p4096','p5120','d2560','d4096','d5120'):
    raise ValueError('Expected a production Bonsai program')
if name.startswith('p'):
    shared(int(name[1:]))
    sys.exit(0)
width=int(name[1:])
g={2560:2,4096:2,5120:3}[width]
dyn=width//256+4*(2+g)+g
conv=4*(2+g)
ab=2*g*width//128
static=2+conv+ab
src=here/(name+'.cc')
code=(prev/'fast.cc').read_text()
code=code[code.index('#include "x8_math.h"'):code.index('// See build.py')]
src.write_text(code+f'\nconstexpr int K={width}, GROUPS={g};\n'+(here/'delta.inc').read_text())
def arr(n):return np.ndarray[(n,),np.dtype[np.float32]]
def core(inp,out,m,dummy,op):
    for i in range_(dyn+2):
        a=inp.acquire(1)
        op(a,dummy,m,0,i)
        inp.release(1)
    for i in range_(conv):
        a=inp.acquire(1)
        op(a,dummy,m,1,i)
        inp.release(1)
    for i in range_(ab):
        a=inp.acquire(1)
        op(a,dummy,m,2,i)
        inp.release(1)
    for j in range_(g):
        for i in range_(128):
            a=inp.acquire(1)
            b=out.acquire(1)
            op(a,b,m,3,j*128+i)
            inp.release(1)
            out.release(1)
        b=out.acquire(1)
        op(dummy,b,m,4,j)
        out.release(1)

@iron.jit
def design(data:In,weights:In,states:In,updated:Out):
    ins=[ObjectFifo(arr(256),depth=2,name=f'in{k}') for k in range(8)]
    outs=[ObjectFifo(arr(256),depth=2,name=f'out{k}') for k in range(8)]
    fn=ExternalFunction('pipeline',source_file=str(src),
        arg_types=[arr(128),arr(128),arr(7168),np.int32,np.int32],
        include_dirs=[config.cxx_header_path(),str(e/'kernels/x8')])
    workers=[]
    for k in range(8):
        tile=Tile(k//2,1)
        a=ins[k].cons(tile=tile).split([0,128],tile=tile,obj_types=[arr(128)]*2,names=[f'a{k}',f'b{k}'])
        b=outs[k].prod(tile=tile).join([0,128],tile=tile,obj_types=[arr(128)]*2,names=[f'c{k}',f'd{k}'])
        for j in range(2):
            args=[a[j].cons(),b[j].prod(),Buffer(arr(7168)),Buffer(arr(128)),fn]
            workers.append(Worker(core,args,tile=Tile(k//2,2+2*(k%2)+j),dynamic_objfifo_lowering=True,stack_size=2048))
    total=8*g*129*256
    def seq(x,w,s,y,tx,rx):
        group=TaskGroup()
        for k in range(8):
            for buf,n in [(x,dyn),(w,static)]:
                tx[k].fill(buf,tap=Tap((n*2048,),k*n*256,[1,1,1,n*256],[0,0,0,1]),group=group)
            off=k*g*129*256
            for j in range(g):
                tx[k].fill(s,tap=Tap((total,),off+j*129*256,[1,1,1,128*256],[0,0,0,1]),group=group)
            rx[k].drain(y,tap=Tap((total,),off,[1,1,1,g*129*256],[0,0,0,1]),group=group,wait=True)
        group.finish()
    rt=Runtime(seq,[arr(2048*dyn),arr(2048*static),arr(total),arr(total),
                    [ins[k].prod(tile=Tile(k//2,0)) for k in range(8)],
                    [outs[k].cons(tile=Tile(k//2,0)) for k in range(8)]])
    return Program(iron.get_current_device(),rt,workers=workers).resolve_program()
binary,cmd=design.specialize().compilable.compile()
shutil.copy2(binary,here/(name+'.xclbin'))
shutil.copy2(cmd,here/(name+'.bin'))
