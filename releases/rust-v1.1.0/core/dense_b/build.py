"""Build instruction streams for the same 16-tile program and verify code identity."""
from pathlib import Path
import hashlib,sys,json,os,shutil
import numpy as np
import aie.iron as iron
from aie.iron import Buffer,CompileTime,In,Out,ObjectFifo,Runtime,TaskGroup,Worker,Program
from aie.iron.device import NPU1,Tile
from aie.iron.controlflow import range_
from aie.iron.kernel import ExternalFunction
from aie.helpers.taplib import TensorAccessPattern as Tap
from aie.utils import config
here=Path(__file__).resolve().parent
source=here/'decoder.cc'
dest=here.parent/'dev/core2/dense-b'
dest.mkdir(exist_ok=True,parents=True)
def arr(n):return np.ndarray[(n,),np.dtype[np.float32]]
packet=arr(128)
row=arr(16)
mem=arr(7008)
ctl=np.ndarray[(4,),np.dtype[np.int32]]
def core(inp,out,m,c,dummy,tmp,fn):
    for i in range_(49):
        x=inp.acquire(1)
        fn(x,tmp,m,c,0,i)
        inp.release(1)
    for i in range_(c[1]):
        y=out.acquire(1)
        for j in range_(c[2]):
            x=inp.acquire(1)
            fn(x,y,m,c,1,j)
            inp.release(1)
        fn(dummy,y,m,c,2,i)
        out.release(1)
def tap(size,start,n):
    return Tap((size,),start,[1,1,1,n],[0,0,0,1])
def build(name,rows,packets):
    groups=rows//256
    tier=int(name[1:]) if name.startswith(('a','p')) else 0
    per=packets*groups*256
    W=2048*tier if tier else max(256,8*per)
    I=49*128
    @iron.jit
    def design(weights:In,io:In,result:Out,*,tag:CompileTime[str]):
        fn=ExternalFunction('run',source_file=str(source),arg_types=[packet,row,mem,ctl,np.int32,np.int32],
             include_dirs=[config.cxx_header_path(),str(here.parents[1]/'Phoenix AI/experiments/kernels/x8')],
             compile_flags=['-Oz','-mllvm','-enable-pipeliner=false','-fno-unroll-loops'])
        ins=[ObjectFifo(arr(256),depth=2,name=f'in{k}') for k in range(8)]
        outs=[ObjectFifo(arr(32),depth=2,name=f'out{k}') for k in range(8)]
        workers=[]
        for k in range(8):
            tile=Tile(k//2,1)
            a=ins[k].cons(tile=tile).split([0,128],tile=tile,obj_types=[packet,packet],names=[f'a{k}',f'b{k}'])
            b=outs[k].prod(tile=tile).join([0,16],tile=tile,obj_types=[row,row],names=[f'c{k}',f'd{k}'])
            for j in range(2):
                t=2*k+j
                args=[a[j].cons(),b[j].prod(),Buffer(mem),Buffer(ctl,initial_value=np.array([t,0,0,0],'i4')),Buffer(packet),Buffer(row),fn]
                workers.append(Worker(core,args,tile=Tile(t//4,2+t%4),dynamic_objfifo_lowering=True,stack_size=2048))
        def sequence(w,x,y,prods,cons):
            g=TaskGroup()
            for k in range(8):
                for _ in range(2):prods[k].fill(x,tap=tap(I,0,I),group=g)
                if tier:
                    # One contiguous 256-float pair per token, shared by the two tiles.
                    for _ in range(2):
                        for start in range(0,tier,1024):
                            access=Tap((W,),k*256+start*2048,[1,1,min(tier,1024),256],[0,0,2048,1])
                            prods[k].fill(w,tap=access,group=g)
                elif name=='f5120_1024':
                    # units of 32-bit words. No weight packing changes.
                    assert W==2621440 and per==327680
                    for side in (0,4):
                        start=(k//2+side)*per+(k%2)*(per//2)
                        prods[k].fill(w,tap=tap(W,start,per//2),group=g)
                elif per:prods[k].fill(w,tap=tap(W,k*per,per),group=g)
                cons[k].drain(y,tap=tap(rows,k*groups*32,groups*32),group=g,wait=True)
            g.finish()
        rt=Runtime(sequence,[arr(W),arr(I),arr(rows),[ins[k].prod(tile=Tile(k//2,0)) for k in range(8)],
                         [outs[k].cons(tile=Tile(k//2,0)) for k in range(8)]])
        return Program(iron.get_current_device(),rt,workers=workers).resolve_program()
    obj,inst=design.specialize(tag='dense_b_'+tag+name).compilable.compile()
    base=Path(obj).parent/'cdo_main'
    signature=[digest(p) for p in sorted(base.glob('main_aie_cdo_*.bin'))]
    assert len(signature)==3
    if not common:
        common.extend(signature)
        shutil.copyfile(obj,dest/'layer.xclbin')
    assert signature==common,'graph mismatch'
    shutil.copyfile(inst,dest/(name+'.bin'))
    print('Built',name,flush=True)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
iron.set_current_device(NPU1())
tag=digest(source)[:10]+digest(Path(__file__))[:10]
common=[]

sys.path.insert(0,str(here.parent))
from dense_b.contract import streams,source_tag
tag=source_tag()
for name,(rows,packets) in streams().items():
    build(name,rows,packets)
manifest=dict(tag=tag,binary=digest(dest/'layer.xclbin'),signature=common,
              streams={n:digest(dest/(n+'.bin')) for n in streams()})
(dest/'streams.json').write_text(json.dumps(manifest,indent=2))

