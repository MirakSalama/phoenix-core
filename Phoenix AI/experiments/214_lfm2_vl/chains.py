"""Experiment 214. Four workers per column. Only return the four result slices."""
from pathlib import Path
import os, json, hashlib, numpy as np
import aie.iron as iron
from aie.iron import Buffer, CompileTime, In, Out, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.device import Tile, NPU1, NPU1Col2
from aie.iron.kernel import ExternalFunction
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern
from aie.utils import config
here=Path(__file__).resolve().parent
assert Path(os.environ['NPU_CACHE_HOME'])==here.parents[2]/'cache-npu-experiments'/here.name
import sys,shutil,subprocess
mode=sys.argv[1]
assert mode in ('wide8','eight','sixteen','twenty')
iron.set_current_device(NPU1Col2() if mode in ('wide8','eight') else NPU1())
lanes={'wide8':2,'eight':2,'sixteen':4,'twenty':5}[mode]
height=4
packet=np.ndarray[(1024,),np.dtype[np.int32]]
host=np.ndarray[(lanes*147456,),np.dtype[np.int32]]
compact=mode!='wide8'
outwords=256 if compact else 1024
last_packet=np.ndarray[(outwords,),np.dtype[np.int32]]
outlen=outwords*144
result=np.ndarray[(lanes*outlen,),np.dtype[np.int32]]
math=here/'math.cc'
tag='vl214_'+hashlib.sha256(math.read_bytes()+Path(__file__).read_bytes()).hexdigest()[:12]

def marker(slot,number):
    def run(src,dst,buf,state,fn):
        for tick in range_(144):
            a=src.acquire(1)
            b=dst.acquire(1)
            for i in range_(1024):
                buf[i]=a[i]
                b[i]=a[i]
            src.release(1)
            fn(buf,state,number)
            for i in range_(64):b[768+slot*64+i]=buf[i]
            dst.release(1)
    def finish(src,dst,buf,state,fn):
        for tick in range_(144):
            a=src.acquire(1)
            b=dst.acquire(1)
            for i in range_(1024):buf[i]=a[i]
            for i in range_(192):b[i]=a[768+i]
            src.release(1)
            fn(buf,state,number)
            for i in range_(64):b[192+i]=buf[i]
            dst.release(1)
    return finish if compact and slot==3 else run

def part(name,columns,shift):
    @iron.jit(tag=tag+name)
    def design(src:In,dst:Out,*,tag:CompileTime[str]):
        workers=[]; inputs=[]; outputs=[]
        fn=ExternalFunction('bench',source_file=str(math),arg_types=[packet,packet,np.int32],include_dirs=[config.cxx_header_path(),str(math.parent)],compile_flags=['-Oz','-fno-unroll-loops'])
        for col in columns:
            x=col-shift
            port=max(1,col)-shift if lanes==5 else x
            incoming=ObjectFifo(packet,name=f'in{col}',depth=2)
            inputs.append(incoming.prod(tile=Tile(port,0)))
            if lanes==5 and col==0:
                incoming=incoming.cons().forward(tile=Tile(1,1),depth=2,name='west')
            for j in range(height):
                outgoing=ObjectFifo(last_packet if j==3 else packet,name=f'c{col}r{j}',depth=2)
                workers.append(Worker(marker(j,4*col+j),[incoming.cons(),outgoing.prod(),Buffer(packet),Buffer(packet),fn],tile=Tile(x,2+j),stack_size=6144))
                incoming=outgoing
            if lanes==5 and col==0:
                outgoing=outgoing.cons().forward(tile=Tile(1,1),depth=2,name='east')
            outputs.append(outgoing.cons(tile=Tile(port,0)))
        def sequence(a,b,ps,cs):
            g=TaskGroup()
            for idx,col in enumerate(columns):
                tap=TensorAccessPattern((lanes*147456,),147456*col,[1,1,1,147456],[0,0,0,1])
                back=TensorAccessPattern((lanes*outlen,),outlen*col,[1,1,1,outlen],[0,0,0,1])
                cs[idx].drain(b,tap=back,group=g,wait=True)
                ps[idx].fill(a,tap=tap,group=g)
            g.finish()
        return Program(iron.get_current_device(),Runtime(sequence,[host,result,inputs,outputs]),workers=workers).resolve_program()
    obj,cmd=design.specialize(tag=tag+name).compilable.compile()
    print(name,Path(obj).parent,flush=True)
    if lanes!=5:
        shutil.copyfile(obj,here/(name+'.xclbin'))
        shutil.copyfile(cmd,here/(name+'.bin'))
    return str(Path(obj).parent)

if __name__=='__main__':
    paths={}
    parts=[('left',[0,1],0),('right',[2,3,4],2)] if lanes==5 else [(mode,list(range(lanes)),0)]
    for name,columns,base in parts:
        paths[name]=part(name,columns,base)
        (here/(mode+'-sections.json')).write_text(json.dumps(paths,indent=2))
    if lanes==5:
        subprocess.run([sys.executable,'-B',here/'link20.py'],check=True)





