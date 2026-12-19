"""Direct XRT, same trained graph and host graph execution as Phoenix Core."""
from pathlib import Path
import ctypes, importlib, json, os, re, sys, traceback, time, hashlib
here=Path(__file__).resolve().parent
v=here.parent/'208_vision_calibration'
sys.path[:0]=[str(here.parents[2]/'Phoenix Core'),str(here.parent)]
import numpy as np
import npu_direct as nd
import vision

power=importlib.import_module('019_npu_power_modes')
clock=time.perf_counter
folder=Path(sys.argv[1])
tiles=int(sys.argv[2])
compact=sys.argv[3]=='compact'
cases=sys.argv[4:]


def verify(phase):
    report=power.xrt('examine','--report','aie-partitions')
    (folder/(phase+'.log')).write_text(report)
    columns=re.findall(r'Columns:\s*\[([0-9, ]+)\]',report)
    assert len(columns)==1 and re.search(r'\|\s*'+str(os.getpid())+r'\s*\|',report)
    cols=list(map(int,columns[0].split(',')))
    assert len(cols)==tiles//4 and cols==list(range(cols[0],cols[0]+len(cols)))
    assert min(cols)>=(0 if tiles==20 else 1) and max(cols)<5
    assert power.current_mode()=='performance'
    return cols


class Candidate(vision.Engine):
    def __init__(self):
        tag={8:'eight' if compact else 'wide8',16:'sixteen',20:'twenty'}[tiles]
        self.n=tiles//4
        self.prog=nd.Program(here/(tag+'.xclbin'),here/(tag+'.bin'))
        size=self.n*vision.T*1024
        self.a=nd.Buffer(size,np.int32)
        self.b=nd.Buffer(size//4 if compact else size,np.int32)
        self.p=self.a.array.reshape(self.n,vision.T,1024)
        self.bytes=self.p.view(np.int8)
        self.calls=0
        if not compact:
            self.send=super().send

    def send(self):
        self.a.to_device()
        self.prog(self.a,self.b)
        self.calls+=1
        return self.b.from_device().view('i1').reshape(self.n,vision.T,4,256)


def run():
    assert __debug__ and tiles in (8,16,20) and power.current_mode()=='performance'
    nd.require_phoenix()
    start=clock()
    graph=json.loads((v/'yolo.json').read_text())
    with np.load(v/'yolo.npz') as arrays:
        for layer in graph['layers']:
            for k,val in layer.items():
                if isinstance(val,str) and val.startswith('@'):layer[k]=arrays[val[1:]]
    with np.load(v/'maps.npz') as maps:
        graph.update(maps={r:maps[str(r)] for r in (.5,2.)},exp=maps['yolo'],sigmoid=maps['sigmoid'])
    model=Candidate() if compact or tiles==8 else vision.Engine(tiles)
    load=clock()-start
    cols=verify('start')
    for case in cases:
        x=np.load(v/f'yolo-{case}.npy',allow_pickle=False)
        assert x.shape==(640,640,3) and x.dtype==np.int8
        model.calls=0
        start=clock()
        raw=model.forward(graph,x)
        pred=model.decode(graph,raw)
        elapsed=(clock()-start)*1000
        assert pred.shape==(8400,88)
        digest=hashlib.sha256(b''.join(a.tobytes() for a in [*raw,pred])).hexdigest()
        info=(ctypes.c_size_t*10)()
        info[0]=ctypes.sizeof(info)
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(info),info[0])
        np.save(folder/(case+'.npy'),pred,allow_pickle=False)
        row=dict(tiles=tiles,compact=compact,case=case,columns=cols,pid=os.getpid(),
                 ms=elapsed,load_s=load,calls=model.calls,sha=digest,
                 peak_mib=info[1]/2**20,working_mib=info[2]/2**20,
                 sent=model.a.array.nbytes*model.calls,returned=model.b.array.nbytes*model.calls)
        (folder/(case+'.json')).write_text(json.dumps(row,indent=1))
        print(case,elapsed,digest[:10],flush=True)
        del raw,pred
    assert cols==verify('end')
    nd.finish()

try:
    run()
except BaseException:
    traceback.print_exc()
    nd.finish(1)
