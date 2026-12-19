"""207 trained Q34 luma patch program. No full-frame or color processing."""
from time import perf_counter
import hashlib
import numpy as np
import npu_direct as nd
from registry import E


def load(tiles):
    root=E/'207_phoenix_core'
    program=nd.Program(root/'twenty.xclbin',root/'twenty.bin')
    a,b=[nd.Buffer(tiles//4*2048,np.int32) for _ in range(2)]
    buf=a.array.view('i1').reshape(tiles//4,8192)
    def run(job):
        x=np.load(job['pixels'],allow_pickle=False)
        if x.shape not in ((16,4,16,16),(80,4,16,16)) or x.dtype!=np.int8:
            raise ValueError('Expected 16 or 80 packed INT8 patches')
        out=np.empty((len(x),4,8,8),'u1')
        start=perf_counter()
        for i in range(0,len(x),tiles):
            block=x[i:i+tiles]
            buf.fill(0)
            buf[:len(block)//4,:4096]=block.reshape(-1,4096)
            a.to_device()
            program(a,b)
            result=b.from_device().view('u1').reshape(-1,8192)[:,4096:5120]
            out[i:i+tiles]=result.reshape(tiles,4,8,8)[:len(block)]
        return dict(ms=1000*(perf_counter()-start),calls=(len(x)+tiles-1)//tiles,
                    sha=hashlib.sha256(out).hexdigest(),patches=out.tolist())
    return run
