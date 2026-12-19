"""Extend 163's I/O only. Columns, lanes and weight sizes stay fixed."""
def extend(x):
    x.HDR_BASE=x.IO_LEN
    x.CV_SIZE=x.ROW_BASE-x.STATE_BASE
    x.CV_BASE=x.HDR_BASE+4*(x.HIDDEN+x.OBJ)
    x.STG=x.CV_BASE+3*x.CV_SIZE
    x.IO_LEN=x.STG+5*8*4*2*x.OBJ
    def state(i):return x.STATE_BASE if i==0 else x.CV_BASE+(i-1)*x.CV_SIZE
    def header(i):return x.HDR_BASE+i*(x.HIDDEN+x.OBJ)
    def lane(stage,k):return x.STG+((stage-1)*8+k)*8*x.OBJ
    x.state174=state
    x.header174=header
    x.lane174=lane

    # The full program is fixed for each width. Upload its small control
    # records once, independently of the conversation and the checkpoint.
    x.CMD=x.IO_LEN
    x.IO_LEN+=9*4*4*4*x.OBJ
    x.cmd177=lambda stage,n,mode,pos=0:x.CMD+(((stage*4+n-1)*4+mode)*4+pos)*x.OBJ

def install(m,x):
    import numpy as np
    assert m.capacity==1024 and x.OBJ==512 and x.CONV==0
    data=np.zeros(x.IO_LEN-x.CMD,dtype=x.bfloat16)
    for n in range(1,5):
        for mode in range(4):
            counts={1:(4+n*4+(1538 if mode==x.CONV else 1058),1),
                    2:(n*4+513,n),3:(n*4+3852,2*n),4:(15*n+1921,n),
                    5:(4*n+4,n),6:(7,4) if mode==x.CONV else (2+m.capacity//2,2),
                    7:(6+4*n+32032,1),8:(1,1)}
            for stage,(inputs,outputs) in counts.items():
                for pos in range(n if stage==6 else 1):
                    off=x.cmd177(stage,n,mode,pos)-x.CMD
                    first={1:6+4*n,2:1+4*n,3:12+4*n,4:1+15*n}.get(stage,inputs)
                    data[off:off+14].view(np.int32)[:]=[inputs,outputs,stage,mode,pos,n,first]
    m.io.write(data,x.CMD)
