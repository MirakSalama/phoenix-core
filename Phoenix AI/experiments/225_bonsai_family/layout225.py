import numpy as np
# Exact binary16 -> BF16 high and residual. Conversion for finite scales only.
def scales():
    bits=np.arange(65536,dtype='u2')
    good=(bits&31744)!=31744
    val=np.where(good,bits,0).astype('u2').view('f2').astype('f4')
    high=val.view('u4') & 0xffff0000
    high[val==0]=0
    low=val-high.view('f4')
    low[low==0]=0
    assert not (low.view('u4') & 65535).any()
    assert np.array_equal(high.view('f4')+low,val)
    return (high>>16)|(low.view('u4')&0xffff0000)
LUT=scales()
def convert(dst,src):
    src=src.reshape(-1,17)
    dst=dst.reshape(-1,18)
    assert len(dst)==len(src) and dst.flags.c_contiguous
    assert not np.any((src[:,0]&31744)==31744)
    dst[:,:16]=src[:,1:]
    dst[:,16:18].view('u4')[:,0]=LUT[src[:,0]]
