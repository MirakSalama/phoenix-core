"""One-time checkpoint conversion only. All forward computation runs on the NPU."""
import numpy as np
def convert(m,x,nd):
    bank,offset=x.LAYERS[0]
    segments=x.segments(x.KINDS[0])
    count=8*sum(segments)
    original=m.weights[bank].array[offset:offset+count].reshape(8,-1)
    packed=nd.Buffer(8*sum([1547,513,3852,1921,4])*512)
    def matrix(block,k):
        rows=block.reshape(-1,k).astype(np.float32)
        scales=(np.max(np.abs(rows),axis=1)/127).astype(x.bfloat16)
        scales[scales==0]=1
        weights=np.rint(rows/scales.astype(np.float32)[:,None]).clip(-127,127).astype(np.int8)
        # Groups of sixteen rows by 64 columns per 1 KiB packet.
        # Four substeps, each holding two 16x8 matrices in reduction-major order.
        w=weights.reshape(-1,2,8,k//64,4,16).transpose(0,3,4,1,5,2)
        payload=np.ascontiguousarray(w).reshape(-1).view(x.bfloat16)
        padded=np.zeros(((len(scales)+511)//512)*512,x.bfloat16)
        padded[:len(scales)]=scales
        return padded,payload
    for src,dst in zip(original,packed.array.reshape(8,-1),strict=True):
        a,b,c,d,g=np.split(src,np.cumsum(segments)[:-1])
        pair=c[4096:].reshape(960,2,2048).transpose(1,0,2)
        parts=[a[:2560],*matrix(a[2560:-2048],2048),a[-2048:],*matrix(b,2048),
               c[:4096],*matrix(pair,2048),*matrix(d,7680),g]
        pos=0
        for arr in parts:
            dst[pos:pos+arr.size].view(np.uint16)[:]=arr.view(np.uint16)
            pos+=arr.size
        assert pos==len(dst)
    packed.to_device()
    return packed,dict(original_bytes=original.nbytes,packed_bytes=packed.array.nbytes)
