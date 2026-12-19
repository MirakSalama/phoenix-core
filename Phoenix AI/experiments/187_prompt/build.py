"""Use the existing body/full split in 177 as the template for width four."""
from pathlib import Path
import struct,sys,json,hashlib
h=Path(__file__).resolve().parent
image=h.parent/'177_shared'
sys.path.insert(0,str(image))
from transfers import descriptors,PACKET
def ops(data):
    n,size=struct.unpack_from('<II',data,8)
    assert size==len(data)
    p=16
    for _ in range(n):
        q=p+{1:48,3:28,0:24,128:16,129:48}[data[p]]
        yield data[p:q]
        p=q
    assert p==size
def build():
    assert __debug__
    body=(image/'body.bin').read_bytes()
    full=(image/'verify1.bin').read_bytes()
    four=(image/'verify4.bin').read_bytes()
    assert full[16:len(body)]==body[16:] and four[:8]==body[:8]
    suffix=list(ops(full))[len(list(ops(body))):]
    actions=list(ops(four))
    assert [a[0] for a in actions[-len(suffix):]]==[a[0] for a in suffix]
    keep=actions[:-len(suffix)]
    content=b''.join(keep)
    dst=h/'prompt4.bin'
    dst.write_bytes(four[:8]+struct.pack('<II',len(keep),len(content)+16)+content)
    old,w=descriptors(image/'verify4.bin')
    new,v=descriptors(dst)
    _,single=descriptors(image/'verify1.bin')
    _,singlebody=descriptors(image/'body.bin')
    assert v>=singlebody and w-v==single-singlebody and v<=w and old[3]==new[3] and old[4]==new[4]
    assert sorted(k[2] for k in (w-v).elements())==[5]*8+[32032]*8
    result=dict(removed_ops=len(suffix),weight_bytes_saved=sum((old-new)[i] for i in [0,1]),sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
    (h/'audit.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':build()

