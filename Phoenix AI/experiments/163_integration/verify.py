from pathlib import Path
import sys,hashlib,json
h=Path(__file__).resolve().parent
e=h.parent
sys.path[:0]=[str(e),str(e/'npu_cohorts/reader.zip')]
root=Path('D:/Dev/BionicData/models/LiquidAI')
model=root/'LFM3-1.7B/model.safetensors'
gg=root/'LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf'
def digest(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
print(digest(gg),digest(model))
import gguf,lfm3_unpack_gguf as u,numpy as np
from lfm25_checkpoint import BF16Checkpoint,bfloat16
c=BF16Checkpoint(model)
n=0
for name,shape,t in u.layout(gguf.GGUFReader(gg)):
    b=c.map(name).reshape(-1,shape[-1])
    rows=t.data.reshape(-1,t.data.shape[-1])
    for i in range(0,len(rows),1024):
        a=gguf.dequantize(rows[i:i+1024],t.tensor_type).astype(bfloat16)
        assert np.array_equal(a,b[i:i+1024]),(name,i,a.shape,b.shape)
    n+=1
print('equal',n,len(c.header))
