from pathlib import Path
import sys,tempfile
import numpy as np
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent))
from lfm3_int8.cache import load_or_pack
import os
os.environ.pop('PHOENIX_LFM3_CACHE',None)
with tempfile.TemporaryDirectory(dir=h) as folder:
    f=Path(folder)/'weights'
    f.write_bytes(b'model')
    slots=[np.zeros(32,np.uint16),np.zeros(81,np.uint16)]
    def run(version=1):
        def fill():
            for i,b in enumerate(slots):b.fill(i+1)
        for b in slots:b.fill(9)
        status=load_or_pack(f,version,slots,fill)
        assert all((b==i+1).all() for i,b in enumerate(slots))
        return status
    assert run()=='created' and run()=='hit'
    image=next((f.parent/'.phoenix-cache').glob('*.bin'))
    image.write_bytes(b'short')
    assert run()=='created'
    with image.open('r+b') as io:io.write(b'corrupt')
    assert run()=='created'
    assert run(2)=='created'
    f.write_bytes(b'changed')
    assert run()=='created'
    os.environ['PHOENIX_LFM3_CACHE']=str(f)
    assert run()=='uncached'
    print('PASS cold warm truncation corruption version model-change unwritable')
