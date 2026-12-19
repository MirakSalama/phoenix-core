import generate, shutil,hashlib
from generate import here
import aie.iron as iron
from aie.iron.device import NPU1
import x16
iron.set_current_device(NPU1())
tag=hashlib.sha1((here/'tile.cc').read_bytes()+(here/'x16.py').read_bytes()).hexdigest()[:12]
import sys
for part in ([4,5] if '--fused' in sys.argv else range(6)):
    files=x16.decode.specialize(tag='lfm16_'+tag,part=part).compilable.compile()
    for src,ext in zip(files,('xclbin','bin')):
        shutil.copy2(src,here/(f'decode{part}.'+ext))
print("compiled",tag)
