from pathlib import Path
import sys,shutil,hashlib,inspect
h=Path(__file__).resolve().parent
e=h.parent
sys.path.insert(0,str(e))
import aie.iron as iron
from aie.iron.device import NPU1
iron.set_current_device(NPU1())
import lfm3_x8_model as x
base=e/'159_decode'
shutil.copy2(base/'x8_math.h',h/'x8_math.h')
cc=(base/'x8_lfm3_core.cc').read_text().replace('ctl[MODE]','CONV')
cc=cc[:cc.index('[[gnu::noinline]] void advance')]+(h/'int8.inc').read_text()
(h/'decode.cc').write_text(cc)
src=inspect.getsource(x.token_design).replace('range(len(KINDS))','range(1)').replace('x8_lfm3_do','int8_do')
src=src.replace('compile_flags=["-Oz"]','compile_flags=["-Os","-mllvm","-enable-pipeliner=false","-fno-unroll-loops"]')
x.KDIR=h
x.KERNEL=h/'decode.cc'
x.MEM_T=x._bf16_array(2048+7680+2048+2048)
x.segments=lambda kind:tuple(n*512 for n in (1547,513,3852,1921,4))
x.LAYERS=[(0,0)]
x.W_LEN=(8*sum(x.segments(0)),512)
exec(src,x.__dict__)
tag='int8_162_'+hashlib.sha256((cc+src).encode()).hexdigest()[:12]
files=x.token_design(1024,False).specialize(tag=tag).compilable.compile()
for f,ext in zip(files,('xclbin','bin'),strict=True):shutil.copy2(f,h/('layer.'+ext))
print('built',tag,flush=True)
