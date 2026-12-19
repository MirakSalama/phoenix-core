from pathlib import Path
import sys,shutil,hashlib,inspect,struct
from layout import layout,segments,HEAD_LEN
h=Path(__file__).resolve().parent
e=h.parent
sys.path.insert(0,str(e))
import aie.iron as iron
from aie.iron.device import NPU1
iron.set_current_device(NPU1())
import lfm3_x8_model as x
base=e/'159_decode'
shutil.copy2(base/'x8_math.h',h/'x8_math.h')
cc=(base/'x8_lfm3_core.cc').read_text()
def cut(a,b,s=''):
    global cc
    i=cc.index(a)
    cc=cc[:i]+s+cc[cc.index(b,i):]
cut('// A row spans','[[gnu::noinline]] void pick')
cut('    if (mode == VOCAB) {','    const int projections')
cut('    if (i < projections)','    const int tail')
cut('    else\n      row_part(o, x, s, work + (i - HOBJ)', '    return;')
cut('    } else {\n      const int part = i - 3 * HOBJ;', '    return;', '    }\n')
cut('    else\n      row_part(o, x, s, work + (i - FOBJ)', '    return;')
cut('  constexpr int in[6]', '  constexpr int out[6]', '  constexpr int in[]={10,0,517,3856,1936,8};\n')
cut('    ctl[N_IN] = mode == CONV','    ctl[N_OUT] = mode','    ctl[N_IN] = mode==CONV?1545:mode==VOCAB?32032:1058+ctl[BLOCKS];\n')
quant=(e/'162_int8/int8.inc').read_text().replace('unroll_count(3)','unroll(disable)').split('[[gnu::noinline]] void input8')[0].replace('m+AUX+group','m+ACT+3840+group')
cc=cc.replace('}  // namespace',quant+(h/'input.inc').read_text()+'\n}  // namespace').replace('    consume(obj,','    input8(obj,')
(h/'decode.cc').write_text(cc)
src=inspect.getsource(x.token_design).replace('VOCAB_ROWS * HIDDEN','HEAD_LEN')
src=src.replace('compile_flags=["-Oz"]','compile_flags=["-Oz","-mllvm","-enable-pipeliner=false","-fno-unroll-loops"]')
x.KDIR=h
x.KERNEL=h/'decode.cc'
x.HEAD_LEN=HEAD_LEN
x.TABLE_LEN=8*HEAD_LEN
x.segments=segments
x.LAYERS,x.W_LEN=layout(x.KINDS)
exec(src,x.__dict__)
tag='int8_163_'+hashlib.sha256((cc+src).encode()).hexdigest()[:12]
files=x.token_design(1024,True).specialize(tag=tag).compilable.compile()
for f,ext in zip(files,('xclbin','bin'),strict=True):shutil.copy2(f,h/('full.'+ext))
raw=(h/'full.bin').read_bytes()
n,size=struct.unpack_from('<II',raw,8)
assert size==len(raw)
i=16
sync=False
groups=0
for j in range(n):
    op=raw[i]
    if sync and op!=128:
        groups+=1
        if groups==120:
            (h/'body.bin').write_bytes(raw[:8]+struct.pack('<II',j,i)+raw[16:i])
    sync=op==128
    i+={1:48,3:28,0:24,128:16,129:48}[op]
assert sync and groups==121 and i==size
print('built',tag,flush=True)

