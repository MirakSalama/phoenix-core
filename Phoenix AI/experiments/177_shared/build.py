"""Build unified 20-tile LFM3 signed-byte verification, 1–4 positions."""
from pathlib import Path
import os,sys,hashlib,shutil,json
from device import emit,edit,src,h
e=h.parent
sys.path[:0]=[str(e/'163_full_int8'),str(e)]
from layout import layout,segments,HEAD_LEN
import aie.iron as iron
from aie.iron.device import NPU1
iron.set_current_device(NPU1())
import lfm3_x8_model as x
x.HEAD_LEN=HEAD_LEN
x.TABLE_LEN=8*HEAD_LEN
x.segments=segments
x.LAYERS,x.W_LEN=layout(x.KINDS)
from io_map import extend
extend(x)
x.APPEND_LEN+=3*x.KV_WORDS
x.MEM_T=x._bf16_array(20256)
x.KDIR=h
x.KERNEL=h/'decode.cc'
shutil.copy2(src/'x8_math.h',h/'x8_math.h')
emit()

def design(side):
    template=(src/(side+'.py')).read_text()
    # Start every operation from its descriptor instead of advancing a
    # state machine with hard-coded empty operations.
    worker=template[template.index('def relay'):template.index('LANES=')]
    worker=worker.replace('        run(dummy,mem,acc,table,ctl,2,0)','').replace(
        'for _ in range_(6):','''for _ in range_(6):
        cmd=inp.acquire(1)
        run(cmd,mem,acc,table,ctl,2,0)
        inp.release(1)''')
    primary=worker.replace('def relay','def _core').replace(',previous,combine','')
    primary='\n'.join(l for l in primary.splitlines() if 'previous.' not in l and 'combine(' not in l)
    template=template[:template.index('def relay')]+primary+'\n'+worker+template[template.index('LANES='):]
    body=(h/'schedule.inc').read_text()
    return template[:template.index('        def batch_input(')]+body+'\n'+template[template.index('        rt = Runtime'):]
for side in ('west','east'):
    if side not in sys.argv:continue
    code=design(side)
    (h/(side+'.py')).write_text(code)
    exec(code,x.__dict__)
    tag='shared177_'+hashlib.sha256((code+''.join((h/name).read_text() for name in ['decode.cc','relay.cc','merge.cc','matrix.inc','input.inc','io_map.py'])).encode()).hexdigest()[:12]
    files=x.token_design(1024,True).specialize(tag=tag).compilable.compile()
    (h/(side+'.txt')).write_text(str(Path(files[0]).parent))
    print('built',side,flush=True)

if 'join' in sys.argv:
    os.chdir(h)
    (h/'sections.json').write_text(json.dumps({s:(h/(s+'.txt')).read_text() for s in ('west','east')}))
    j=(e/'160_twenty/join.py').read_text()
    # The final selection group of each width has only lane zero. The
    # right-side parser retains a trailing empty selection but drops interior ones.
    j=edit(j,'assert len(left)==len(right)==122,(len(left),len(right))','''
ends={}
cursor=0
for n in range(1,5):
    cursor+=24*(5+n)+2
    ends[cursor-1]=n
assert len(left)==cursor and len(right)==cursor-3,(len(left),len(right))
for i in list(ends)[:-1]:right.insert(i,([],[]))
''')
    j=edit(j,'    if i==121:', '    if i in ends:')
    j=edit(j,"save('head.bin')","""    if i in ends:
        save('verify%d.bin'%ends[i])
        cmd=[]
assert not cmd""")
    j=edit(j,"if i==120:save","if i==144:save")
    exec(j,dict(__file__=__file__))
    shutil.copy2(h/'twenty.xclbin',h/'full.xclbin')
    shutil.copy2(h/'verify1.bin',h/'full.bin')
