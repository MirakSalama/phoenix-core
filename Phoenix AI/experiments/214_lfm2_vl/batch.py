"""Single, bounded runs in separate XRT processes to release overlapping partitions."""
import json,sys,time,ctypes,subprocess as sp
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[2]/'Phoenix Core'))
import engine
core=engine.core
p=core.p
def idle():
    return 'No hardware contexts running' in p.xrt('examine','--report','aie-partitions')
def launch(dest,script,*args,timeout=150):
    ac=(ctypes.c_ubyte*12)()
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1
    assert p.current_mode()=='performance' and idle()
    dest.mkdir()
    with (dest/'run.log').open('w') as f:
        proc=sp.run([p.PYTHON,'-B','-u',H/script,dest,*args],cwd=H,timeout=timeout,stdout=f,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW)
    if proc.returncode: raise RuntimeError((dest/'run.log').read_text()[-540:])
    assert p.current_mode()=='performance' and idle()

def batch(label,fn):
    assert __debug__
    d=H/time.strftime(label+'-%Y%m%d-%H%M%S')
    d.mkdir()
    print(d.name,flush=True)
    mode=p.current_mode()
    try:
        with core.performance(): fn(d)
    finally:
        status=dict(initial=mode,restored=p.current_mode(),idle=idle())
        print(status)
        (d/'power.json').write_text(json.dumps(status))
        assert mode==status['restored'] and status['idle']

def gate(d):
    launch(d/'language','device.py',H/'bf16-control')
    r=json.loads((d/'language/answers.json').read_text())
    print({k:(v['exact'],v['text']) for k,v in r['rows'].items()})
    assert all(v['exact'] for v in r['rows'].values()), 'Decoder gate failed'
if __name__=='__main__':batch('gate',gate)
