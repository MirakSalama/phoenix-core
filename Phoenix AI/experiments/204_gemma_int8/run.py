from pathlib import Path
import subprocess as sp,sys,importlib,json,time
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent))
p=importlib.import_module('019_npu_power_modes')
initial=p.current_mode()
if initial!='performance':p.set_mode('performance');time.sleep(5)
for k,tag in enumerate(['ref','layer','layer','ref']):
    assert p.current_mode()=='performance'
    f=h/(tag+str(k)+'.npz')
    if f.exists():continue
    with f.with_suffix('.log').open('w') as log:
        sp.run([p.PYTHON,'-B',h/'worker.py',tag,f.stem],stdout=log,stderr=sp.STDOUT,timeout=55,check=True,creationflags=sp.CREATE_NO_WINDOW)
    assert p.current_mode()=='performance'
print('Performance verified')
