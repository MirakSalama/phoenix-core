from pathlib import Path
import subprocess as sp,sys,importlib,json,time
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent))
p=importlib.import_module('019_npu_power_modes')
assert json.loads((h/'result.json').read_text())['pass']
for tag in sys.argv[1:] or ['fast','original']:
 if p.current_mode()!='performance':p.set_mode('performance');time.sleep(5)
 assert p.current_mode()=='performance'
 with (h/(tag+'.log')).open('w') as log:
  sp.run([p.PYTHON,'-B','-X','utf8',h/'full.py',tag],stdout=log,stderr=sp.STDOUT,timeout=320,check=True,creationflags=sp.CREATE_NO_WINDOW)
 assert p.current_mode()=='performance'
 print(tag,'performance',flush=True)
