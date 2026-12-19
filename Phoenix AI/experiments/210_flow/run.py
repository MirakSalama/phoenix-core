from pathlib import Path
import subprocess as sp,sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'207_phoenix_core'))
import core
if not __debug__:raise ValueError()
with core.performance():
 for case in sys.argv[1:] or ['yolo-original','yolo-single','lfm-single','yolo-paired','lfm-paired']:
  model,arm=case.split('-')
  d=H/'runs'/model/arm
  d.mkdir(parents=True,exist_ok=True)
  with (d/'worker.log').open('w') as f:
   r=sp.run([core.p.PYTHON,'-B','-u',H/'worker.py',model,arm],stdout=f,stderr=sp.STDOUT,timeout=35,creationflags=sp.CREATE_NO_WINDOW)
  print(case,r.returncode,flush=True)
  if r.returncode:
   print((d/'worker.log').read_text()[-400:])
   if r.returncode!=1:break
