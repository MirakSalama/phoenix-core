import sys,subprocess as sp,json,time,hashlib,statistics as st
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'207_phoenix_core'))
import core
def launch(model,t,dest,cases):
 dest.mkdir(parents=True,exist_ok=True)
 with (dest/'worker.log').open('w') as log:
  sp.run([core.p.PYTHON,'-B','-X','utf8',H/'device.py',model,str(t),dest,*cases],stdout=log,stderr=sp.STDOUT,timeout=120,creationflags=sp.CREATE_NO_WINDOW,check=True)
 return json.loads((dest/'result.json').read_text())
if __name__=='__main__':
 with core.performance():
  for model in ['mobile','yolo']:
   d=H/'screen'/model
   try:launch(model,20,d,['dog' if model=='mobile' else 'bus'])
   except sp.CalledProcessError:pass
   print((d/'worker.log').read_text()[-470:],flush=True)
