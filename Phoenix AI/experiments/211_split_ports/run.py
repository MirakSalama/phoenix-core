from pathlib import Path
import sys,subprocess as sp
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'207_phoenix_core'))
import core
with core.performance():
 for i,layout in enumerate(['original','shared','split','split','shared','original']):
  folder=H/'runs'/f'{i}-{layout}'
  folder.mkdir(exist_ok=True,parents=True)
  with (folder/'log.txt').open('w') as log:
   r=sp.run([core.p.PYTHON,'-B','-u',H/'measure.py',layout,folder],stdout=log,stderr=sp.STDOUT,timeout=32,creationflags=sp.CREATE_NO_WINDOW)
  print(i,layout,r.returncode,flush=True)
  if r.returncode:
   print((folder/'log.txt').read_text()[-380:]);sys.exit(1)
