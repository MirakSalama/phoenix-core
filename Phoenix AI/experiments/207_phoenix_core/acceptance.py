from core import *
import numpy as np
d=H/'examples'
d.mkdir(exist_ok=True)
(d/'prompt.txt').write_text('What is the capital of Japan? Answer in one word.')
x=np.load(H/'patches.npz')['inputs']
np.save(d/'small.npy',x[:16])
np.save(d/'full.npy',x)
with performance():
 for m,paths in [('vision',['small.npy','full.npy']),('gemma',['prompt.txt'])]:
  pr=select(m)
  assert pr==select(m)
  print(m,pr,flush=True)
  for f in paths:
   sc=scenario_for(m,d/f)
   t=pr['scenarios'][sc]['tiles']
   dest=d/sc
   dest.mkdir(exist_ok=True)
   import shutil
   shutil.copyfile(d/f,dest/('prompt.txt' if m=='gemma' else 'input.npy'))
   row=launch(m,t,dest,['input'])['rows'][0]
   if m=='gemma':assert 'tokyo' in row['answer'].lower()
   else:assert np.array_equal(np.load(dest/'output.npy'),np.load(H/'patches.npz')['expected'][:len(np.load(d/f))])
   print(sc,t,row,flush=True)

