import numpy as np
with np.load('../206_restoration/noise-int8.npz') as d,open('weights.h','w') as f:
 for k in d:
  a=d[k].flatten()
  if k.startswith('mul'):a=np.rint(a*2**34)
  typ='int8_t' if k.startswith('w') else 'int32_t'
  print('static const',typ,k+'[]={'+','.join(map(str,a.astype(int)))+'};',file=f)

