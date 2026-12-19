import numpy as np,json,statistics as st
from pathlib import Path
for model in ['lfm','yolo']:
 root=Path('runs')/model
 ref=np.load(root/('single' if model=='lfm' else 'original')/'result.npy')
 for arm in ['single','paired']:
  data=json.loads((root/arm/'results.json').read_text())
  print(model,arm,'mismatch',np.count_nonzero(ref!=np.load(root/arm/'result.npy')),data['peak_mib'],data['scheduled'])
  for m in [1,2,3]:
   r=[v for v in data['rows'] if v['mode']==m and v['index']]
   if r:print(m,[round(st.median(v[k] for v in r),3) for k in ['ms','xrt']],set(v.get('sha','')[:8] for v in r))
print('original',st.median(json.load(open('runs/yolo/original/times.json'))))
