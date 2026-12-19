"""Fail closed. Layer evidence can qualify a full test, never replace one."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'209_intelligence'))
from route import route,TEXT,VISION
def measure(m):
 root=H/'runs'/m
 model,t,_=route(TEXT if m=='lfm' else VISION)
 assert model==m
 summary=dict(fixed_tiles=t)
 reference=np.load(root/('original' if m=='yolo' else 'single')/'result.npy')
 digest=hashlib.sha256(reference.tobytes()).hexdigest()
 series={}
 for arm in ['single','paired']:
  raw=json.loads((root/arm/'results.json').read_text())
  assert np.array_equal(reference,np.load(root/arm/'result.npy'))
  if arm=='single':summary.update(bytes=raw['scheduled'],calls=raw['submissions'])
  assert (summary['bytes'],summary['calls'])==(raw['scheduled'],raw['submissions'])
  for mode,label in ([(1,'single')] if arm=='single' else [(1,'double'),(2,'alternate'),(3,'transport')]):
   rows=[v for v in raw['rows'] if v['mode']==mode]
   assert len(rows)==10 and all(mode==3 or v['sha']==digest for v in rows)
   ms=np.array([r['ms'] for r in rows[1:]])
   series[label]=ms
   summary[label]=dict(median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),xrt_ms=float(np.median([r['xrt'] for r in rows[1:]])))
 local=json.loads((root/'resident/local.json').read_text())['ms']
 gain=series['double']/series['alternate']-1
 baseline=min(('single','double'),key=lambda k:summary[k]['median_ms'])
 best=summary[baseline]['median_ms']/summary['alternate']['median_ms']-1
 delta=float(np.median(gain))
 noise=float(np.median(abs(gain-delta)))
 candidate=best>.10 and delta>max(.10,3*noise) and summary['alternate']['p95_ms']<=1.05*summary[baseline]['p95_ms']
 summary.update(local_ms=local,paired_gain=delta,mad=noise,eligible_for_full_test=bool(candidate),action='retain fixed',digest=digest)
 return summary
if __name__=='__main__':
 out={m:measure(m) for m in ['lfm','yolo']}
 (H/'flow-plans.json').write_text(json.dumps(out,indent=2))
 for m,x in out.items():print(m,x['fixed_tiles'],round(x['paired_gain']*100,2),x['eligible_for_full_test'])
