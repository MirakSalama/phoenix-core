"""Experiment 208. Phoenix Core vision profiles for two fixed model exports."""
from pathlib import Path
import argparse
import numpy as np
from screen import H,core,launch,json,time,hashlib,st
from bench import batch,cases
truth={'bus':[0,5],'dog':[16],'zidane':[0],'tabby':[15],'African_elephant':[20]}
labels=(H/'labels.txt').read_text().splitlines()
def evaluate(name,case,path):
 with np.load(path/'0.npz',allow_pickle=False) as a:
  values=[a[k] for k in a.files]
 digest=hashlib.sha256(b''.join(v.tobytes() for v in values)).hexdigest()
 if name=='mobile':
  logits,probs=values
  assert logits.shape==(1,1,1001) and probs.shape==(1001,) and probs.dtype==np.uint8
  order=np.argsort(-logits.flatten().astype(int),kind='stable')[:5]
  assert probs[order[0]]==probs.max()>0
  want=labels.index('Samoyed' if case=='dog' else case.replace('_',' '))+1
  return digest,dict(top1=int(order[0]==want),top5=int(want in order),predicted=[labels[j-1] if j else 'background' for j in order])
 assert [v.shape for v in values]==[(80,80,144),(40,40,144),(20,20,144),(8400,88)]
 pred=values[-1]
 boxes=pred[:,:8].copy().view('<i2')/16
 scores=pred[:,8:].view('u1')
 assert np.all(boxes[:,2:]>=0) and scores.max()>0
 hits=[]
 for label in truth[case]:
  j=int(scores[:,label].argmax())
  hits.append(dict(label=label,confidence=round(int(scores[j,label])/255,4),xywh=boxes[j].tolist(),hit=bool(scores[j,label]>=128 and min(boxes[j,2:])>0)))
 return digest,dict(expected=hits)
def fingerprint(name):
 h=hashlib.sha256(b'XDNA1/performance/208')
 for f in [Path(core.__file__),H/'device.py',H/'screen.py',H/'bench.py',Path(__file__),H/'maps.npz',H/'labels.txt',H/(name+'.json'),H/(name+'.npz'),core.p.XRT,*[H/(n+ext) for n in ['twenty','sixteen'] for ext in ['.bin','.xclbin']],*[H/f'{name}-{case}.npy' for case in cases[name]]]:
  h.update(f.read_bytes())
 return h.hexdigest()
def profile(name,folder):
 pairs=[];checks=[];measure={20:[],16:[]}
 for i,case in enumerate(cases[name]):
  pair=[]
  for t in (20,16):
   path=folder/name/f'{i}-{t}'
   data=json.loads((path/'result.json').read_text())
   assert data['model']==name and data['tiles']==t
   row=data['rows'][0]
   sha,score=evaluate(name,case,path)
   assert row['case']==case and sha==row['sha'] and row['ms']>0 and row['calls']>0
   pair.append(dict(row,ok=True))
   measure[t].append(data)
  pairs.append(pair)
  checks.append(dict(case=case,**score))
 result=dict(model=name,key=fingerprint(name),checks=checks,**core.decide(pairs))
 for t,runs in measure.items():
  ms=[r['rows'][0]['ms'] for r in runs]
  result[str(t)]=dict(mean_ms=st.mean(ms),median_ms=st.median(ms),fps=1000/st.mean(ms),peak_mib=max(r['peak_mib'] for r in runs),load_s=st.median(r['load_s'] for r in runs),calls=runs[0]['rows'][0]['calls'])
 if name=='mobile':result['accuracy']=[sum(c[k] for c in checks) for k in ('top1','top5')]
 else:
  targets=[z for c in checks for z in c['expected']]
  result['accuracy']=[sum(int(z['hit']) for z in targets),len(targets)]
 return result
def save(name,result):
 path=H/(name+'-profile.json')
 tmp=path.with_suffix('.pending')
 tmp.write_text(json.dumps(result,indent=2))
 tmp.replace(path)
def selected(name):
 data=json.loads((H/(name+'-profile.json')).read_text())
 if data['key']!=fingerprint(name) or data['tiles'] not in (16,20):raise ValueError('Stale profile. Recalibrate.')
 return data
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Normal Python required')
 parser=argparse.ArgumentParser()
 parser.add_argument('action',choices=['calibrate','report','run'])
 parser.add_argument('--model',choices=list(cases))
 parser.add_argument('--case')
 args=parser.parse_args()
 if args.action=='run':
  if args.model not in cases or args.case not in cases[args.model]:parser.error('Use a model and matching fixture')
  layout=selected(args.model)['tiles']
  dest=H/'inference'/str(time.time_ns())
  with core.performance():launch(args.model,layout,dest,[args.case])
  print(layout,evaluate(args.model,args.case,dest))
 else:
  folder=H/'runs'
  if args.action=='calibrate':
   folder=H/'calibrations'/str(time.time_ns())
   batch(folder)
  for name in cases:
   if args.model and name!=args.model:continue
   r=profile(name,folder)
   save(name,r)
   assert selected(name)==r
   print(name,r['tiles'],r['accuracy'],r['20'],r['16'])

