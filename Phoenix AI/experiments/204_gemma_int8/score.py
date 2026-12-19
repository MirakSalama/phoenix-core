import numpy as np,json
a,b,c,d=[np.load(t+'.npz') for t in ['ref0','layer1','layer2','ref3']]
r={}
for k in ['y','kv']:
 for u,v in [(a,d),(b,c)]:
  assert np.array_equal(u['ids'],v['ids']) and np.array_equal(u[k],v[k]) and np.array_equal(u[k][:64],u[k][-64:])
 x,y=a[k][:64],b[k][:64]
 cosine=(x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
 r[k]=dict(mean=float(cosine.mean()),minimum=float(cosine.min()),error=float(np.linalg.norm(x-y)/np.linalg.norm(x)))
for k,u,v in [('ref',a,d),('fast',b,c)]:
 ms=np.r_[u['ms'][64:],v['ms'][64:]]
 r[k]=dict(ms=float(np.median(ms)),p95=float(np.percentile(ms,95)),bytes=int(u['n']))
r['pass']=r['fast']['ms']<.9*r['ref']['ms'] and all(r[k]['minimum']>.98 and r[k]['error']<.10 for k in ['y','kv'])
print(r)
open('result.json','w').write(json.dumps(r,indent=2))
