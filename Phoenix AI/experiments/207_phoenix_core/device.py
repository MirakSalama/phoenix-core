"""Isolated XRT worker. Never dispatch a model to a software provider."""
import sys,os,json,importlib,time,traceback,re,hashlib,ctypes
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
power=importlib.import_module('019_npu_power_modes')
import npu_direct as nd
import numpy as np
model,plan,folder,*cases=sys.argv[1:]
tiles=int(plan)
dest=Path(folder)
clock=time.perf_counter
def verify(phase):
 report=power.xrt('examine','--report','aie-partitions')
 (dest/(phase+'.log')).write_text(report)
 cols=re.findall(r'Columns:\s*\[([0-9, ]+)\]',report)
 assert len(cols)==1 and list(map(int,cols[0].split(',')))==list(range(5-tiles//4,5))
 assert re.search(r'\|\s*'+str(os.getpid())+r'\s*\|',report)
 assert power.current_mode()=='performance'
def gemma():
 # Reuse 204's exact joined loader and its cache key, stopping before the benchmark.
 path=H.parent/'204_gemma_int8/revisit/joined.py'
 g={'__file__':str(path)}
 sys.argv[1]=plan+'joined'
 exec(path.read_text().split('exec(compile(src')[0],g)
 src=g['src'].split(' trace=power.xrt')[0]
 assert src.endswith(' m.entries[256,True]=step\n')
 g={'__file__':str(g['p'])}
 exec(compile(src+' return chat,m,timing\n',str(path),'exec'),g)
 chat,m,timing=g['main']()
 refs=json.loads((path.parents[1]/'byte.json').read_text())['rows']
 def run(k):
  i=int(k) if k.isdigit() else None
  prompt=refs[i]['prompt'] if i!=None else (dest/'prompt.txt').read_text(encoding='utf8')
  chat.consumed.clear()
  m.reset()
  before=timing[2]
  t=clock()
  row=chat.respond([dict(role='user',content=prompt)],[24,40,40,40,12,18,12,24][i] if i!=None else 48)
  ms=1000*(clock()-t)
  assert timing[2]>before and row['device']=='Phoenix NPU1'
  ids=row['generated_ids']
  return dict(ms=ms,ids=ids,answer=row['response'],ok=bool(ids) and (i==None or ids==refs[i]['generated_ids']),tps=row['decode_tokens_per_s'])
 return run
def vision():
 name='twenty' if tiles==20 else 'sixteen'
 prog=nd.Program(H/(name+'.xclbin'),H/(name+'.bin'))
 lanes=tiles//4
 a,b=[nd.Buffer(lanes*2048,np.int32) for _ in range(2)]
 buf=a.array.view('i1').reshape(lanes,8192)
 buf.fill(0)
 d=dict(np.load(H/'patches.npz'))
 def run(k):
  real=k=='input'
  x=np.load(dest/'input.npy',allow_pickle=False) if real else d['inputs']
  if k=='small':x=x[:16]
  n=len(x)
  assert n in (16,80) and x.shape==(n,4,16,16) and x.dtype==np.int8
  out=np.empty((n,4,8,8),'u1')
  t=clock()
  for i in range(0,n,tiles):
   count=min(n-i,tiles)
   packed=buf[:,:4096].reshape(lanes,4,1024)
   if count<tiles:packed.fill(0)
   packed[:count//4]=x[i:i+count].reshape(-1,4,1024)
   a.to_device()
   prog(a,b)
   out[i:i+tiles]=b.from_device().view('u1').reshape(lanes,8192)[:,4096:5120].reshape(tiles,4,8,8)[:count]
  ms=1000*(clock()-t)
  np.save(dest/'output.npy',out)
  result=dict(ms=ms,sha=hashlib.sha256(out).hexdigest(),ok=True)
  if not real:
   err=abs(out.astype(int)-d['expected'][:n])
   def mse(v):return float(((v.astype(float)-d['clean'][:n])**2).mean())
   result.update(maxerr=int(err.max()),mae=float(err.mean()),before=mse(d['noisy'][:n]),after=mse(out),ok=bool(err.max()<=1 and err.mean()<.01 and mse(out)<mse(d['noisy'][:n])))
  return result
 return run
try:
 if not __debug__:raise RuntimeError('Safety checks require normal Python')
 nd.require_phoenix()
 assert power.current_mode()=='performance' and tiles in (16,20)
 t=clock()
 run={'gemma':gemma,'vision':vision}[model]()
 data=dict(model=model,tiles=tiles,load_s=clock()-t,rows=[])
 verify('start')
 for k in cases:
  row=run(k)
  data['rows'].append(dict(case=k,**row))
  print(k,row,flush=True)
  assert row['ok']
 verify('end')
 info=(ctypes.c_size_t*10)()
 info[0]=ctypes.sizeof(info)
 assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(info),info[0])
 data['peak_mib']=round(info[1]/2**20,1)
 (dest/'result.json').write_text(json.dumps(data,indent=2))
 nd.finish()
except BaseException:
 traceback.print_exc()
 nd.finish(1)

