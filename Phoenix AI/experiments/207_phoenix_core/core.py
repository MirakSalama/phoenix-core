from pathlib import Path
import importlib,sys,subprocess as sp,json,time,os,statistics as st,hashlib
from contextlib import contextmanager
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
p=importlib.import_module('019_npu_power_modes')
def switch(mode):
 if p.current_mode()==mode:return
 try:p.set_mode(mode)
 except RuntimeError:
  time.sleep(3)
  if p.current_mode()!=mode:raise
 time.sleep(5)
 if p.current_mode()!=mode:raise RuntimeError('Power mode drift')
@contextmanager
def performance():
 initial=p.current_mode()
 print('initial',initial,flush=True)
 if 'No hardware contexts running' not in p.xrt('examine','--report','aie-partitions'):raise RuntimeError('NPU busy')
 try:
  switch('performance')
  yield
 finally:
  switch(initial)
  print('restored',p.current_mode(),flush=True)
def launch(model,tiles,dest,cases):
 dest.mkdir(exist_ok=True,parents=True)
 with (dest/'worker.log').open('w') as log:
  res=sp.run([p.PYTHON,'-B','-X','utf8',H/'device.py',model,str(tiles),dest,*cases],stdout=log,stderr=sp.STDOUT,timeout=95,creationflags=sp.CREATE_NO_WINDOW)
 if res.returncode:raise RuntimeError((dest/'worker.log').read_text()[-550:])
 data=json.loads((dest/'result.json').read_text())
 if len(data['rows'])!=len(cases) or not all(r['ok'] for r in data['rows']):raise ValueError('reference mismatch')
 return data
def signature(model):
 files=[H/'core.py',H/'device.py',H.parent/'npu_direct.py',p.PYTHON,p.XRT]
 if model=='vision':
  files.extend(H/f for f in ['sixteen.bin','sixteen.xclbin','twenty.bin','twenty.xclbin','patches.npz','weights.h','math.cc'])
  files.append(H.parent/'206_restoration/noise-int8.npz')
 elif model=='gemma':
  base=H.parent/'204_gemma_int8'
  root=base/'revisit'
  files.extend(root/f for f in ['bench.py','joined.py'])
  files.extend(base/f for f in ['byte.json','layout.py','worker.py','full.py'])
  files.extend(H.parent/f for f in ['gemma4_x8_chat.py','gemma4_x8_model.py','162_int8/pack.py'])
  files.extend(p.PORTABLE/'Models/gemma4-e2b'/f for f in ['config.json','tokenizer.json','model.safetensors'])
  for name in ['16','twenty']:
   files.extend(root/f for f in ['fused/'+name+'.xclbin','fused/'+name+'.bin','select/'+name+'.bin','body/'+name+'.bin'])
 else:raise ValueError('No direct NPU adapter')
 key=hashlib.sha256(b'Phoenix NPU1/performance')
 for f in files:
  stat=f.stat()
  key.update(repr((str(f),stat.st_size,stat.st_mtime_ns)).encode())
  if stat.st_size<32*1024**2:key.update(f.read_bytes())
 return key.hexdigest()

def decide(pairs):
 if len(pairs)<5:raise ValueError('Need five matched trials')
 gains=[]
 for a,b in pairs:
  if not (a['ok'] and b['ok'] and a['case']==b['case'] and (a.get('sha') or a.get('ids'))==(b.get('sha') or b.get('ids'))):
   raise ValueError('Output mismatch')
  gains.append(1-b['ms']/a['ms'])
 median=st.median(gains)
 mad=st.median(abs(v-median) for v in gains)
 return dict(tiles=16 if median>=.05 and median>3*mad and min(gains)>0 else 20,median_saving=median,mad=mad)
def summarize(model,folder,key):
 runs={t:[json.loads((folder/f'{i}-{t}'/'result.json').read_text()) for i in range(5)] for t in (20,16)}
 result=dict(model=model,key=key,path=folder.name,scenarios={})
 scenarios={'short':0,'mixed':1} if model=='gemma' else {'small':2,'full':1}
 for scenario,index in scenarios.items():
  pairs=[]
  for i in range(5):
   pair=[]
   for t in (20,16):
    block=runs[t][i]
    if block['model']!=model or block['tiles']!=t:raise ValueError('Invalid measurements')
    pair.append(block['rows'][index])
   pairs.append(pair)
  stats=decide(pairs)
  for j,t in enumerate([20,16]):
   rows=[pair[j] for pair in pairs]
   stats[str(t)]=dict(mean_ms=st.mean(r['ms'] for r in rows),median_ms=st.median(r['ms'] for r in rows))
   if model=='gemma':stats[str(t)]['median_decode']=st.median(v['tps'] for v in rows)
  result['scenarios'][scenario]=stats
 for t,blocks in runs.items():
  result[str(t)]=dict(load_s=st.median(v['load_s'] for v in blocks),peak_mib=max(v['peak_mib'] for v in blocks))
 return result
def calibrate(model,folder,key):
 for i,k in enumerate(['0','5','6','7','1']):
  for tiles in ([20,16] if i%2==0 else [16,20]):
   launch(model,tiles,folder/f'{i}-{tiles}',['0',k] if model=='gemma' else ['0','0','small'])
 if signature(model)!=key:raise RuntimeError('Model or runtime changed')
 return summarize(model,folder,key)
def scenario_for(model,path):
 if model=='gemma':
  return 'short' if len(path.read_text(encoding='utf8').encode('utf8'))<=64 else 'mixed'
 import numpy as np
 a=np.load(path,allow_pickle=False,mmap_mode='r')
 if a.shape not in ((16,4,16,16),(80,4,16,16)) or a.dtype!=np.int8:raise ValueError('Expected 16 or 80 packed INT8 patches')
 return 'small' if len(a)==16 else 'full'
def select(model,force=False):
 key=signature(model)
 cache=H/(model+'-profile.json')
 if not force and cache.exists():
  try:
   saved=json.loads(cache.read_text())
   if saved['key']==key and saved['model']==model and set(saved['scenarios'])==({'short','mixed'} if model=='gemma' else {'small','full'}) and all(v['tiles'] in (16,20) for v in saved['scenarios'].values()):return saved
  except (ValueError,KeyError,TypeError):pass
 folder=H/'runs'/f'{model}-{time.time_ns()}'
 result=calibrate(model,folder,key)
 pending=folder/'profile.json'
 pending.write_text(json.dumps(result,indent=2))
 pending.replace(cache)
 return result
def main():
 import argparse,shutil
 parser=argparse.ArgumentParser()
 parser.add_argument('model',choices=['gemma','vision','both'])
 parser.add_argument('--refresh',action='store_true')
 parser.add_argument('--input',help='UTF-8 prompt file or packed NPY batch')
 args=parser.parse_args()
 if args.input and args.model=='both':parser.error('Select a single model')
 with performance():
  for m in (['vision','gemma'] if args.model=='both' else [args.model]):
   if args.input:scenario=scenario_for(m,Path(args.input))
   result=select(m,args.refresh)
   print(result,flush=True)
   assert select(m)==result
   if args.input:
    dest=H/'runs'/f'infer-{time.time_ns()}'
    dest.mkdir(parents=True)
    shutil.copyfile(args.input,dest/('prompt.txt' if m=='gemma' else 'input.npy'))
    row=launch(m,result['scenarios'][scenario]['tiles'],dest,['input'])['rows'][0]
    print(row.get('answer',dest/'output.npy'))
if __name__=='__main__':main()
