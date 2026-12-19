"""Route either verified model file to the calibrated direct program."""
from registry import H,E,P,TEXT,VISION,L,V,sha,identify
import json,sys,subprocess as sp,time
sys.path.insert(0,str(E/'207_phoenix_core'))
import core
def bindings(model):
 common=[H/'registry.py',H/'calibrate.py',core.p.PYTHON,core.p.XRT,E/'npu_direct.py']
 if model=='lfm':
  root=P/'App/cache/phoenix-portable-programs'
  inputs=[TEXT,TEXT.with_name('tokenizer.json'),H/'text_device.py',E/'lfm25_x8_model.py',E/'lfm25_x8.py',L/'x16.py',L/'decode4.bin',L/'decode4.xclbin',L/'results.json',*root.glob('*64.*'),*root.glob('decode-64-*')]
 else:inputs=[VISION,V/'device.py',V/'yolo.npz',V/'yolo.json',V/'maps.npz',V/'yolo-bus.npy',*[V/(name+suffix) for name in ('sixteen','twenty') for suffix in ('.bin','.xclbin')]]
 return {str(p.relative_to(E.parent)) if p.is_relative_to(E.parent) else p.name:sha(p) for p in inputs+common}
def freeze(model):
 src=H/(model+'-plan.json')
 data=json.loads(src.read_text())
 data.update(bindings=bindings(model),mode='performance')
 tmp=src.with_suffix('.pending')
 tmp.write_text(json.dumps(data,indent=1))
 tmp.replace(src)
def route(path):
 spec=identify(path)
 model=spec['model']
 plan=json.loads((H/(model+'-plan.json')).read_text())
 if plan['model']!=model or plan.get('mode')!='performance' or plan['selected'] not in spec['tiles'] or plan['bindings']!=bindings(model):
  raise ValueError('Runtime or data changed, recalibrate')
 return model,plan['selected'],plan['performance'][str(plan['selected'])]
if __name__=='__main__':
 from pathlib import Path
 model,t,reference=route(Path(sys.argv[1]))
 print(model,t,flush=True)
 if '--run' in sys.argv:
  dest=H/'replays'/str(time.time_ns())
  dest.mkdir(parents=True)
  args=[H/'text_device.py',str(t),dest] if model=='lfm' else [V/'device.py','yolo',str(t),dest,'bus']
  with core.performance(),(dest/'run.log').open('w') as log:
   sp.run([core.p.PYTHON,'-B',*args],stdout=log,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW,timeout=85,check=True)
  key='ids' if model=='lfm' else 'sha'
  assert [x[key] for x in json.loads((dest/'result.json').read_text())['rows']]==[x[key] for x in reference['rows']]
