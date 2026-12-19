"""Content-based dispatch to verified fixed exports. Never interpret model-supplied code."""
from pathlib import Path
import sys,os,hashlib,json,struct
H=Path(__file__).resolve().parent
E=H.parent
V=E/'208_vision_calibration'
L=E/'066_lfm16'
P=E.parent/'dist/Phoenix-AI-Portable-win-x64'
TEXT=P/'Models/lfm25-230m/model.safetensors'
VISION=(E.parents[1]/'xdna1-camera/models/yolov8/DetectionModel_int.onnx').resolve()
def sha(f):
 with f.open('rb') as stream:
  h=hashlib.sha256()
  for part in iter(lambda:stream.read(1048576),b''):h.update(part)
  return h.hexdigest()
def topology(m):
 names={'':''}
 graph=m.graph
 def new(name):
  if not name or name in names:raise ValueError('Invalid tensor '+name)
  names[name]='v'+str(len(names))
  return names[name]
 for x in graph.input:x.name=new(x.name)
 for x in graph.initializer:
  if x.external_data:raise ValueError('External weights')
  x.name=new(x.name)
 for n in graph.node:
  n.name=''
  for j,x in enumerate(n.input):n.input[j]=names[x]
  for j,x in enumerate(n.output):n.output[j]=new(x)
 for x in list(graph.output)+list(graph.value_info):x.name=names[x.name]
 graph.name=''
 return hashlib.sha256(m.SerializeToString(deterministic=True)).hexdigest()
def identify(path):
 with path.open('rb') as f:
  size=int.from_bytes(f.read(8),'little')
  if 0<size<16000000 and f.read(1)==b'{':
   f.seek(8);meta=json.loads(f.read(size))
   if meta.get('model.embed_tokens.weight',{}).get('shape')!=[65536,1024]:raise ValueError('Unsupported embedding shape')
   digest=sha(path)
   if digest!=sha(TEXT):raise ValueError('Unverified LFM checkpoint')
   return dict(model='lfm',tiles=[8,16],sha=digest)
 import onnx
 m=onnx.load(path,load_external_data=False)
 if sha(VISION)!=json.loads((V/'yolo.json').read_text())['sha']:raise ValueError('Reference changed')
 base=onnx.load(VISION,load_external_data=False)
 ops={n.op_type for n in base.graph.node}
 for n in m.graph.node:
  if n.op_type not in ops:raise ValueError('Unsupported '+n.op_type+' at '+n.name)
 if topology(m)!=topology(base):raise ValueError('Graph, quantization or weights differ from verified export')
 return dict(model='yolo',tiles=[16,20],sha=sha(path),operators=sorted(ops))
if __name__=='__main__':
 import onnx
 d=H/'inputs';d.mkdir(exist_ok=True)
 graph=onnx.load(VISION)
 for j,n in enumerate(graph.graph.node):n.name='op'+str(j)
 graph.graph.name='review'
 onnx.save(graph,d/'renamed.bin')
 assert identify(d/'renamed.bin')['model']=='yolo'
 for reason in ('unsupported','changed'):
  bad=onnx.load(VISION)
  if reason=='unsupported':bad.graph.node[0].op_type='Unknown208'
  else:bad.graph.initializer[0].raw_data=b'bad'
  f=d/'negative.onnx';onnx.save(bad,f)
  try:identify(f)
  except ValueError as e:print(reason,e)
  else:raise AssertionError(reason)
  f.unlink()
 print('positive',identify(TEXT)['model'],identify(VISION)['model'])
