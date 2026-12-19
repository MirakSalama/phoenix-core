"""Offline model lowering and image packing only. No CPU inference."""
from pathlib import Path
import numpy as np,sys,glob,hashlib,json
from PIL import Image,ImageOps
sys.path.insert(0,'parser')
import tflite as t,onnx as o
ident=np.arange(-128,128,dtype='i1')
def q(a):return np.rint(a).clip(-128,127).astype('i1')
def emit(name,layers,outputs,source):
 weights={}
 for j,row in enumerate(layers):
  for k,v in list(row.items()):
   if isinstance(v,np.ndarray):
    key=f'{k}_{j}'
    weights[key]=v
    row[k]='@'+key
 np.savez(name+'.npz',**weights)
 Path(name+'.json').write_text(json.dumps(dict(source=str(source),sha=hashlib.sha256(Path(source).read_bytes()).hexdigest(),layers=layers,outputs=outputs),indent=1))
 print(name,len(layers),len(weights))
def mobile():
 source=glob.glob('*.tflite')[0]
 m=t.Model.GetRootAsModel(Path(source).read_bytes(),0)
 g=m.Subgraphs(0)
 def params(i):
  x=g.Tensors(i).Quantization()
  return x.Scale(0),x.ZeroPoint(0)
 def array(i,dtype):
  v=g.Tensors(i)
  return m.Buffers(v.Buffer()).DataAsNumpy().view(dtype).reshape(v.ShapeAsNumpy())
 rows=[]
 for i in range(29):
  op=g.Operators(i);kind=m.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
  src=op.Inputs(0);dst=op.Outputs(0)
  if kind==1:
   assert i==27 and params(src)==params(dst)
   rows.append(dict(op='mean',inputs=[i],out=i+1));continue
  assert kind in [3,4]
  wt=op.Inputs(1)
  w=array(wt,'u1').astype('i4')-128
  b=array(op.Inputs(2),'i4').copy()
  a,az=params(src);s,wz=params(wt);v,vz=params(dst)
  assert (az==128 if i==0 else az==0)
  step=int(g.Tensors(src).Shape(1)//g.Tensors(dst).Shape(1))
  offset=128-wz
  if kind==4:w=w[0].transpose(2,0,1)
  else:b+=((w+offset).sum((1,2,3))*(128-az)).astype('i4')
  rows.append(dict(op='dw' if kind==4 else 'conv',inputs=[i],out=i+1,w=w.astype('i1'),b=b,step=step,scale=a*s/v,z=vz-128,offset=offset,pad=-128 if i else 0,lut=ident))
 emit('mobile',rows,[29],source)
def yolo():
 source='../../../xdna1-camera/models/yolov8/DetectionModel_int.onnx'
 g=o.load(source).graph
 c={n.output[0]:o.numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type=='Constant'}
 c.update({z.name:o.numpy_helper.to_array(z) for z in g.initializer})
 ns=[n for n in g.node if n.op_type!='Constant']
 src={n.output[0]:n for n in ns}
 def scale(n):
  assert c[n.input[2]]==0
  return float(c[n.input[1]])
 def weight(k):
  d=src[k];u=src[d.input[0]]
  return q(c[u.input[0]]/scale(u)),scale(d)
 rows=[]; scales={'172':scale(src['172'])}
 for i,n in enumerate(ns):
  if n.output[0]=='3530':break
  x=n.input[0];out=n.output[0];kind=n.op_type
  if kind=='Conv':
   w,ws=weight(n.input[1]);b,bs=weight(n.input[2])
   assert scales[x]>0
   unit=ws*scales[x]
   bias=np.rint(b.astype(float)*bs/unit).astype('i4')
   step=int(next(a.ints[0] for a in n.attribute if a.name=='strides'))
   j=i+1
   if ns[j].op_type=='Concat' or ns[j].op_type=='QuantizeLinear' and ns[j].input[0]!=out:
    cat=next(z for z in ns[j:] if z.op_type=='Concat' and out in z.input)
    dest=out;v=scale(ns[ns.index(cat)+1]);lut=ident
   else:
    v=scale(ns[j]);dest=ns[j+1].output[0];lut=ident
    if ns[j+2].op_type=='Add' and ns[j+2].input[1] in c:
     add,clip,mul,qq,dq,prod,qo,do=ns[j+2:j+10]
     r=ident.astype('f')*v
     gate=q(np.clip(r+c[add.input[1]],c[clip.input[1]],c[clip.input[2]])*c[mul.input[1]]/scale(qq))
     lut=q(r*gate*scale(dq)/scale(qo))
     dest=do.output[0]
   scales[dest]=scale(src[dest]) if src[dest].op_type=='DequantizeLinear' else v
   rows.append(dict(op='conv',inputs=[x],out=dest,w=w.transpose(0,2,3,1).copy(),b=bias,scale=unit/v,step=step,lut=lut))
  elif kind in ('Slice','Resize'):
   scales[out]=scales[x]
   row=dict(op=kind,inputs=[x],out=out)
   if kind=='Slice':row.update(lo=int(c[n.input[1]][0]),hi=int(c[n.input[2]][0]))
   else:assert list(c[n.input[2]])==[1,1,2,2]
   rows.append(row)
  elif kind in ('Concat','MaxPool') or kind=='Add' and n.input[1] not in c:
   j=i+1;dest=out
   if ns[j].op_type=='Concat':
    v=scale(ns[j+1])
   else:
    assert ns[j].op_type=='QuantizeLinear'
    v=scale(ns[j]);dest=ns[j+1].output[0]
   scales[dest]=v
   ratios=[scales[z]/v for z in n.input]
   rows.append(dict(op=kind,inputs=list(n.input),out=dest,ratios=ratios))
 assert sum(r['op']=='conv' for r in rows)==83
 emit('yolo',rows,['3152','3341','3530'],source)
mobile();yolo()
labels=Path('labels.txt').read_text().splitlines()
for case in ['dog','bus','zidane','goldfish','tabby','African_elephant','banana']:
 path=Path(case+'.jpg') if case in ('dog','bus','zidane') else next(Path('.').glob('*_'+case+'.JPEG'))
 im=Image.open(path).convert('RGB')
 np.save('mobile-'+case,(np.asarray(ImageOps.fit(im,(128,128))).astype('i2')-128).astype('i1'))
 np.save('yolo-'+case,q(np.asarray(ImageOps.pad(im,(640,640),color=(114,114,114)))*(64/255)))
np.savez('maps.npz',**{str(x):q(ident.astype(float)*x) for x in (.5,2.)},
         yolo=np.rint(2**20*np.exp(-np.arange(256)*.125)).astype('i4'),
         mobile=np.rint(2**20*np.exp(-np.arange(256)*.13083283603191376)).astype('i4'),
         sigmoid=np.rint(255/(1+np.exp(-ident.astype(float)*.125))).astype('u1'))

