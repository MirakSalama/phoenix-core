import onnx as o,numpy as np,collections
g=o.load('../../../xdna1-camera/models/yolov8/DetectionModel_int.onnx').graph
cs={n.output[0]:o.numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type=='Constant'}
nodes=[n for n in g.node if n.op_type!='Constant']
src={z:n for n in nodes for z in n.output}
for n in nodes:
 if n.output[0]=='3530':break
 if n.op_type in ['Concat','Add','MaxPool','Resize'] and n.input[1] not in cs if len(n.input)>1 else n.op_type=='MaxPool':
  j=nodes.index(n);print(n.op_type,n.output[0],[(src[z].op_type,float(cs[src[z].input[1]]) if src[z].op_type=='DequantizeLinear' else '') for z in n.input if z in src],nodes[j+1].op_type)
