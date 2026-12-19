import sys,glob
sys.path.insert(0,'parser')
import tflite as t
m=t.Model.GetRootAsModel(open(glob.glob('*.tflite')[0],'rb').read(),0)
g=m.Subgraphs(0)
def q(j):
 a=g.Tensors(j);b=a.Quantization()
 return list(a.ShapeAsNumpy()),b.Scale(0),b.ZeroPoint(0)
for i in range(g.OperatorsLength()):
 op=g.Operators(i); print(i,m.OperatorCodes(op.OpcodeIndex()).BuiltinCode(),[q(j)[-1] for j in op.InputsAsNumpy()],q(op.Outputs(0)))
