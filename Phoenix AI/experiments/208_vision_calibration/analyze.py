exec(open('scan.py').read().split('for n in nodes:')[0])
cnt=collections.Counter()
for i,n in enumerate(nodes):
 if n.output[0]=='3530':break
 if n.op_type in ['QuantizeLinear','DequantizeLinear']:
  assert cs[n.input[2]]==0
  continue
 if n.op_type=='Conv':
  cnt['conv',src[n.input[0]].op_type,nodes[i+1].op_type]+=1
 elif n.op_type=='Mul':
  cnt['mul',tuple(src[z].op_type if z in src else 'const' for z in n.input)]+=1
 else:cnt[n.op_type]+=1
print(cnt)
print([(n.op_type,n.output[0],list(n.input)) for n in nodes[i-14:i+1]])
for n in nodes[:i]:
 if n.op_type=='Slice': print([cs[z] for z in n.input[1:]]);break
print([(z.name,list(z.dims)) for z in g.initializer[-6:]])
