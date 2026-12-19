import sys,os,time,json,traceback,ctypes
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worker as w
from worker import h,e,x,nd,np,install
import gemma4_x8_chat as api
tag=sys.argv[1]
def memory():
 p=(ctypes.c_size_t*10)();p[0]=ctypes.sizeof(p)
 assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(p),p[0])
 return round(p[1]/2**20)
def setup():
 w.raw=install(x,False,True)
 orig=x._pack_layer
 def pack(i,ck,dst,ple):
  x._pack_layer=orig
  try:w.convert(i,ck,dst,ple)
  finally:x._pack_layer=pack
  head=x.head_size(i);own=int(x.owner(i)==i);ff=x.width(i);r=ff//8
  ins=[8,(head+own*head//4)*3//2+1+int(head==512 and own),2+2*head//512+512,head//64*97+1,9+3*r+r//256,ff//512*97+1,201,98,6]
  for k,lane in enumerate(dst.reshape(8,-1)):
   meta=lane[1536:2048].view(np.int32)
   meta[8:26:2]=ins
   meta[9:26:2]=[0,own,1+int(own and k==0)*2*head//512,1,(r+511)//512,1,1,1,1]
   meta[32:40]=[x.kind(i),own,ff,0,256,0,int(i==0),0]
 x._pack_layer=pack
 nd.program_variant=lambda *args:(h/'body.xclbin',h/'body.bin')
def main():
 if tag in ('fast','byte'):setup()
 else:os.environ['PHOENIX_NPU_PROGRAMS']=str(x.MODEL/'npu-programs')
 t=time.perf_counter()
 chat=api.FusedChat(status=lambda *a:None,tiers=(256,))
 m=chat.model
 timing=[0.,0.,0,0]
 if tag in ('fast','byte'):
  body=m.entries[256,False]
  selector='head'
  if tag=='byte':
   selector='byte'
   # Match compiled body offsets. The unused half of the old table stays reserved.
   ck=x.BF16Checkpoint(x.MODEL/'model.safetensors')
   m.table=ck.map(x.PREFIX+'embed_tokens.weight')
   bank=m.weights[0].array
   offset=0
   for start in range(0,x.VOCAB,512):
    scales,payload=w.matrix(m.table[start:start+512],1536)
    bank[offset:offset+512]=scales
    bank[offset+512:offset+769*512]=payload
    offset+=769*512
   assert offset==8*64*769*512
   bank[offset:offset+8*2048]=bank[x.TABLE_LEN:x.TABLE_LEN+8*2048]
   m.weights[0].to_device(0,offset+8*2048)
  head=nd.Program(h/(selector+'.xclbin'),h/(selector+'.bin'))
  def step(*args):
   t=time.perf_counter()
   body(*args)
   q=time.perf_counter()
   head(*args)
   timing[0]+=q-t;timing[1]+=time.perf_counter()-q;timing[2]+=1
  m.entries[256,True]=step
 report=dict(tag=tag,load=time.perf_counter()-t,weights=sum(y.array.nbytes for y in m.weights),rows=[],timing=timing)
 print('loaded',report['load'],report['weights'],flush=True)
 cases=json.loads((e/'203_inventory/cases.json').read_text())
 cases+=[['A delivery was scheduled for Monday at noon. Correction: it now arrives on Friday at 3 PM. Reply with just the updated day and time.',18],['A box holds 6 packs of 4 pens. We sell 7 pens. How many pens remain? Answer with just the number.',12],['Sort these amounts from smallest to largest: 81, 9, 17, 45. Return only the sorted list.',24]]
 for i,(prompt,cap) in enumerate(cases):
  chat.consumed.clear();m.reset()
  t=time.perf_counter()
  row=chat.respond([{'role':'user','content':prompt}],cap)
  assert row['device']=='Phoenix NPU1'
  row.update(seconds=time.perf_counter()-t,prompt=prompt)
  report['rows'].append(row);report['peak']=memory()
  (h/(tag+'.json')).write_text(json.dumps(report,indent=2))
  print(i,row['decode_tokens_per_s'],repr(row['response'][:75]),flush=True)
  if i==0 and 'Paris' not in row['response']:raise ValueError('first answer failed')
 nd.finish()
try:main()
except BaseException:traceback.print_exc();nd.finish(1)
