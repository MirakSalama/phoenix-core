from pathlib import Path
import os,sys,time,json,traceback,ctypes,importlib,hashlib
from registry import H,E,V,L,P
plan=int(sys.argv[1]);dest=Path(sys.argv[2])
sys.path[:0]=[str(E),str(L)]
os.environ.update(PHOENIX_MODEL_DIR=str(P/'Models'),PHOENIX_NPU_PROGRAMS=str(P/'App/cache/phoenix-portable-programs'),NPU_CHAT_X8_MODEL='lfm25-230m')
import npu_direct as nd,numpy as np,lfm25_x8_model as base,x16 as x
from tokenizers import Tokenizer
chat=importlib.import_module('010_lfm25_npu_chat')
power=importlib.import_module('019_npu_power_modes')
class Wide(base.X8Model):
 def __init__(self):
  self.prog=nd.Program(L/'decode4.xclbin',L/'decode4.bin')
  ck=base.BF16Checkpoint(base.MODEL/'model.safetensors')
  table=ck.map('model.embed_tokens.weight')
  self.table=nd.Buffer(table.size);self.table.write(table)
  self.weights=nd.Buffer(x.W_LEN)
  x.pack_weights(ck,self.weights.array)
  self.weights.to_device()
  self.inter=nd.Buffer(table.size)
  self.inter.write(table.reshape(8,2,8192,512).transpose(0,2,1,3))
  self.io=nd.Buffer(x.IO_LEN)
  self.caches=nd.Buffer(x.CACHES_LEN)
 def reset(self):
  self.position=0
  self.io.write(np.zeros(x.IO_LEN,dtype=x.bfloat16))
 def step(self,t):
  assert self.position<64
  self._set_token_aux(self.position,64)
  self.prog(self.weights,self.table.view(t*1024,1024),self.io,self.caches,self.caches.view(self.position*128,x.APPEND_LEN),self.inter)
  self.position+=1
  return int(self.io.from_device(x.SLOT(6,0),2).view(np.int32)[0])
def run():
 nd.require_phoenix()
 assert power.current_mode()=='performance'
 t=time.perf_counter()
 m=Wide() if plan==16 else base.X8Model(tiers=(64,))
 load=time.perf_counter()-t
 tok=Tokenizer.from_file(str(base.MODEL/'tokenizer.json'))
 report=power.xrt('examine','--report','aie-partitions')
 (dest/'start.log').write_text(report)
 assert str(os.getpid()) in report and 'Columns: [1, 2, 3, 4]' in report
 rows=[]
 for i,r in enumerate(json.loads((L/'results.json').read_text())['8'][:5]):
  m.reset()
  ids=tok.encode(chat.render_chat([dict(role='user',content=r['prompt'])]),add_special_tokens=False).ids
  t=time.perf_counter()
  for z in ids:y=m.step(z)
  first=time.perf_counter()
  out=[y]
  for _ in range(len(r['ids'])-1):out.append(m.step(out[-1]))
  end=time.perf_counter()
  assert out==r['ids'],(out,r['ids'])
  rows.append(dict(case=i,ids=out,ok=True,ms=(end-t)*1000,first_ms=(first-t)*1000,tps=(len(out)-1)/(end-first),calls=len(ids)+len(out)-1))
  if i==0 and plan==8:np.save(dest/'hidden.npy',m.hidden().copy().view('u2'))
 info=(ctypes.c_size_t*10)();info[0]=ctypes.sizeof(info)
 assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(info),info[0])
 assert power.current_mode()=='performance'
 (dest/'result.json').write_text(json.dumps(dict(tiles=plan,load_s=load,peak_mib=info[1]/2**20,rows=rows),indent=2))
 nd.finish()
try:run()
except BaseException:traceback.print_exc();nd.finish(1)

