"""16-tile adapter preserved from 209."""
import numpy as np, npu_direct as nd, lfm25_x8_model as base, x16 as x
from registry import L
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
