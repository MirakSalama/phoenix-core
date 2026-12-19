"""Read LFM2.5-230M GGUF tensors into the native packer's BF16 layout at load time."""
from pathlib import Path
import numpy as np
import gguf
from ml_dtypes import bfloat16

NAMES = {
    'token_embd':'embed_tokens','token_embd_norm':'embedding_norm',
    'attn_norm':'operator_norm','ffn_norm':'ffn_norm',
    'shortconv.conv':'conv.conv','shortconv.in_proj':'conv.in_proj','shortconv.out_proj':'conv.out_proj',
    'attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj',
    'attn_output':'self_attn.out_proj','attn_k_norm':'self_attn.k_layernorm','attn_q_norm':'self_attn.q_layernorm',
    'ffn_gate':'feed_forward.w1','ffn_up':'feed_forward.w3','ffn_down':'feed_forward.w2'
}
class GGUFCheckpoint:
    def __init__(self,path):
        self.reader=gguf.GGUFReader(Path(path))
        for key,value in {'general.architecture':'lfm2','lfm2.block_count':14,'lfm2.embedding_length':1024,
                          'lfm2.feed_forward_length':2560,'lfm2.attention.head_count':16,
                          'lfm2.rope.freq_base':1000000,'lfm2.vocab_size':65536,'lfm2.shortconv.l_cache':3}.items():
            if self.reader.fields[key].contents()!=value: raise ValueError(key)
        self.tensors={}
        self.used=set()
        for t in self.reader.tensors:
            key,ext=t.name.rsplit('.',1)
            prefix='model.'
            if key.startswith('blk.'):
                _,index,key=key.split('.',2)
                prefix+=f'layers.{index}.'
            name=prefix+NAMES[key]+'.'+ext
            if name in self.tensors or ext!='weight': raise ValueError(t.name)
            self.tensors[name]=t
        if len(self.tensors)!=132: raise ValueError('unexpected tensor count')
    def map(self,name):
        t=self.tensors[name]
        dims=tuple(int(i) for i in t.shape[::-1])
        if name.endswith('conv.conv.weight'):dims=(1024,1,3)
        data=t.data.reshape(-1,t.data.shape[-1])
        out=np.empty(dims,dtype=bfloat16)
        dest=out.reshape(-1,dims[-1])
        for i in range(0,len(data),512):
            values=gguf.dequantize(data[i:i+512],t.tensor_type)
            if values.shape!=dest[i:i+512].shape or not np.isfinite(values).all(): raise ValueError(name)
            dest[i:i+512]=values
        self.used.add(name)
        return out
    load=map
