"""204/207 joined Gemma text engine. Restore the validated packed banks only."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from registry import E
import npu_direct as nd
import gemma4_x8_model as x
import gemma4_x8_chat as api

BASE = E/'204_gemma_int8'
ROOT = BASE/'revisit'
sys.path.insert(0,str(BASE))
from layout import install
TABLE8 = 8*64*769*512


def restore(weights):
    plan=json.loads(Path(__file__).with_name('phase1.json').read_text())['gemma']
    folder=ROOT/'cache'/plan['bank']
    path=folder/'manifest.json'
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=plan['bindings'][path.relative_to(E.parent).as_posix()]:
        raise ValueError('Changed Gemma cache manifest')
    meta=json.loads(raw)
    a=weights[0].array
    spans=[a[:TABLE8+8*2048],a[x.TABLE_LEN+8*2048:],weights[1].array,weights[2].array]
    if meta['key']!=folder.name or meta['sizes']!=[s.nbytes for s in spans]:
        raise ValueError('Incompatible Gemma weight layout')
    for i,part in enumerate(spans):
        with (folder/f'{i}.bin').open('rb') as f:
            if f.readinto(part.view(np.uint8))!=part.nbytes or f.read(1):
                raise ValueError('Incorrect Gemma bank length')
        if hashlib.sha256(part.view(np.uint8)).hexdigest()!=meta['sha'][i]:
            raise ValueError('Incorrect Gemma bank checksum')
    # The fused body and selector share a single context. Keep vocabulary bases per lane.
    for lane in range(8):
        start=TABLE8+2048*lane+1536
        header=a[start:start+512].view(np.int32)
        header[32:40]=[x.OUTPUT,0,x.FFN,0,256,lane*32768,0,0]
        header[8:26:2]=[8,64*769,int(lane==0),0,0,0,0,0,0]
        header[9:26:2]=[0,1,int(lane==0),0,0,0,0,0,0]
    weights[0].to_device(0,TABLE8+8*2048)
    start=x.TABLE_LEN+8*2048
    weights[0].to_device(start,weights[0].count-start)
    for bank in weights[1:]:
        bank.to_device()


# The worker process is dedicated to this single model and only installs the layout once.
install(x,False,True)


class Joined(x.X8Gemma4):
    def __init__(self):
        self.capacity=256
        self.tiers=(256,)
        self.config=json.loads((x.MODEL/'config.json').read_text(encoding='utf8'))
        cfg=self.config['text_config']
        self.program=nd.Program(ROOT/'fused/twenty.xclbin')
        body=self.program.entry(ROOT/'fused/twenty.bin')
        head=self.program.entry(ROOT/'select/twenty.bin')
        def select(*args):
            body(*args)
            head(*args)
        self.entries={(256,False):body,(256,True):select}
        self.weights=tuple(nd.Buffer(length) for length in x.W_LEN)
        restore(self.weights)
        self.io,self.kv=nd.Buffer(x.IO_LEN),nd.Buffer(x.KV_LEN)
        ck=x.BF16Checkpoint(x.MODEL/'model.safetensors')
        self.table=ck.map(x.PREFIX+'embed_tokens.weight')
        self.ple_table=ck.map(x.PREFIX+'embed_tokens_per_layer.weight')
        self.ple_rows=self.io.array[x.PLE_BASE:].reshape(x.LAYERS,x.OBJ)
        self.ple_rows[:,:x.PLE]=ck.map(x.PREFIX+'per_layer_projection_norm.weight')
        self.pad=cfg['pad_token_id']
        self.placeholders={self.config.get(m+'_token_id') for m in ('image','audio','video')}
        self.phases=self._phases(cfg['rope_parameters'])
        self.reset()


class JoinedChat(api.FusedChat):
    def __init__(self):
        self.template=api.load_template()
        self.tokenizer=Tokenizer.from_file(str(x.MODEL/'tokenizer.json'))
        self.model=Joined()
        self.capacity=self.model.capacity
        self.eos_ids=frozenset(self.model.config['eos_token_id'])
        self.bos_token=self.tokenizer.id_to_token(self.model.config['text_config']['bos_token_id'])
        self.consumed=[]
