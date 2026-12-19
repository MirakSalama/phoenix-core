"""Resident 214 language state, 215 vision. No model code or fixtures from user input."""
import hashlib
import sys
from time import perf_counter
import numpy as np
from ml_dtypes import bfloat16
from registry import E

sys.path[:0] = [str(E/'214_lfm2_vl'),str(E/'215_vl_reuse')]


def encoder(tiles):
    from visual215 import Vision
    net = Vision(tiles)

    def project(job):
        rgb = np.load(job['pixels'],allow_pickle=False)
        if rgb.dtype!=np.uint8 or rgb.shape!=(256,256,3):
            raise ValueError('Expected 256 square RGB')
        net.calls = 0
        start = perf_counter()
        x = net.patches(rgb)
        for i in range(12):
            x = net.block(x,i)
        vectors = net.project(net.ln(x,'post_layernorm'))
        elapsed = perf_counter()-start
        raw = vectors.view(np.uint16)
        if net.calls!=909 or raw.shape!=(64,1024):
            raise RuntimeError('Unexpected 215 projection layout')
        np.save(job['target'],raw,allow_pickle=False)
        return dict(sha=hashlib.sha256(raw.tobytes()).hexdigest(),calls=net.calls,ms=elapsed*1000)
    return project


def decoder():
    from device import VL
    model = VL()
    features = last = None
    def answer(job):
        nonlocal features,last
        if 'features' in job:
            raw = np.load(job['features'],allow_pickle=False)
            if (raw.shape!=(64,1024) or raw.dtype!=np.uint16 or
                    hashlib.sha256(raw.tobytes()).hexdigest()!=job['digest']):
                raise ValueError('Invalid image handoff')
            features = raw.view(bfloat16)
        if features is None:
            raise ValueError('An image is required')
        first = job.get('reset',False)
        prompt = job['prompt']
        if first:
            model.reset()
            marker = '<|image_start|>'+'<image>'*64+'<|image_end|>'
            prefix = '<|startoftext|><|im_start|>user\n'+marker
            ids = []
        else:
            if last is None:
                raise ValueError('No prior visual turn')
            # The final generated token has not yet passed through the decoder.
            ids = [7] if last==7 else [last,7]
            prefix = '\n<|im_start|>user\n'
        ids += model.tok.encode(prefix+prompt+'<|im_end|>\n<|im_start|>assistant\n',
                                add_special_tokens=False).ids
        if ids.count(396)!=(64 if first else 0):
            raise ValueError('Image slot count mismatch')
        reused = model.position
        if reused+len(ids)+job['limit']>model.capacity:
            raise ValueError('Image, conversation and answer must fit in 256 positions')
        row = model.answer(ids,features if first else None,job['limit'])
        last = row['ids'][-1]
        return dict(ids=row['ids'],text=row['text'],stopped_on_eos=last==7,
                    input_tokens=len(ids),cache_read_tokens=reused,positions=row['positions'],
                    first_ms=row['first_ms'],ms=row['wall_ms'],decode_tps=row['decode_tps'])
    return answer
