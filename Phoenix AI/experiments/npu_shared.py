"""Verified short-session NPU decoders. Use only in an exclusive batch worker."""
import hashlib
import json
from pathlib import Path
import numpy as np
import npu_direct as nd

ASSETS = Path(__file__).with_name("npu_cohorts")


def eligible(name, model_dir, lengths, budget):
    if name not in ("lfm230", "lfm3") or len(lengths) != 4 or len(set(lengths)) != 1:
        return False
    if not 0 < lengths[0] <= 64 - budget or budget < 1:
        return False
    try:
        hashes = json.loads((ASSETS / "manifest.json").read_text())[name]
        programs = ["decode", "head"] if name == "lfm3" else ["decode"]
        for path in [model_dir/"tokenizer.json", model_dir/"model.safetensors",
                     *(ASSETS/f"{name}-{p}.{ext}" for p in programs for ext in ("bin","xclbin"))]:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[path.name]:
                    return False
        return True
    except (OSError, KeyError, ValueError, TypeError):
        return False


def program(key):
    return nd.Program(ASSETS/(key+".xclbin"), ASSETS/(key+".bin"))


class Shared230:
    # 080 device ABI. Each attention object contains four independent positions.
    def __init__(self, model):
        import lfm25_x8 as x
        if x.WIDE or x.PAUX(0) != 57856 or x.PEMB(0) != 125440:
            raise ValueError("Incompatible LFM input layout")
        self.model = model
        self.run = program("lfm230-decode")
        self.io = nd.Buffer(260608)
        self.cache = nd.Buffer(1797120)
        self.io.array.fill(0)
        self.io.to_device()

    def step(self, pos, tokens):
        import lfm25_x8 as x
        from lfm25_x8_model import rotary
        cos, sin = rotary(pos)
        aux = self.io.array[x.PAUX(0):x.PAUX(4)].reshape(4,512)
        aux[:,:64], aux[:,64:128] = cos, sin
        aux[:,128:132] = np.array([pos,64],np.int32).view(x.bfloat16)
        self.io.to_device(x.PAUX(0),2048)
        table = self.model.table
        self.io.write(table.array.reshape(65536,1024)[list(tokens)],x.PEMB(0))
        self.run(self.model.weights,self.io,self.cache,self.cache.view(pos*512,1731456),table)
        return self.io.from_device(x.SLOT(6,0),8).view(np.int32).tolist()


class Shared3:
    # 081 device ABI. Only this single-use child owns the in-memory weights.
    def __init__(self, model):
        import lfm3_x8_model as x
        if x.IO_LEN != 227840 or x.ROW_BASE != 225792:
            raise ValueError("Incompatible LFM3 input layout")
        self.model = model
        self.io = nd.Buffer(4*x.IO_LEN+5632)
        self.kv = nd.Buffer(4*1441792)
        self.head = program("lfm3-head")
        self.run = program("lfm3-decode")
        self.io.array.fill(0)
        self.io.array[4*x.IO_LEN:] = x.silu_table()
        self.io.to_device()
        for (bank,offset),kind in zip(x.LAYERS,x.KINDS,strict=True):
            parts = x.segments(kind)
            for core in range(8):
                start = offset + core*sum(parts) + sum(parts[:3])
                flat = model.weights[bank].array[start:start+parts[3]]
                matrix = flat.reshape(256,7680)
                # Two contiguous transfers per core, with native accumulation order.
                flat[:] = np.concatenate((matrix[:,:3584].ravel(),matrix[:,3584:].ravel()))
            model.weights[bank].to_device(offset,8*sum(parts))

    def step(self, pos, tokens):
        import lfm3_x8_model as x
        self.io.array[:256] = self.model.phases[pos]
        self.io.array[256:262] = np.asarray([pos,32,self.model.blocked_token+1],np.int32).view(x.bfloat16)
        self.io.to_device(0,262)
        for lane,token in enumerate(tokens):
            self.io.write(self.model.table[token],lane*x.IO_LEN+x.ROW_BASE)
        append = self.kv.view(pos*256,5751040)
        for run in (self.run,self.head):
            run(*self.model.weights,self.io,self.kv,append)
        return self.io.from_device(x.slot(7,0),8).view(np.int32).tolist()


def generate(chat, inputs, limit, decoder):
    streams = [[] for _ in range(4)]
    done = [False]*4
    width = chat.tokenizer.get_vocab_size()
    position = 0
    def advance(tokens):
        nonlocal position
        if position >= 64 or len(tokens)!=4 or any(not 0<=t<width for t in tokens):
            raise ValueError("Invalid NPU batch")
        values = decoder.step(position,tokens)
        if len(values)!=4 or any(not 0<=t<width for t in values):
            raise RuntimeError("Invalid NPU result")
        position += 1
        return values
    for tokens in zip(*inputs,strict=True):
        values = advance(tokens)
    for step in range(limit):
        for lane,t in enumerate(values):
            done[lane] |= chat.is_eos(t)
            if not done[lane]:
                streams[lane].append(t)
        if all(done) or step+1==limit:
            break
        values = advance([0 if done[i] else t for i,t in enumerate(values)])
    return streams,done
