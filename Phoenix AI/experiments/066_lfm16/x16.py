"""Eight-core LFM2.5 programs for the Phoenix NPU.

Each program uses eight compute tiles (two per column, rows 2-3). Core k owns
output slice k of every projection and receives one private shim DMA stream:
activations, then its pre-packed weight slice, then any state. Recurrent
convolution channels and attention heads are partitioned the same way, so
most work stays local to a core. Where a full vector is needed, the stage
outputs go to a DDR scratch buffer (`io`) and the next stage gathers them.
Every layer and the vocabulary head run the same core program: a header
object at the start of each weight stream selects recurrent, attention or
head work. One XRT submission runs a whole token: 14 layers (four stages
each) and the head, sequenced by the runtime DMA program.

A second program, prefill_design(), runs PB = 4 prompt tokens per weight
pass (kernels/x8/x8p_core.cc) on the same weights, conv states and caches.
experiments/010_handoff.md explains the whole engine and its constraints.

`io` layout, in BF16 elements:
  [0:512)       token aux: cos(64) | sin(64) | int32 past length |
                int32 KV block count
  SLOT(s, k)    stage s output of core k, 512 elements each
  SLOT(5, k)    vocabulary candidates, SLOT(6, 0) the selected id
  STATE(i, k)   conv state of recurrent layer i, core k
  PAUX(t)       batched prompt: token t's aux object
  PSLOT(s,t,k)  batched prompt: stage s output of token t, core k
  PEMB(t)       batched prompt: token t's embedding row (staged by the host)
"""

import hashlib
import os
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

if not os.environ.get("PHOENIX_NPU_PROGRAMS"):
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import (Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime,
                          TaskGroup, Worker)
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    from aie.iron.kernel import ExternalFunction
    from aie.utils import config

KDIR = Path(__file__).resolve().parent.parent / "kernels" / "x8"
# IRON's disk cache keys on the generator and compile kwargs, not on kernel
# source contents, so every design tag carries a digest of the sources.
KVER = hashlib.sha1(b"".join(p.read_bytes() for p in sorted(KDIR.glob("*.*")))).hexdigest()[:10]
CORES = 16
OBJ = 512
HIDDEN = 1024
MODEL_ID = os.environ.get("NPU_CHAT_X8_MODEL", "lfm25-230m")
if MODEL_ID not in ("lfm25-230m", "lfm25-350m"):
    raise ValueError(f"Unsupported eight-core checkpoint {MODEL_ID!r}")
WIDE = MODEL_ID == "lfm25-350m"
FFN = 4608 if WIDE else 2560
FFN_ROWS = FFN // CORES
FFN_OBJECTS = (FFN_ROWS + OBJ - 1) // OBJ
VOCAB = 65536
VOCAB_ROWS = VOCAB // CORES
MAX_CAPACITY = 4096
MODE_RECURRENT, MODE_ATTENTION, MODE_HEAD = 0, 1, 2
KINDS = ("conv", "conv", "attention", "conv", "attention", "conv",
         "attention", "conv", "attention", "conv", "attention", "conv",
         "attention", "conv")
if WIDE:
    KINDS = ("conv", "conv", "attention", "conv", "conv", "attention",
             "conv", "conv", "attention", "conv", "attention", "conv",
             "attention", "conv", "attention", "conv")
CONV_LAYERS = KINDS.count("conv")
ATT_LAYERS = KINDS.count("attention")


def SLOT(stage, core):
    return 512 + (stage - 1) * CORES * OBJ + core * OBJ


def STATE(conv_index, core):
    return SLOT(7, 0) + (conv_index * CORES + core) * OBJ


PB = 4  # prompt tokens per batched weight pass (x8p_core.cc)
PREFILL_BATCH = 2 if WIDE else PB


def PAUX(token):
    """Batched prompt: aux object of token t of the batch."""
    return STATE(CONV_LAYERS, 0) + token * OBJ


def PSLOT(stage, token, core):
    """Batched prompt: stage output of token t, core k."""
    return PAUX(PB) + ((stage - 1) * PB + token) * CORES * OBJ + core * OBJ


def PEMB(token):
    """Batched prompt: the token's embedding row, staged by the host."""
    return PSLOT(5, 0, 0) + token * HIDDEN


FFN_IO = PEMB(PB)
WIDE_PREFILL_IO = FFN_IO + CORES * FFN_OBJECTS * OBJ
IO_LEN = WIDE_PREFILL_IO + PREFILL_BATCH * CORES * FFN_OBJECTS * OBJ if WIDE else FFN_IO


def _ffn_slot(core):
    return FFN_IO + core * FFN_OBJECTS * OBJ if WIDE else SLOT(3, core)


# Per-core weight stream lengths: gamma, header object, projection rows, then
# the shared stage 2-4 weights.
REC_ROWS, ATT_ROWS = 192, 192
REC_S1 = HIDDEN + OBJ + REC_ROWS * HIDDEN
ATT_S1 = HIDDEN + OBJ + ATT_ROWS * HIDDEN
S2_LEN = 64 * HIDDEN
S3_LEN = HIDDEN + FFN_ROWS * 2 * HIDDEN
S4_LEN = 64 * FFN
REC_CORE = REC_S1 + S2_LEN + S3_LEN + S4_LEN
ATT_CORE = ATT_S1 + S2_LEN + S3_LEN + S4_LEN
HEAD_CORE = HIDDEN + OBJ


def _weight_offsets():
    """Start of each layer's (and the head's) eight core slices in the packed
    weight buffer."""
    offsets, off = [], 0
    for kind in KINDS:
        offsets.append(off)
        off += CORES * (ATT_CORE if kind == "attention" else REC_CORE)
    return offsets, off, off + CORES * HEAD_CORE


LAYER_OFFSETS, HEAD_OFFSET, W_LEN = _weight_offsets()

# KV cache per attention layer: per core, position p at p*128 holds
# [key 64 | value 64]. A 512-element append at p also overwrites the unused
# slots p+1..p+3, so each core region carries one object of slack.
CACHE_STRIDE = 2 * (64 * 128 + OBJ)
CACHE_LEN = 9 * CACHE_STRIDE
CACHES_LEN = ATT_LAYERS * CACHE_LEN
APPEND_LEN = (ATT_LAYERS - 1) * CACHE_LEN + 8 * CACHE_STRIDE
APPEND_LEN_P = APPEND_LEN + (PREFILL_BATCH - 1) * 128

OBJ_T = np.ndarray[(OBJ,), np.dtype[bfloat16]]
MEM_LEN = HIDDEN * 2 + FFN + 1536 + 2 * OBJ if WIDE else 5 * FFN
MEM_T = np.ndarray[(MEM_LEN,), np.dtype[bfloat16]]
ACC_T = np.ndarray[(384,), np.dtype[np.float32]]
CTL_T = np.ndarray[(20,), np.dtype[np.int32]]
SILU_E0, SILU_E1 = 112, 134
TAB_T = np.ndarray[(2 * (SILU_E1 - SILU_E0) * 128,), np.dtype[bfloat16]]


def silu_table():
    """bf16(silu(x)) for BF16 inputs with exponent field in [E0, E1), computed
    in FP32 like PyTorch; positive half then negative half."""
    exps = np.arange(SILU_E0, SILU_E1, dtype=np.uint16)
    mant = np.arange(128, dtype=np.uint16)
    bits = (exps[:, None] << 7 | mant[None, :]).reshape(-1)
    bits = np.concatenate((bits, bits | np.uint16(0x8000)))
    x = bits.view(bfloat16).astype(np.float32)
    with np.errstate(over="ignore"):
        y = x / (np.float32(1) + np.exp(-x, dtype=np.float32))
    return y.astype(bfloat16)


def _kernel():
    """The whole per-core program body (kernels/x8/x8_core.cc)."""
    return ExternalFunction(
        "x8_do", source_file=str(Path(__file__).with_name("tile.cc")),
        arg_types=[OBJ_T, MEM_T, ACC_T, TAB_T, CTL_T, np.int32, np.int32],
        include_dirs=[config.cxx_header_path(), str(KDIR)],
        compile_flags=["-Oz", "-DX8_WIDE_FFN"] if WIDE else ["-Oz"])


MEMP_T = np.ndarray[(PREFILL_BATCH * (1024 + FFN + 2 * FFN_ROWS + 2 * OBJ) + 1024 + OBJ + 1024,),
                    np.dtype[bfloat16]]
ACCP_T = np.ndarray[(PREFILL_BATCH * 160 + 32,), np.dtype[np.float32]]


def _prefill_kernel(profile_without_attention=False):
    """Batched prompt per-core program body (kernels/x8/x8p_core.cc)."""
    flags = ["-Oz", "-DX8_WIDE_FFN"] if WIDE else ["-Oz"]
    if profile_without_attention:
        flags.append("-DX8_PROFILE_SKIP_ATTENTION")
    return ExternalFunction(
        "x8p_do", source_file=str(KDIR / "x8p_core.cc"),
        arg_types=[OBJ_T, MEMP_T, ACCP_T, CTL_T, np.int32, np.int32],
        include_dirs=[config.cxx_header_path(), str(KDIR)],
        compile_flags=flags)


def _place(k):
    return k // 2, 2 + k % 2


def _fifos(prefix):
    ins = [ObjectFifo(OBJ_T, name=f"{prefix}_in{k}", depth=4) for k in range(CORES)]
    outs = [ObjectFifo(OBJ_T, name=f"{prefix}_out{k}", depth=2) for k in range(CORES)]
    return ins, outs


SEGMENTS = 5
OP_IN, OP_OUT, OP_NEXT = 0, 1, 2


def _core(inp, out, mem, acc, tab, ctl, dummy, do):
    """Feed every input object, fill every output object, then advance the
    state machine; five segments per stream (see x8_core.cc)."""
    for _ in range_(SEGMENTS):
        for i in range_(ctl[0]):
            o = inp.acquire(1)
            do(o, mem, acc, tab, ctl, OP_IN, i)
            inp.release(1)
        for j in range_(ctl[1]):
            o = out.acquire(1)
            do(o, mem, acc, tab, ctl, OP_OUT, j)
            out.release(1)
        do(dummy, mem, acc, tab, ctl, OP_NEXT, 0)


def _prefill_core(inp, out, mem, acc, ctl, dummy, do):
    for _ in range_(SEGMENTS):
        for i in range_(ctl[0]):
            o = inp.acquire(1)
            do(o, mem, acc, ctl, OP_IN, i)
            inp.release(1)
        for j in range_(ctl[1]):
            o = out.acquire(1)
            do(o, mem, acc, ctl, OP_OUT, j)
            out.release(1)
        do(dummy, mem, acc, ctl, OP_NEXT, 0)


def _control(k):
    """Initial state machine control words: segment 0 expects six objects."""
    ctl = np.zeros(20, dtype=np.int32)
    ctl[0] = 6
    ctl[7] = k
    ctl[8] = int(k < 2)
    ctl[11:14]=(2*np.arange(3)+k%2)%3
    ctl[14:19]=(2*np.arange(5)+k%2)%5
    return ctl


def _gather(total, stage, n):
    if stage == 3:
        return TensorAccessPattern((total,), _ffn_slot(0), [1, 1, CORES, n],
                                   [0, 0, FFN_OBJECTS * OBJ, 1])
    return TensorAccessPattern((total,), SLOT(stage, 0), [1, 1, CORES, n], [0, 0, OBJ, 1])


def _linear(total, offset, n):
    return TensorAccessPattern((total,), offset, [1, 1, 1, n], [0, 0, 0, 1])


if not os.environ.get("PHOENIX_NPU_PROGRAMS"):
    @iron.jit
    def decode(weights: In, row: In, io: Out, caches: In, append: Out, table: In, *, tag: CompileTime[str], part: CompileTime[int]):
        pair=np.ndarray[(1024,),np.dtype[bfloat16]]
        inputs=[ObjectFifo(pair,depth=2,name=f"input{k}") for k in range(8)]
        outputs=[ObjectFifo(pair,depth=2,name=f"output{k}") for k in range(8)]
        src,dst=[],[]
        for k in range(8):
            mem=Tile(k//2,1)
            src.extend(inputs[k].cons(tile=mem).split([0,512],tile=mem,obj_types=[OBJ_T]*2,names=[f"in{k}a",f"in{k}b"]))
            dst.extend(outputs[k].prod(tile=mem).join([0,512],tile=mem,obj_types=[OBJ_T]*2,names=[f"out{k}a",f"out{k}b"]))
        op=_kernel()
        workers=[Worker(_core,[src[k].cons(),dst[k].prod(),Buffer(MEM_T,name=f"m{k}"),
            Buffer(ACC_T,name=f"a{k}"),Buffer(TAB_T,initial_value=silu_table(),name=f"tab{k}"),
            Buffer(CTL_T,initial_value=_control(k),name=f"ctl{k}"),Buffer(OBJ_T,name=f"d{k}"),op],
            tile=Tile(k//4,2+k%4),dynamic_objfifo_lowering=True,stack_size=2048) for k in range(16)]
        def sequence(w,row,io,caches,append,table,prods,conss):
            def broadcast(stage):
                sync=TaskGroup()
                for k in range(8):
                    send(k,sync,stage)
                sync.finish()
            def send(k,g,stage):
                for _ in range(2):
                    if stage:
                        prods[k].fill(io,tap=_gather(IO_LEN,stage,160 if stage==3 else 64),group=g,wait=stage==3 and _==1)
                    else:
                        prods[k].fill(row,tap=_linear(HIDDEN,0,HIDDEN),group=g)
                    if stage!=3:
                        prods[k].fill(io,tap=_linear(IO_LEN,0,512),group=g,wait=_==1)
            for index,kind in enumerate(KINDS):
                if part<4 and (0 if index<7 else 1 if index<13 else 2)!=part:
                    continue
                att=kind=='attention'
                length=ATT_CORE if att else REC_CORE
                first=ATT_S1 if att else REC_S1
                base=LAYER_OFFSETS[index]-(LAYER_OFFSETS[7] if part==1 else LAYER_OFFSETS[13] if part==2 else 0)
                broadcast(4 if index else 0)
                g=TaskGroup()
                for k in range(8):
                    prods[k].fill(w,tap=_linear(W_LEN,base+2*k*length,2*first),group=g)
                    if att:
                        region=KINDS[:index].count("attention")*CACHE_LEN+k*CACHE_STRIDE
                        tail=TensorAccessPattern((CACHES_LEN,),region,[1,16,2,512],[0,512,CACHE_STRIDE//2,1])
                        prods[k].fill(caches,tap=tail,group=g)
                        state=TensorAccessPattern((APPEND_LEN,),region,[1,1,2,512],[0,0,CACHE_STRIDE//2,1])
                    else:
                        state=_linear(IO_LEN,STATE(KINDS[:index].count("conv"),2*k),1024)
                        prods[k].fill(io,tap=state,group=g)
                    conss[k].drain(io,tap=_linear(IO_LEN,SLOT(1,2*k),1024),group=g,wait=True)
                    conss[k].drain(append if att else io,tap=state,group=g,wait=True)
                g.finish()
                offset=first
                for stage,n in enumerate((S2_LEN,S3_LEN,S4_LEN),2):
                    broadcast(stage-1)
                    g=TaskGroup()
                    for k in range(8):
                        prods[k].fill(w,tap=_linear(W_LEN,base+2*(k*length+offset),2*n),group=g)
                        conss[k].drain(io,tap=_linear(IO_LEN,SLOT(stage,2*k),1024),group=g,wait=True)
                    g.finish()
                    offset+=n
            if part not in (3,4):
                return
            broadcast(4)
            g=TaskGroup()
            for k in range(8):
                prods[k].fill(w,tap=_linear(W_LEN,(HEAD_OFFSET if part==4 else 0)+2*k*HEAD_CORE,2*HEAD_CORE),group=g)
                prods[k].fill(table,tap=_linear(VOCAB*HIDDEN,k*8192*HIDDEN,8192*HIDDEN),group=g)
                conss[k].drain(io,tap=_linear(IO_LEN,SLOT(5,2*k),1024),group=g,wait=True)
            g.finish()
            g=TaskGroup()
            for _ in range(2):
                prods[0].fill(io,tap=_gather(IO_LEN,5,32),group=g)
            conss[0].drain(io,tap=_linear(IO_LEN,SLOT(6,0),1024),group=g,wait=True)
            g.finish()
        rt=Runtime(sequence,[*[np.ndarray[(n,),np.dtype[bfloat16]] for n in (W_LEN,HIDDEN,IO_LEN,CACHES_LEN,APPEND_LEN,VOCAB*HIDDEN)],
            [inputs[k].prod(tile=Tile(k//2,0)) for k in range(8)],
            [outputs[k].cons(tile=Tile(k//2,0)) for k in range(8)]])
        return Program(iron.get_current_device(),rt,workers=workers).resolve_program()

# ---------------------------------------------------------------- packing

def _header(mode, rows, payload):
    obj = np.zeros(OBJ, dtype=bfloat16)
    payload = np.asarray(payload, dtype=bfloat16).reshape(-1)
    obj[:payload.size] = payload
    obj[500:502] = np.array([mode], dtype=np.int32).view(bfloat16)
    obj[504:506] = np.array([rows], dtype=np.int32).view(bfloat16)
    return obj


def _ffn_weights(ck, prefix):
    return (ck.map(prefix + "ffn_norm.weight").reshape(-1),
            *(ck.map(prefix + f"feed_forward.{name}.weight") for name in ("w1", "w3", "w2")))


def _ffn_parts(weights, k):
    gamma, gate, up, down = weights
    rows = slice(FFN_ROWS * k, FFN_ROWS * (k + 1))
    inter = np.stack((gate[rows], up[rows]), axis=1).reshape(-1)
    return [gamma, inter, down[64 * k:64 * (k + 1)].reshape(-1)]


def _join(parts, expected):
    core = np.concatenate([np.asarray(c, dtype=bfloat16).reshape(-1) for c in parts])
    assert core.size == expected, core.size
    return core


def pack_recurrent(ck, layer):
    p = f"model.layers.{layer}."
    gamma = ck.map(p + "operator_norm.weight").reshape(-1)
    inp = ck.map(p + "conv.in_proj.weight")
    out = ck.map(p + "conv.out_proj.weight")
    conv = ck.map(p + "conv.conv.weight")[:, 0, :]
    ffn = _ffn_weights(ck, p)
    parts = []
    for k in range(CORES):
        ch = slice(64 * k, 64 * (k + 1))
        rows = np.concatenate((inp[0:1024][ch], inp[1024:2048][ch], inp[2048:3072][ch]))
        header = _header(MODE_RECURRENT, REC_ROWS, conv[ch].T.reshape(-1))
        parts.append(_join([gamma, header, rows, out[ch], *_ffn_parts(ffn, k)], REC_CORE))
    return np.concatenate(parts)


def pack_attention(ck, layer):
    p = f"model.layers.{layer}."
    gamma = ck.map(p + "operator_norm.weight").reshape(-1)
    q = ck.map(p + "self_attn.q_proj.weight")
    kk = ck.map(p + "self_attn.k_proj.weight")
    v = ck.map(p + "self_attn.v_proj.weight")
    o = ck.map(p + "self_attn.out_proj.weight")
    qg = ck.map(p + "self_attn.q_layernorm.weight").reshape(-1)
    kg = ck.map(p + "self_attn.k_layernorm.weight").reshape(-1)
    ffn = _ffn_weights(ck, p)
    parts = []
    for k in range(CORES):
        rows = np.concatenate((q[64*k:64*(k+1)], kk[64 * (k//2):64 * (k//2 + 1)],
                               v[64 * (k//2):64 * (k//2 + 1)]))
        header = _header(MODE_ATTENTION, ATT_ROWS, np.concatenate((qg, kg)))
        parts.append(_join([gamma, header, rows, o[64 * k:64 * (k + 1)],
                            *_ffn_parts(ffn, k)], ATT_CORE))
    return np.concatenate(parts)


def pack_head(ck):
    gamma = ck.load("model.embedding_norm.weight").reshape(-1)
    parts = []
    for k in range(CORES):
        header = _header(MODE_HEAD, VOCAB_ROWS, [])
        header[508:510] = np.array([VOCAB_ROWS * k], dtype=np.int32).view(bfloat16)
        parts.append(_join([gamma, header], HEAD_CORE))
    return np.concatenate(parts)


def pack_weights(ck, into):
    """Write every layer and the head into one packed weight array of W_LEN
    BF16 values."""
    for index, kind in enumerate(KINDS):
        packed = pack_attention(ck, index) if kind == "attention" else pack_recurrent(ck, index)
        into[LAYER_OFFSETS[index]:LAYER_OFFSETS[index] + packed.size] = packed
    into[HEAD_OFFSET:W_LEN] = pack_head(ck)
    boundaries=LAYER_OFFSETS+[HEAD_OFFSET,W_LEN]
    for lo,hi in zip(boundaries,boundaries[1:]):
        rows=into[lo:hi].reshape(8,2,-1,OBJ)
        into[lo:hi]=rows.transpose(0,2,1,3).flatten()
        headers=into[lo:hi].reshape(8,-1,2,OBJ)[:,2,:,:].copy().view(np.int32)
        expected=MODE_HEAD if lo==HEAD_OFFSET else MODE_ATTENTION if KINDS[LAYER_OFFSETS.index(lo)]=='attention' else MODE_RECURRENT
        assert np.all(headers[:,:,250]==expected)
        assert np.all(headers[:,:,252]==(VOCAB_ROWS if lo==HEAD_OFFSET else REC_ROWS))
