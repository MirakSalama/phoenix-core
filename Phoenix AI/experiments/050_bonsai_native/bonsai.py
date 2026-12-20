"""Text-only Bonsai 27B Q1_0 decoder for Phoenix/Hawk Point. No GPU or host math backend."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np

from device import Device, HERE, nd
sys.path.insert(0, str(HERE.parent / "032_bionic_xdna1_bonsai"))
import inspect_header as gguf

DEFAULT = Path("../../BionicData/models/lmstudio-community/Bonsai-27B-GGUF/Bonsai-27B-Q1_0.gguf")


def tokenizer(path):
    from tokenizers import Tokenizer, Regex, models, decoders, pre_tokenizers
    with path.open("rb") as f:
        f.seek(16)
        for _ in range(gguf.unpack(f, "Q")):
            key, kind = gguf.string(f), gguf.unpack(f, "I")
            if key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
                if kind != 9 or gguf.unpack(f, "I") != 8:
                    raise ValueError("Invalid vocabulary")
                strings = [gguf.string(f) for _ in range(gguf.unpack(f, "Q"))]
                if key.endswith(".tokens"):
                    vocab = {v:i for i,v in enumerate(strings)}
                else:
                    merges = [tuple(m.split(" ",1)) for m in strings]
            else:
                gguf.value(f,kind)
    tok = Tokenizer(models.BPE(vocab, merges))
    pattern = Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(pattern,"isolated"),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    return tok


def encode(tok, prompt, raw):
    def ids(text):
        return tok.encode(text,add_special_tokens=False).ids
    if raw:
        return ids(prompt)
    return ([tok.token_to_id("<|im_start|>")] + ids("user\n"+prompt) +
            [tok.token_to_id("<|im_end|>")] + ids("\n") +
            [tok.token_to_id("<|im_start|>")] + ids("assistant\n") +
            [tok.token_to_id("<think>")] + ids("\n\n") + [tok.token_to_id("</think>")] + ids("\n\n"))


def tensors(path):
    info = gguf.parse(path)
    expected = json.loads((HERE.parent/"032_bionic_xdna1_bonsai/model.json").read_text())["text_model"]
    for row in info["tensors"]:
        row["dimensions_ggml_order"] = list(row["dimensions_ggml_order"])
    if info["tensors"] != expected["tensors"] or info["metadata"] != expected["metadata"]:
        raise ValueError("Expected the tested Bonsai 27B Q1_0 text model layout")
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    result = {}
    for row in info["tensors"]:
        begin = info["tensor_payload_offset"] + row["offset_from_tensor_data"]
        data = raw[begin:begin+row["storage_bytes"]]
        shape = row["dimensions_ggml_order"][::-1]
        if row["type"] == "Q1_0":
            tensor = data.view(np.uint16).reshape(shape[0],shape[1]//128*9)
        else:
            tensor = data.view(np.float32).reshape(shape)
        result[row["name"]] = tensor
    return result


class Bonsai:
    def __init__(self, path):
        self.weights = tensors(path)
        self.d = Device()
        self.layers = []
        for i in range(64):
            prefix = f"blk.{i}."
            weights = {name[len(prefix):]:v for name,v in self.weights.items() if name.startswith(prefix)}
            if i%4==3:
                self.layers.append((weights, []))
            else:
                taps = deque(np.zeros((3,10240),np.float32),maxlen=3)
                self.layers.append((weights,(taps,np.zeros((48,128,128),np.float32))))
        self.position = 0

    def step(self, token, predict):
        d = self.d
        h = d.embed(self.weights["token_embd.weight"][token])
        for index,(w,cache) in enumerate(self.layers):
            x = d.norm(h,w["attn_norm.weight"])
            if index%4==3:
                q = d.project(w["attn_q.weight"],x).reshape(24,2,256)
                k = d.project(w["attn_k.weight"],x).reshape(4,256)
                v = d.project(w["attn_v.weight"],x).reshape(4,256)
                query = d.rotary(q[:,0],w["attn_q_norm.weight"],self.position)
                key = d.rotary(k,w["attn_k_norm.weight"],self.position)
                cache.append(np.concatenate((key,v),axis=1))
                out = d.attend(query,q[:,1],cache)
                h = d.residual(h,w["attn_output.weight"],out)
            else:
                history, state = cache
                qkv = d.project(w["attn_qkv.weight"],x)
                z = d.project(w["attn_gate.weight"],x)
                alpha = d.project(w["ssm_alpha.weight"],x)
                beta = d.project(w["ssm_beta.weight"],x)
                convolved = d.convolve(history,qkv,w["ssm_conv1d.weight"])
                out = d.delta(state,convolved,alpha,beta,w["ssm_dt.bias"],w["ssm_a"],z,w["ssm_norm.weight"])
                h = d.residual(h,w["ssm_out.weight"],out)
            x = d.norm(h,w["post_attention_norm.weight"])
            gate = d.project(w["ffn_gate.weight"],x)
            up = d.project(w["ffn_up.weight"],x)
            h = d.residual(h,w["ffn_down.weight"],d.feed(gate,up))
        self.position += 1
        if predict:
            x = d.norm(h,self.weights["output_norm.weight"])
            return d.select(d.project(self.weights["output.weight"],x))


def generate(args):
    if not 1 <= args.tokens <= 64:
        raise ValueError("Choose 1 to 64 output tokens")
    model = Bonsai(args.model)
    tok = tokenizer(args.model)
    prompt = encode(tok,args.prompt,args.raw)
    if not prompt or len(prompt)+args.tokens > 256:
        raise ValueError("Use a nonempty prompt and at most 256 total tokens")
    start = time.perf_counter()
    generated = []
    stats = dict(device="XDNA 1", prompt_tokens=len(prompt), tokens=generated)
    for i,token in enumerate(prompt):
        next_id = model.step(token,i==len(prompt)-1)
        if args.trace:
            print(f"input {i+1}/{len(prompt)} {time.perf_counter()-start:.2f}s",file=sys.stderr,flush=True)
    first = time.perf_counter()
    stats["first_seconds"] = first-start
    for j in range(args.tokens):
        if j:
            next_id = model.step(generated[-1],True)
        if next_id in (248044,248046):
            break
        generated.append(next_id)
        if args.trace:
            print("output",next_id,repr(tok.decode(generated)),file=sys.stderr,flush=True)
    elapsed = time.perf_counter()-first
    stats["reply"] = tok.decode(generated)
    stats["seconds"] = time.perf_counter()-start
    stats["positions"] = model.position
    stats["calls"] = dict(model.d.calls)
    if len(generated)>1:
        stats["decode_tok_s"] = (len(generated)-1)/elapsed
    print(json.dumps(stats) if args.json else stats["reply"],flush=True)
    return model


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--tokens",type=int,default=12)
    p.add_argument("--model",type=Path,default=DEFAULT)
    p.add_argument("--raw",action="store_true")
    p.add_argument("--json",action="store_true")
    p.add_argument("--trace",action="store_true")
    args=p.parse_args()
    try:
        live=generate(args)
    except BaseException:
        traceback.print_exc()
        nd.finish(1)
    nd.finish()
