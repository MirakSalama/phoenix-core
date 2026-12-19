"""Score local passages with a CPU MiniLM encoder. Input and output use stdin/stdout."""

import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def scores(model, texts):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model / "model.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=160)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    inputs = {item.name for item in session.get_inputs()}
    vectors = []
    for start in range(0, len(texts), 16):
        batch = tokenizer.encode_batch(texts[start:start + 16])
        mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
        feed = {
            "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
        }
        hidden = session.run(None, {name: feed[name] for name in inputs})[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True).clip(1)
        vectors.extend(pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(1e-12))
    return (np.asarray(vectors[1:]) @ vectors[0]).tolist()


if __name__ == "__main__":
    texts = json.load(sys.stdin)
    if not 2 <= len(texts) <= 513 or not all(isinstance(text, str) and len(text) <= 2300 for text in texts):
        raise ValueError("Expected a query and up to 512 passages.")
    print(json.dumps(scores(Path(sys.argv[1]), texts), allow_nan=False))
