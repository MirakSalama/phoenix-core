"""Text tokenizer from the native 050 loader, with explicit chat delimiters."""
from layout import gg as gguf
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
    tok.add_special_tokens(["<|im_start|>","<|im_end|>","<|endoftext|>","<think>","</think>"])
    return tok
