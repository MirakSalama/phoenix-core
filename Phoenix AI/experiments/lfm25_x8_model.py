"""LFM2.5 decode on the Phoenix NPU with eight-core programs.

The host tokenizes, prepares rotary constants, and submits one NPU program
run per token: every layer and the vocabulary head. The token embedding
enters the NPU by DMA straight from the embedding table (an XRT sub-buffer at
the token's row), and the NPU selects the next token. No model arithmetic runs
on the CPU.
"""

import hashlib
import os
from pathlib import Path
import time

import numpy as np
from ml_dtypes import bfloat16

import lfm25_x8 as x8
import npu_direct as nd
from lfm25_checkpoint import BF16Checkpoint
from phoenix_paths import MODELS

MODEL = MODELS / x8.MODEL_ID
TIERS = (64, 256, 1024) if x8.WIDE else (64, 256, 1024, 4096)
_FREQUENCIES = np.float32(1) / np.power(
    np.float32(1_000_000), np.arange(0, 64, 2, dtype=np.float32) / np.float32(64))


def rotary(position):
    values = np.float32(position) * _FREQUENCIES
    phase = np.concatenate((values, values))
    return np.cos(phase).astype(bfloat16), np.sin(phase).astype(bfloat16)


class _HistoryReads:
    """Experiment 070. Private command buffer for serialized 230M decode only."""

    @classmethod
    def create(cls, program, paths):
        if x8.MODEL_ID != "lfm25-230m" or not all((n, True) in paths for n in (64, 4096)):
            return None
        # Only the tested compiler layout may be specialized. Other programs
        # keep their original instructions, including any future revisions.
        small, large = (Path(paths[n, True][1]) for n in (64, 4096))
        a, b = small.read_bytes(), large.read_bytes()
        if (hashlib.sha256(a).hexdigest() != "75f169825d71205a18097b77e07cd1f357ecd7ebfe54a877624c3eb3adda1c41"
                or hashlib.sha256(b).hexdigest() != "acfb10ac7a212d8a288dadb96b56abd3e897b1169ba866469bf5a93e25fddbbb"):
            return None
        words = np.frombuffer(a, dtype="<u4").copy()
        other = np.frombuffer(b, dtype="<u4")
        offsets = np.flatnonzero(words != other)
        if (offsets.size != x8.ATT_LAYERS * x8.CORES or
                not np.all(words[offsets] == 64 * 64) or not np.all(other[offsets] == 4096 * 64)):
            return None
        return cls(program.entry(small), words, offsets)

    def __init__(self, entry, words, offsets):
        self.entry, self.words, self.offsets = entry, words, offsets
        self.current = 64

    def prepare(self, position):
        # Each history block holds four tokens. Never read beyond the cache.
        if not 256 < position < 4096:
            raise ValueError("History outside adaptive range")
        tier = ((position + 3) // 4) * 4
        if tier != self.current:
            self.words[self.offsets] = tier * 64
            bo = self.entry.insts_bo
            bo.write(self.words.tobytes(), 0)
            bo.sync(nd.TO_DEVICE, self.words.nbytes, 0)
            self.current = tier
        return tier, self.entry


class X8Model:
    def __init__(self, tiers=TIERS, log=print, *, checkpoint=None):
        self.tiers = tuple(sorted(tiers))
        self.capacity = self.tiers[-1]
        assert self.capacity <= x8.MAX_CAPACITY
        t0 = time.perf_counter()
        # Every variant has the same cores, FIFOs and routes; they differ only
        # in the runtime DMA sequence, so all run on one hardware context.
        paths = {(tier, head): nd.program_variant(tier, head, lambda: x8.token_design(tier, head))
                 for tier in self.tiers for head in (True, False)}
        self.program = nd.Program(paths[(self.tiers[0], True)][0])
        self.entries = {key: self.program.entry(insts) for key, (_x, insts) in paths.items()}
        self.adaptive_steps = 0
        try:
            self._history = _HistoryReads.create(self.program, paths)
        except (OSError, RuntimeError) as exc:
            log(f"Using standard NPU history reads: {exc}")
            self._history = None
        # Batched prompt processing is a second array configuration; switching
        # to it costs one context switch per prompt, not per token.
        program_folder = os.environ.get("PHOENIX_NPU_PROGRAMS")
        wide_prefill = x8.WIDE and (
            all((Path(program_folder) / f"prefill-{tier}.{suffix}").is_file()
                for tier in self.tiers for suffix in ("xclbin", "bin")) if program_folder
            else os.environ.get("NPU_CHAT_350M_BATCH") == "1"
        )
        self.prefill_entries = {}
        if not x8.WIDE or wide_prefill:
            prefill = {tier: nd.program_variant(tier, None, lambda: x8.prefill_design(tier)) for tier in self.tiers}
            self.prefill_program = nd.Program(prefill[self.tiers[0]][0])
            self.prefill_entries = {tier: self.prefill_program.entry(insts)
                                    for tier, (_x, insts) in prefill.items()}
        log(f"programs ready in {time.perf_counter() - t0:.1f} s")

        ck = checkpoint if checkpoint is not None else BF16Checkpoint(MODEL / "model.safetensors")
        self.table = nd.Buffer(x8.VOCAB * x8.HIDDEN)
        self.table.write(ck.map("model.embed_tokens.weight"))
        self.weights = nd.Buffer(x8.W_LEN)
        x8.pack_weights(ck, self.weights.array)
        self.weights.to_device()
        self.io = nd.Buffer(x8.IO_LEN)
        self.caches = nd.Buffer(x8.CACHES_LEN)
        self.reset()
        log(f"weights packed in {time.perf_counter() - t0:.1f} s")

    def reset(self):
        self.position = 0
        self.io.write(np.zeros(x8.IO_LEN, dtype=bfloat16))

    def _set_token_aux(self, position, tier):
        cos, sin = rotary(position)
        aux = self.io.array
        aux[0:64] = cos
        aux[64:128] = sin
        aux[128:132] = np.array([position, tier // 4], dtype=np.int32).view(bfloat16)
        self.io.to_device(0, 132)

    def hidden(self):
        """Last layer output, gathered from the stage-4 slots."""
        raw = self.io.from_device(x8.SLOT(4, 0), x8.CORES * x8.OBJ)
        return np.asarray(raw).reshape(x8.CORES, x8.OBJ)[:, :128].reshape(-1)

    def conv_state(self, conv_index):
        raw = self.io.from_device(x8.STATE(conv_index, 0), x8.CORES * x8.OBJ)
        return x8.unpack_conv_state(raw)

    def kv(self, att_index, position):
        """(keys, values) of shape (8, position + 1, 64) for one attention layer."""
        base = att_index * x8.CACHE_LEN
        self.caches.from_device(base, x8.CACHE_LEN)
        region = self.caches.array[base:base + x8.CACHE_LEN]
        cores = np.stack([region[k * x8.CACHE_STRIDE:k * x8.CACHE_STRIDE + (position + 1) * 128]
                          for k in range(x8.CORES)]).reshape(x8.CORES, position + 1, 128)
        return cores[:, :, :64], cores[:, :, 64:]

    def prefill_batch(self, token_ids):
        """Run x8.PB prompt positions in one submission (no token selection)."""
        batch = x8.PREFILL_BATCH
        assert len(token_ids) == batch
        position = self.position
        if position + batch > self.capacity:
            raise ValueError(f"KV capacity {self.capacity} reached")
        tier = next(t for t in self.tiers if t >= position)
        aux = self.io.array
        for t in range(batch):
            cos, sin = rotary(position + t)
            base = x8.PAUX(t)
            aux[base:base + 64] = cos
            aux[base + 64:base + 128] = sin
            aux[base + 128:base + 132] = np.array([position, tier // 4],
                                                  dtype=np.int32).view(bfloat16)
        self.io.to_device(x8.PAUX(0), batch * x8.OBJ)
        # Stage the embedding rows (a copy, no arithmetic) for the NPU to read.
        rows = self.table.array.reshape(x8.VOCAB, x8.HIDDEN)[np.asarray(token_ids)]
        self.io.write(rows, x8.PEMB(0))
        append = self.caches.view(position * 128, x8.APPEND_LEN_P)
        self.prefill_entries[tier](self.weights, self.io, self.caches, append)
        self.position += batch

    def prefill(self, token_ids, *, cancelled=None):
        """Process prompt tokens; the last one also selects the next token.
        Returns the NPU-selected token id."""
        body = list(token_ids[:-1])
        batch = x8.PREFILL_BATCH
        full = len(body) - len(body) % batch if self.prefill_entries else 0
        for start in range(0, full, batch):
            if cancelled is not None and cancelled():
                raise InterruptedError("Prompt interrupted")
            self.prefill_batch(body[start:start + batch])
        for token in body[full:]:
            if cancelled is not None and cancelled():
                raise InterruptedError("Prompt interrupted")
            self.step(token, select=False)
        if cancelled is not None and cancelled():
            raise InterruptedError("Prompt interrupted")
        return self.step(token_ids[-1])

    def prefill_hidden(self, token):
        """Last-layer output of token t of the most recent prompt batch."""
        raw = self.io.from_device(x8.PSLOT(4, token, 0), x8.CORES * x8.OBJ)
        return np.asarray(raw).reshape(x8.CORES, x8.OBJ)[:, :128].reshape(-1)

    def step(self, token_id, select=True):
        """Run one position on the NPU. Returns the NPU-selected next token id
        when `select` is true."""
        if self.position >= self.capacity:
            raise ValueError(f"KV capacity {self.capacity} reached")
        position = self.position
        tier = next(t for t in self.tiers if t >= position)
        entry = self.entries[tier, select]
        adaptive = select and position > 256 and self._history is not None
        if adaptive:
            try:
                tier, entry = self._history.prepare(position)
            except (OSError, RuntimeError):
                # Fall back only before dispatch. Never replay an in-flight token.
                self._history = None
                adaptive = False
        self._set_token_aux(position, tier)
        row = self.table.view(int(token_id) * x8.HIDDEN, x8.HIDDEN)
        append = self.caches.view(position * 128, x8.APPEND_LEN)
        entry(self.weights, row, self.io, self.caches, append, self.table)
        if adaptive:
            self.adaptive_steps += 1
        self.position += 1
        if not select:
            return None
        return int(self.io.from_device(x8.SLOT(6, 0), 2).view(np.int32)[0])
