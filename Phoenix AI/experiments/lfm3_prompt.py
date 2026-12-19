"""Four chronological NPU lanes for LFM3 prompts, then native single-token decode."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np
import lfm3_x8_model as x
import npu_direct as nd

PROGRAMS = {
    256: ("99c09e3df51f194bef676e3e0fec583515925e7f284a3b0684999951136fbd4d",
          "80df6a3ed001d66f8059ca5616278d15495fdf8086c4da0e2a876ca29279dc4f"),
    1024: ("c03c86e009a0d10c13677fa84cfd542c42eb6fe81795268ce1d2ae2ec20305b2",
           "48919bdb228efafd4ef0d28c68c61039181a0d295ad157aa5ec0baf0d03b3a19"),
}


@contextmanager
def split_weights(m):
    # Only this serial worker's private buffers change. Always undo completed slices.
    temp = np.empty((256, 7680), dtype=np.uint16)
    cut = 256 * 3584
    changed = []
    try:
        for (bank, offset), kind in zip(x.LAYERS, x.KINDS, strict=True):
            parts = x.segments(kind)
            b = m.weights[bank]
            slices = []
            changed.append((b, offset, 8 * sum(parts), slices))
            for k in range(8):
                i = offset + k * sum(parts) + sum(parts[:3])
                a = b.array[i:i+temp.size].view(np.uint16)
                temp.reshape(-1)[:] = a
                try:
                    a[:cut].reshape(256, -1)[:] = temp[:, :3584]
                    a[cut:].reshape(256, -1)[:] = temp[:, 3584:]
                    slices.append(a)
                except BaseException:
                    a[:] = temp.reshape(-1)
                    raise
            b.to_device(offset, 8 * sum(parts))
        yield
    finally:
        try:
            for b, offset, count, slices in changed:
                for a in slices:
                    temp[:, :3584] = a[:cut].reshape(256, -1)
                    temp[:, 3584:] = a[cut:].reshape(256, -1)
                    a[:] = temp.reshape(-1)
                b.to_device(offset, count)
        except Exception as exc:
            raise SystemExit("LFM3 weight recovery failed. Restart worker.") from exc


class PromptEngine:
    def __init__(self, model):
        self.m = model
        self.programs = {}
        self.clear()

    def clear(self):
        self.previous = ()
        self.snapshot = None

    def program(self, cap):
        if cap not in self.programs:
            base = Path(__file__).parent / "npu_cohorts" / f"lfm3-prompt-{cap}"
            files = [base.with_suffix(ext) for ext in (".xclbin", ".bin")]
            try:
                valid = tuple(sha256(p.read_bytes()).hexdigest() for p in files) == PROGRAMS[cap]
            except OSError:
                valid = False
            self.programs[cap] = nd.Program(*files) if valid else None
        return self.programs[cap]

    def batch(self, ids, end, cancelled):
        m = self.m
        cap = 256 if len(ids) <= 256 else 1024
        program = self.program(cap)
        if program is None:
            return
        count = 4 * (x.KV_LEN // x.KV_STRIDE) * cap * x.KV_WORDS
        view = count - cap * x.KV_WORDS + x.KV_WORDS
        kv = nd.Buffer(count)
        kv.array.fill(0)
        kv.to_device()
        io = nd.Buffer(4 * x.IO_LEN + 5632)
        io.array.fill(0)
        io.array[4*x.IO_LEN:] = x.silu_table()
        io.to_device()
        with split_weights(m):
            for pos in range(0, end, 4):
                if cancelled and cancelled():
                    raise InterruptedError("Prompt interrupted")
                io.array[256:260] = np.array([pos, 4], np.int32).view(x.bfloat16)
                io.array[512:1536] = m.phases[pos:pos+4].reshape(-1)
                io.to_device(0, 1536)
                for j, token in enumerate(ids[pos:pos+4]):
                    io.write(m.table[token], j*x.IO_LEN + x.ROW_BASE)
                program(*m.weights, io, kv, kv.view(pos * x.KV_WORDS, view))
        m.io.write(io.from_device(x.STATE_BASE, x.ROW_BASE-x.STATE_BASE), x.STATE_BASE)
        width = end * x.KV_WORDS
        m.kv.array.reshape(-1, x.KV_STRIDE)[:, :width] = kv.from_device().reshape(
            -1, 4, cap*x.KV_WORDS)[:, 0, :width]
        m.kv.to_device()
        m.position = end

    def prepare(self, ids, consumed, cancelled):
        m = self.m
        source = "fresh"
        follow = self.previous and len(ids) > len(self.previous) and tuple(ids[:len(self.previous)]) == self.previous
        if follow and 0 < m.position == len(consumed) < len(ids) and ids[:m.position] == consumed:
            source = "live"
        elif follow and self.snapshot:
            pos, state, data = self.snapshot
            m.io.write(state, x.STATE_BASE)
            m.kv.array.reshape(-1, x.KV_STRIDE)[:, :data.shape[1]] = data
            m.kv.to_device()
            m.position = pos
            source = "checkpoint"
        else:
            m.reset()
        reused = m.position
        self.previous = tuple(ids)
        # Leave at least the last token to native inference, even on a cache hit.
        if not reused and len(ids) >= 17:
            self.batch(ids, (len(ids)-1)//4*4, cancelled)
        if source != "checkpoint":
            self.snapshot = None
            width = m.position * x.KV_WORDS
            words = x.ROW_BASE - x.STATE_BASE + width * (x.KV_LEN // x.KV_STRIDE)
            if width and words * 2 <= 24 * 2**20:
                state = m.io.from_device(x.STATE_BASE, x.ROW_BASE-x.STATE_BASE).copy()
                data = m.kv.from_device().reshape(-1, x.KV_STRIDE)[:, :width].copy()
                self.snapshot = m.position, state, data
        return source, reused, m.position - reused
