"""Resident Experiment 188 adapter. Imported only inside an isolated LFM3 worker."""
import gc
import hashlib
import json
import flow
from time import perf_counter
import numpy as np
import io_map
import lfm3_x8_model as x
import lfm3_x8_chat as api
import npu_direct as nd
from lfm3_int8.layout import layout, segments
from lfm3_int8.packed import Packed
from lfm3_prompt import PromptEngine
from registry import E


class Shared(Packed):
    """177's five-column program with 187's prompt-only instruction stream."""
    def install(self):
        self.entries.clear()
        self.program = None
        gc.collect()
        layers, sizes = layout(x.KINDS)
        assert tuple(b.array.size for b in self.weights) == tuple(sizes)
        # Interleave the cached 163 banks once in process memory, never on disk.
        for kind, (bank, offset) in zip(x.KINDS, layers, strict=True):
            parts = segments(kind)
            dest = self.weights[bank].array[offset:offset+8*sum(parts)]
            for lane, data in enumerate(dest.reshape(8,-1)):
                ranks = 4 if lane < 2 else 2
                packets = data[parts[0]:].reshape(-1,512)
                cursor = 0
                for prefix, groups, width in [(1,16,32),(12,120,32),(1,16,120)]:
                    cursor += prefix
                    section = packets[cursor:cursor+groups*width]
                    view = section.reshape(groups//ranks,ranks,width,512)
                    section[:] = view.transpose(0,2,1,3).copy().reshape(-1,512)
                    cursor += groups*width
                assert len(packets)-cursor == 4
        for bank in self.weights:
            bank.to_device()
        image = E/'177_shared'
        self.program = nd.Program(image/'full.xclbin')
        self.entries = {(1024,s): self.program.entry(image/('full.bin' if s else 'body.bin'))
                        for s in (True,False)}
        self.prompt4 = self.program.entry(E/'187_prompt/prompt4.bin')
        io_map.install(self,x)

    def block(self, tokens, select=False):
        pos, n = self.position, len(tokens)
        assert (n==1 or (n==4 and not select)) and pos+n<=self.capacity
        for i, token in enumerate(tokens):
            off = x.header174(i)
            hdr = self.io.array[off:off+266]
            hdr[:256] = self.phases[pos+i]
            hdr[256:266] = np.array([pos+i,self.capacity//2,self.blocked_token+1,i,n],
                                    np.int32).view(x.bfloat16)
            self.io.to_device(off,266)
            self.io.write(self.table[token],off+x.OBJ)
        append = self.kv.view(pos*x.KV_WORDS,x.APPEND_LEN+(n-1)*x.KV_WORDS)
        launch = self.prompt4 if n==4 else self.entries[1024,select]
        launch(*self.weights,self.io,self.kv,append)
        self.position += n
        if select:
            return int(self.io.from_device(x.slot(7,0),2).view(np.int32)[0])

    def step(self, token, select=True):
        return self.block([token],select)


class Adaptive(PromptEngine):
    """Preserve 115 checkpoint semantics and 188's cursor-relative batches."""
    def prepare(self, ids, consumed, cancelled):
        m = self.m
        source,reused,batches = flow.prompt188(ids,self.previous,consumed,m.position,
                                               self.snapshot[0] if self.snapshot else None)
        if source=='checkpoint':
            pos,state,data = self.snapshot
            m.io.write(state,x.STATE_BASE)
            m.kv.array.reshape(-1,x.KV_STRIDE)[:,:data.shape[1]] = data
            m.kv.to_device()
            m.position = pos
        elif source=='fresh':
            m.reset()
        self.previous = tuple(ids)
        for i in batches:
            if cancelled and cancelled():
                raise InterruptedError
            m.block(ids[i:i+4])
        if source!='checkpoint':
            self.snapshot = None
            width = m.position*x.KV_WORDS
            words = x.ROW_BASE-x.STATE_BASE+width*(x.KV_LEN//x.KV_STRIDE)
            if width and words*2 <= 24*2**20:
                state = m.io.from_device(x.STATE_BASE,x.ROW_BASE-x.STATE_BASE).copy()
                data = m.kv.from_device().reshape(-1,x.KV_STRIDE)[:,:width].copy()
                self.snapshot = m.position,state,data
        return source,reused,m.position-reused


def load():
    io_map.extend(x)
    chat = api.FusedChat(status=lambda *_:None)
    m = chat.model
    if type(m) is not Packed or m.capacity!=1024 or chat.prompt_engine is not None:
        raise RuntimeError('Expected LFM3 INT8 with 1024 positions')
    m.blocked_token = chat.think_token
    m.__class__ = Shared
    m.install()
    chat.prompt_engine = Adaptive(m)

    def predict(job):
        if job.get('reset') or job.get('resume'):
            chat.consumed = []
            m.reset()
            if job.get('reset'):
                chat.prompt_engine.clear()
        ticks = []
        start = perf_counter()
        ids = job['tokens'] if 'tokens' in job else chat.encode(job['messages'])
        def delta(text):
            print('DELTA '+json.dumps(text),flush=True)
        row = chat.respond_ids(ids,job['limit'],on_text=delta if job.get('stream') else None,
                               on_token=lambda _:ticks.append(perf_counter()))
        end = perf_counter()
        if row['device']!='Phoenix NPU1':
            raise RuntimeError('Unexpected LFM3 provider')
        stream = ticks[-1]-ticks[0] if ticks else 0
        extra = dict(reply=row) if 'tokens' in job else {}
        return dict(**extra,ids=row['generated_ids'],text=row['response'],stopped_on_eos=row['stopped_on_eos'],
                    input_tokens=len(ids),input_digest=hashlib.sha256(np.asarray(ids,'<i4').tobytes()).hexdigest(),
                    first_ms=(ticks[0]-start)*1000 if ticks else None,ms=(end-start)*1000,
                    decode_tps=(len(ticks)-1)/stream if stream else None,stream_s=stream,
                    prefix_source=row['prefix_source'],cache_read_tokens=row['cache_read_tokens'],
                    prefill_batch_tokens=row['prefill_batch_tokens'],weight_cache=m.cache_status)
    return predict
