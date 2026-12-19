"""Single-image worker for run.py. Full results are scored offline by report.py."""
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter as clock
import traceback

H = Path(__file__).resolve().parent
OLD = H.parent/'176_selective'
sys.path.insert(0, str(OLD))
spec = importlib.util.spec_from_file_location('trial176', OLD/'compare.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
r, legacy = old.r, old.legacy


def probe(chat, ids, folder):
    m = chat.model
    m.turn_start, m.passes = len(ids), []
    legacy['predict'] = old.Selective(len(ids), (0, 0), m.passes)
    row = chat.respond_ids(ids, 8)
    assert r.power.current_mode() == 'performance' and row['device'] == 'Phoenix NPU1'
    # No archive access before generation. The token limit can cut a draft short.
    sys.path.insert(0, str(H))
    from report import ARCHIVE, pinned
    first = pinned(ARCHIVE/'176.json', '45ec71d54853e55b6d80172aaa84392c1aba6334a0f611aba3bc54d5f66195a0')[0]
    exact = ids == first['input'] and row['generated_ids'] == first['generated_ids'][:8]
    row.update(exact=exact, passes=m.passes, input=ids, expected=first['generated_ids'][:8])
    (folder/'probe.json').write_text(json.dumps(row, indent=2))
    print('First eight IDs', row['generated_ids'], 'exact', exact)
    assert exact and row['generated_tokens'] == 8


def measure(chat, tags, folder, load):
    m = chat.model
    rows = {tag: [] for tag in tags}
    for index, (name, initial, correction) in enumerate(old.cases):
        offset = index % len(tags)
        for tag in tags[offset:] + tags[:offset]:
            messages, chat.consumed, prior = [], [], (0, 0)
            for turn, prompt in enumerate((initial, correction)):
                messages.append(dict(role='user', content=prompt))
                ids = chat.encode(messages)
                if turn:
                    assert ids[:len(chat.consumed)] == chat.consumed
                assert r.power.current_mode() == 'performance'
                m.turn_start, m.passes = len(ids), []
                policy = old.Selective(len(ids), prior, m.passes)
                legacy['predict'] = (lambda history: []) if tag == 'direct' else policy
                limit = min(560, m.capacity-len(ids)) if name == 'booking' and turn else 160
                ticks = []
                start = clock()
                row = chat.respond_ids(ids, limit, on_token=lambda _: ticks.append(clock()))
                done = clock()
                assert r.power.current_mode() == 'performance' and row['device'] == 'Phoenix NPU1'
                assert len(ticks) == row['generated_tokens'] and row['stopped_on_eos']
                assert not m.pending and m.position == len(chat.consumed)
                assert chat.consumed == list(ids) + row['generated_ids']
                row.update(case=name, turn=turn, input=ids, seconds=done-start,
                           stream_s=ticks[-1]-ticks[0], memory=old.memory(), passes=m.passes)
                if tag != 'direct':
                    assert len(m.passes) == len(policy.sources)
                    row['sources'] = policy.sources
                prior = (len(ids), len(chat.consumed))
                messages.append(dict(role='assistant', content=row['response']))
                rows[tag].append(row)
                (folder/(tag+'.json')).write_text(json.dumps(rows[tag], indent=2))
                print(name, turn, tag, len(ticks), len(m.passes), round(row['stream_s'], 4))
    for tag, records in rows.items():
        def total(key):
            return sum(row[key] for row in records)
        tokens = total('generated_tokens')
        result = dict(load=load, seconds=total('seconds'), tokens=tokens,
                      tps=(tokens-len(records))/total('stream_s'), complete=total('stopped_on_eos'),
                      first=total('time_to_first_token_s')/len(records),
                      weights=sum(b.array.nbytes for b in m.weights)/2**20, **old.memory())
        (folder/(tag+'-metrics.json')).write_text(json.dumps(result))


def worker(folder, name):
    if not __debug__ or name not in ('176', '177', 'probe'):
        raise RuntimeError('Use run.py with assertions enabled')
    shared = name != '176'
    root = r.bench.app.parent/'Models'
    os.environ.update(PHOENIX_MODEL_DIR=str(root), PHOENIX_NPU_PROGRAMS=str(root/'lfm3-1.7b/npu-programs'),
                      NPU_CHAT_X8_MODEL='lfm25-230m', PHOENIX_LFM3_FAST='0')
    import npu_direct as nd, phoenix_batch
    import lfm3_x8_chat as api
    import lfm3_x8_model as x
    if shared:
        legacy['here'] = H
        sys.path.insert(0, str(H))
    import io_map
    assert Path(io_map.__file__).resolve().parent == legacy['here']
    api.X8Lfm3 = legacy['engine']('174')
    start = clock()
    chat = api.FusedChat(status=lambda *a: None, tiers=(1024,))
    m = chat.model
    assert chat.prompt_engine is None and isinstance(m, api.X8Lfm3)
    m.blocked_token, m.owner = chat.think_token, chat
    if shared:
        io_map.install(m, x)
    load = clock()-start
    gc.collect()
    log = r.power.xrt('examine', '--report', 'aie-partitions')
    (folder/(name+'-allocated.log')).write_text(log)
    assert 'Columns: [0, 1, 2, 3, 4]' in log and r.power.current_mode() == 'performance'
    print('Loaded', name, load, old.memory())
    if shared:
        ids = chat.encode([dict(role='user', content=old.cases[0][1])])
        m.parity(folder, ids[:8])
        old.widths(m, ids, folder)
        assert r.power.current_mode() == 'performance'
    if name == 'probe':
        probe(chat, ids, folder)
    else:
        measure(chat, ['direct', '177'] if shared else ['176'], folder, load)
    nd.finish()


if __name__ == '__main__':
    try:
        worker(Path(sys.argv[1]), sys.argv[2])
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
