"""One XRT context per session. Enter through engine.py, with portable Python."""
import ctypes, hashlib, importlib, json, os, re, sys, traceback
from pathlib import Path
from time import perf_counter as now

HERE = Path(__file__).resolve().parent
E = HERE.parent/'Phoenix AI/experiments'
sys.path[:0] = [str(HERE), str(E), str(E/'209_intelligence'), str(E/'066_lfm16')]
from registry import V, L, P
os.environ.update(PHOENIX_MODEL_DIR=str(P/'Models'),
                  PHOENIX_NPU_PROGRAMS=str(P/'App/cache/phoenix-portable-programs'),
                  NPU_CHAT_X8_MODEL='lfm25-230m')
if sys.argv[2]=='lfm3':
    sys.path[:0] = [str(P/'App/experiments'),str(E/'177_shared')]
    os.environ.update(PHOENIX_NPU_PROGRAMS=str(P/'Models/lfm3-1.7b/npu-programs'),
                      PHOENIX_LFM3_FAST='0',PHOENIX_LFM3_INT8='1')
import numpy as np
import npu_direct as nd
power = importlib.import_module('019_npu_power_modes')


def verify(folder, phase, tiles):
    report = power.xrt('examine', '--report', 'aie-partitions')
    (folder / (phase+'.log')).write_text(report)
    columns = re.findall(r'Columns:\s*\[([0-9, ]+)\]', report)
    expected = list(range(5)) if tiles == 20 else [1,2,3,4]
    if (len(columns) != 1 or list(map(int, columns[0].split(','))) != expected
            or not re.search(r'\|\s*'+str(os.getpid())+r'\s*\|', report)
            or power.current_mode() != 'performance'):
        raise RuntimeError('Cannot confirm NPU partition, worker PID and Performance mode')
    return expected


def text_batch(tiles):
    from tokenizers import Tokenizer
    import lfm25_x8_model as base
    chat = importlib.import_module('010_lfm25_npu_chat')
    tok = Tokenizer.from_file(str(base.MODEL/'tokenizer.json'))
    if tiles == 8:
        model = base.X8Model(tiers=(64,))
    else:
        from wide import Wide
        model = Wide()

    def predict(job):
        prompt = chat.render_chat([dict(role='user',content=job['prompt'])])
        ids = tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) + job['limit'] > 64:
            raise ValueError(f"Prompt uses {len(ids)} positions. Reserve {job['limit']} more within 64.")
        model.reset()
        start = now()
        for token in ids:
            y = model.step(token)
        first = now()
        out = [int(y)]
        while out[-1] != chat.EOS_ID and len(out) < job['limit']:
            out.append(int(model.step(out[-1])))
        end = now()
        return dict(ids=out, text=tok.decode(out), stopped_on_eos=out[-1]==chat.EOS_ID,
                    input_tokens=len(ids), first_ms=(first-start)*1000,
                    ms=(end-start)*1000, decode_tps=(len(out)-1)/(end-first) if len(out)>1 else None)
    return predict


def vision_batch(tiles):
    from vision import Engine
    graph = json.loads((V/'yolo.json').read_text())
    with np.load(V/'yolo.npz') as arrays:
        for layer in graph['layers']:
            for k,v in layer.items():
                if isinstance(v,str) and v.startswith('@'):
                    layer[k] = arrays[v[1:]]
    with np.load(V/'maps.npz') as maps:
        graph.update(maps={r:maps[str(r)] for r in (.5,2.)},
                     exp=maps['yolo'], sigmoid=maps['sigmoid'])
    model = Engine(tiles)

    def predict(job):
        x = np.load(job['pixels'], allow_pickle=False)
        if x.shape != (640,640,3) or x.dtype != np.int8:
            raise ValueError('Expected 640 square RGB INT8')
        model.calls = 0
        start = now()
        raw = model.forward(graph,x)
        pred = model.decode(graph,raw)
        elapsed = now()-start
        sha = hashlib.sha256(b''.join(v.tobytes() for v in [*raw,pred])).hexdigest()
        boxes = pred[:,:8].copy().view('<i2')/16
        scores = pred[:,8:].view('u1')
        candidates = []
        for label in np.where(scores.max(axis=0)>=128)[0]:
            i = int(scores[:,label].argmax())
            if min(boxes[i,2:]) > 0:
                candidates.append(dict(class_id=int(label),confidence=int(scores[i,label])/255,
                                       xywh_640=boxes[i].tolist()))
        return dict(ms=elapsed*1000, calls=model.calls, sha=sha, best_per_class=candidates)
    return predict


def respond(predict, jobs, folder, tiles, load):
    rows = []
    for job in jobs:
        row = predict(job)
        if 'expected' in job and row.get('ids',row.get('sha')) != job['expected']:
            raise ValueError('Reference output mismatch')
        rows.append(row)
    cols = verify(folder,'end',tiles)
    info = (ctypes.c_size_t*10)()
    info[0] = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(info),info[0]):
        raise RuntimeError('Memory measurement failed')
    # Keep prompts and generated text off disk.
    print('RESULT '+json.dumps(dict(pid=os.getpid(), columns=cols, load_s=load,
          peak_worker_mib=info[1]/2**20, worker_mib=info[2]/2**20, rows=rows)),flush=True)


def run():
    folder = Path(sys.argv[1])
    name, tiles = sys.argv[2], int(sys.argv[3])
    if tiles not in {'lfm':(8,16),'yolo':(16,20),'lfm3':(20,)}[name] or not __debug__:
        raise ValueError('Invalid device plan')
    nd.require_phoenix()
    start = now()
    if name=='lfm3':
        import lfm3
        predict = lfm3.load()
    else:
        predict = text_batch(tiles) if name=='lfm' else vision_batch(tiles)
    load = now()-start
    verify(folder,'start',tiles)
    for i,line in enumerate(sys.stdin):
        if i and power.current_mode()!='performance':
            raise RuntimeError('Performance mode changed during session')
        respond(predict,json.loads(line),folder,tiles,load if not i else 0)
    # Keep the model and context alive through exit, as in Experiment 209.
    nd.finish()

try:
    run()
except BaseException:
    traceback.print_exc()
    nd.finish(1)
