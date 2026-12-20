"""One XRT context per session. Enter through engine.py, with portable Python."""
import ctypes, hashlib, importlib, json, os, re, sys, traceback
from pathlib import Path
from time import perf_counter as now
import flow

HERE = Path(__file__).resolve().parent
E = HERE.parent/'Phoenix AI/experiments'
sys.path[:0] = [str(HERE), str(E), str(E/'209_intelligence'), str(E/'066_lfm16')]
from registry import V, L, P
os.environ.update(PHOENIX_MODEL_DIR=str(P/'Models'),
                  PHOENIX_NPU_PROGRAMS=str(P/'App/cache/phoenix-portable-programs'),
                  NPU_CHAT_X8_MODEL='lfm25-230m')
if sys.argv[2] in ('lfm350','vl','vl-image'):
    os.environ.update(PHOENIX_NPU_PROGRAMS=str(P/'Models/lfm25-350m/npu-programs'),
                      NPU_CHAT_X8_MODEL='lfm25-350m')
elif sys.argv[2]=='lfm3':
    sys.path[:0] = [str(P/'App/experiments'),str(E/'177_shared')]
    os.environ.update(PHOENIX_NPU_PROGRAMS=str(P/'Models/lfm3-1.7b/npu-programs'),
                      PHOENIX_LFM3_FAST='0',PHOENIX_LFM3_INT8='1')
import numpy as np
import npu_direct as nd
power = importlib.import_module('019_npu_power_modes')


def verify(folder, phase, tiles):
    report = power.xrt('examine', '--report', 'aie-partitions')
    label = sys.argv[2]+'-' if sys.argv[2].startswith('vl') else ''
    (folder / (label+phase+'.log')).write_text(report)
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
    if tiles == 8:
        ck=None
        policy='batched'
        if len(sys.argv)>4:
            import compat
            path,digest,policy=sys.argv[4:]
            ck=compat.checkpoint(Path(path),digest)
        session = chat.NPUChat(log=lambda *_:None,checkpoint=ck)
        if hasattr(ck,'used') and ck.used!=set(ck.tensors):
            raise ValueError('Incomplete GGUF conversion')
        del ck
        entries=session.model.prefill_entries
        if policy=='scalar':
            session.model.prefill_entries={}
        def predict_native(job):
            if job.get('reset'):
                session.consumed.clear()
            ids=session.encode(job['messages'])
            if job.get('client'):
                check_budget(session.model.capacity,len(ids),job['limit'])
            if len(ids)+(1 if job.get('client') else job['limit'])>session.model.capacity:
                raise ValueError('Prompt and answer must fit in 4096 positions')
            start=now()
            r=session.respond_ids(ids,job['limit'],on_text=emit_delta if job.get('stream') else None)
            if r['device']!='Phoenix NPU1':
                raise RuntimeError('Unexpected provider')
            # The historical 066/209 reference includes the terminating ID.
            out=r['generated_ids']+([chat.EOS_ID] if r['stopped_on_eos'] else [])
            return dict(ids=out,text=r['response'],stopped_on_eos=r['stopped_on_eos'],
                        generation_stop=r['generation_stop'],
                        input_tokens=len(ids),first_ms=1000*r['time_to_first_token_s'],
                        ms=(now()-start)*1000,decode_tps=r['decode_tokens_per_s'],
                        adaptive_steps=r['adaptive_steps'],cache_read_tokens=r['cache_read_tokens'],
                        prefill=policy)

        def predict(job):
            nonlocal policy
            if policy!='calibrate':
                return predict_native(job)
            if not job.get('expected') or not job.get('reset') or not entries:
                raise ValueError('Calibration requires an isolated reference')
            samples=[]
            start=now()
            for i in range(5):
                pair=[0,0]
                for variant in ((0,1) if i%2==0 else (1,0)):
                    session.model.prefill_entries={} if variant else entries
                    row=predict_native(job)
                    if row['ids']!=job['expected']:
                        raise ValueError('Calibration failed reference token check')
                    pair[variant]=row['first_ms']
                samples.append(pair)
            policy=flow.prefill_choice(samples)
            session.model.prefill_entries=entries if policy=='batched' else {}
            return dict(row,calibration=samples,prefill=policy,ms=(now()-start)*1000)
        return predict
    tok = Tokenizer.from_file(str(base.MODEL/'tokenizer.json'))
    from wide import Wide
    model = Wide()

    def predict(job):
        prompt = chat.render_chat(job['messages'])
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


def check_budget(capacity,used,limit):
    from intelligence import check_window
    check_window(capacity,used,limit,lambda info:print('BREATH '+json.dumps(info),flush=True))


def emit_delta(delta):
    print('DELTA '+json.dumps(delta),flush=True)


def respond(predict, jobs, folder, tiles, load):
    rows = []
    for job in jobs:
        try:
            row = predict(job)
        except ValueError as exc:
            if not job.get('client'):
                raise
            row = dict(input_error=str(exc))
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
    flow.stage(name,tiles)
    if not __debug__:
        raise ValueError('Invalid device plan')
    nd.require_phoenix()
    start = now()
    if name.startswith('bonsai'):
        import bonsai_core
        predict=bonsai_core.load(name,emit_delta,Path(sys.argv[4]))
    elif name=='lfm3':
        import lfm3
        predict = lfm3.load()
    elif name in ('lfm350','gemma'):
        from text import load
        predict = load(name,emit_delta,check_budget)
    elif name in ('vl-image','vl'):
        from multimodal import encoder,decoder
        predict = encoder(tiles) if name=='vl-image' else decoder()
    elif name=='denoise':
        from denoise import load
        predict = load(tiles)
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
