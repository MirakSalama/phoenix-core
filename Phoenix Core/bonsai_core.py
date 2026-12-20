"""Verified PTQ1_0 text checkpoints shared by Core, WinUI and Bionic."""
from pathlib import Path
import sys, json, hashlib, time, os, ctypes
import flow, optimizer, bonsai_resident

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parent/'Phoenix AI/experiments/219_bonsai_ternary'
FILES=json.loads((ROOT/'bonsai-models.json').read_text())
PATHS={k:ROOT.parents[1]/'BionicData/models/prism-ml'/v[0]/v[1] for k,v in FILES.items()}
CAPACITY=1024
TEMPLATE=("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}"
          "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{% endif %}")

def render(messages):
    return ''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)+'<|im_start|>assistant\n<think>\n\n</think>\n\n'

def verify(name):
    path=PATHS[name]
    _,_,size,digest=FILES[name]
    if path.stat().st_size!=size:raise ValueError('Unexpected Bonsai size')
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Unverified Bonsai checkpoint')
    return path

def get_tokenizer(path):
    if str(LAB) not in sys.path:sys.path.insert(0,str(LAB))
    from bonsai_tokenizer import tokenizer
    tok=tokenizer(path)
    if tok.token_to_id('<|im_end|>')!=248046:raise ValueError('Wrong chat vocabulary')
    return tok

def calibrate(d,weights):
    """Alternate order, compare every output bit and use the existing Flow noise guard."""
    import numpy as np
    from ternary import ROWS
    x=np.random.default_rng(219).integers(-2,3,d.k).astype('f').view('u2')[1::2].copy()
    w=weights[:ROWS]
    def measure(resident):
        d.use_bank=resident
        t=time.perf_counter()
        y=d.project(w,x)
        return (time.perf_counter()-t)*1000,y
    _,reference=measure(False)
    samples=[]
    for i in range(5):
        pair=[0,0]
        for resident in (i%2,1-i%2):
            pair[resident],value=measure(bool(resident))
            if not np.array_equal(value.view('u4'),reference.view('u4')):
                return dict(strategy='staged',exact=False,samples_ms=samples)
        samples.append(pair)
    use=flow.prefill_choice(samples)=='scalar'
    return dict(strategy='resident' if use else 'staged',exact=True,samples_ms=samples)

def legacy(name,path,m,t,offset,profile):
    from ternary_model import Model
    def param(key):return m['qwen35.'+key]
    device=optimizer.device_type(param('embedding_length'))
    d=device(param('embedding_length'),param('attention.head_count'),param('attention.head_count_kv'),param('ssm.time_step_rank'))
    d.configure(m)
    choice=optimizer.cached(profile)
    hit=choice is not None
    if not hit:
        probe=d.load(path,offset,t['blk.0.attn_qkv.weight'])
        choice=calibrate(d,probe)
        del probe
        d.bank.clear()
        d.slots=0
    # A cold search compares both methods using the same immutable host buffers.
    d.use_bank=choice['strategy']=='resident' or (not hit and choice['exact'] and hasattr(d,'prepare_groups'))
    model=Model(path,m,t,offset,d)
    optimizer.configure(name,model,choice,profile,hit)
    return model,choice,hit

def load(name,emit,profile):
    path=verify(name)
    tok=get_tokenizer(path)
    from ternary import scan
    m,t,offset=scan(path)
    factory=bonsai_resident.load if bonsai_resident.available(name) else legacy
    model,choice,hit=factory(name,path,m,t,offset,profile)
    d=model.d
    consumed=[]
    def predict(job):
        ids=job.get('tokens')
        if ids is None:ids=tok.encode(render(job['messages']),add_special_tokens=False).ids
        limit=job['limit']
        if not ids or len(ids)+limit>CAPACITY:raise ValueError('Bonsai text exceeds context')
        if job.get('reset') or not (len(consumed)<len(ids) and ids[:len(consumed)]==consumed):
            model.reset()
            consumed.clear()
        cached=len(consumed)
        d.calls.clear()
        d.timings.clear()
        if hasattr(model,'elapsed'):model.elapsed.clear()
        start=time.perf_counter()
        for i in range(cached,len(ids)):
            y=model.step(ids[i],i==len(ids)-1)
        consumed[:]=ids
        first=time.perf_counter()
        out=[]
        sent=''
        stopped=False
        for i in range(limit):
            if i:
                y=model.step(out[-1],True)
                consumed.append(out[-1])
            if y in (248044,248046):
                stopped=True
                break
            out.append(int(y))
            if job.get('stream'):
                text=tok.decode(out,skip_special_tokens=False)
                if not text.endswith('\ufffd') and text.startswith(sent) and text!=sent:
                    emit(text[len(sent):])
                    sent=text
        end=time.perf_counter()
        text=tok.decode(out,skip_special_tokens=False)
        if job.get('stream') and len(text)>len(sent):emit(text[len(sent):])
        timers=getattr(model,'elapsed',d.timings)
        times={k:round(v*1000,2) for k,v in timers.items()}
        times['state_and_other']=round(max(0,end-start-sum(timers.values()))*1000,2)
        return dict(text=text,ids=out,input_tokens=len(ids),cache_read_tokens=cached,
                    stopped_on_eos=stopped,generation_stop='eos' if stopped else 'limit',
                    ms=(end-start)*1000,first_ms=(first-start)*1000,decode_tps=i/(end-first) if i else 0,
                    calls=dict(d.calls),timing_ms=times,dominant=max(times,key=times.get),
                    matrix_group=choice['matrix_group'],vector_group=choice['vector_group'],
                    kernel=choice.get('kernel'),combined=choice.get('combined',False),
                    stop_id=int(y) if stopped else None,
                    strategy=choice['strategy'],calibration_hit=hit,exact=choice['exact'])
    return predict
