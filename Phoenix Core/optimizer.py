"""Bounded schedule search for supported XDNA programs. No model inference on the host."""
from pathlib import Path
import hashlib,json,os,sys,time
from statistics import median
import flow

ROOT=Path(__file__).resolve().parent
PROGRAMS=ROOT.parent/'Phoenix AI/experiments/220_auto_optimizer'
SHARED=PROGRAMS.parent/'221_bonsai_flow'
FILES=[Path(__file__),PROGRAMS/'grouped.py',*sorted(PROGRAMS.glob('*.bin'))]
if (SHARED/'combined.py').is_file():
    FILES.extend([SHARED/'combined.py',*sorted(SHARED.glob('combined*.bin')),*sorted(SHARED.glob('combined*.xclbin'))])

def available(width):
    return all((PROGRAMS/f'{name}-{g}.bin').is_file()
               for name,groups in ((f'ternary{width}',(2,4)),('vector',(2,3,4,5,6,8))) for g in groups)

def device_type(width):
    if available(width):
        sys.path.insert(0,str(PROGRAMS))
        if (SHARED/'combined.py').is_file() and all((SHARED/f'combined{width}.{ext}').is_file() for ext in ('bin','xclbin')):
            sys.path.insert(0,str(SHARED))
            from combined import Combined
            return Combined
        from grouped import Grouped
        return Grouped
    from ternary import Ternary
    return Ternary

def tournament(candidates,run):
    """Rotate execution order. Reject any bit change or savings within timing noise."""
    reference=None
    rows={c:[] for c in candidates}
    valid=set(candidates)
    for i in range(6):
        shift=i%len(candidates)
        for c in candidates[shift:]+candidates[:shift]:
            if c not in valid:continue
            started=time.perf_counter()
            outputs=run(c)
            ms=(time.perf_counter()-started)*1000
            bits=tuple(memoryview(x).tobytes() for x in outputs)
            if reference is None:reference=bits
            if bits!=reference:
                if c==candidates[0]:raise RuntimeError('Unstable NPU baseline')
                valid.discard(c)
            elif i:rows[c].append(ms)
    base=candidates[0]
    eligible=[c for c in candidates[1:] if c in valid and
              flow.prefill_choice([list(p) for p in zip(rows[base],rows[c])])=='scalar']
    winner=min(eligible,key=lambda c:median(rows[c]),default=base)
    return winner,dict(ms=rows,rejected=[c for c in candidates if c not in valid])

def token_check(model,strategy,group,vectors):
    """Compare every vocabulary score, recurrent state, convolution history and KV entry."""
    d=model.d
    d.use_bank=strategy=='resident'
    d.matrix_group,d.vector_group=group,vectors
    scores=[]
    select=d.select
    def capture(logits):
        scores.append(logits)
        return select(logits)
    model.reset()
    d.select=capture
    try:
        start=time.perf_counter()
        token=model.step(760,True)
        elapsed=(time.perf_counter()-start)*1000
        digest=hashlib.sha256(scores[0])
        if hasattr(model,'flush'):
            model.flush()  # The resident kernels keep recurrent state in device buffers.
        for _,cache in model.layers:
            if isinstance(cache,list):
                digest.update(cache[0])
            else:
                history,state=cache
                for item in history:digest.update(item)
                digest.update(state)
        return dict(ms=elapsed,token=int(token),signature=digest.hexdigest())
    finally:
        del d.select
        model.reset()

# Previously verified default for each pinned checkpoint, from the 219
# integrated adapter. A single block measurement cannot displace it.
INCUMBENT={'bonsai2':'resident','bonsai4':'resident','bonsai9':'staged','bonsai27':'staged'}

def approved(reference,candidate):
    return (reference['signature']==candidate['signature'] and reference['token']==candidate['token']
            and 0<candidate['ms']<reference['ms']*.97)

KEYS=('strategy','matrix_group','vector_group')

def best_grouped(trials):
    ref=trials[0]
    return min((r for r in trials[1:] if approved(ref,r)),key=lambda r:r['ms'],default=ref)

def choose_shared(winner,trial):
    # Change only the program. Require an additional win over the best grouped plan.
    return all(winner[k]==trial[k] for k in KEYS) and approved(winner,trial)

def optimize(model,incumbent,proposal):
    import numpy as np
    from collections import deque
    d=model.d
    w=model.layers[0][0]
    rng=np.random.default_rng(220)
    sample=lambda n:rng.standard_normal(n,dtype='f')
    x=sample(d.k).view('u2')[1::2].copy()
    def project(group):
        d.matrix_group=group
        return [d.project(w['ffn_gate.weight'],x),d.project(model.weights['output.weight'][:8192],x)]
    matrix,projection=tournament([1,2,4],project)
    n=4096+128*d.v
    history=sample((3,n))
    current=sample(n)
    gate,up=sample((2,len(w['ffn_gate.weight'])))
    logits=sample(248320)
    def vector(grouped):
        d.vector_group=grouped
        return [d.fp32(w['ssm_alpha.weight'],x),d.convolve(deque(history,maxlen=3),current,w['ssm_conv1d.weight']),
                d.feed(gate,up),np.array([d.select(logits)],'i4')]
    vectors,small=tournament([False,True],vector)
    result=dict(incumbent=incumbent,strategy=incumbent,matrix_group=1,vector_group=False,
                projection=projection,vector=small,proposal=proposal,trials=[])
    # Benchmark the incumbent and eligible alternatives on the same fresh state.
    # Also try the grouped commands with the incumbent weights when the transfer
    # microbenchmark recommends switching. Retain the incumbent on near-ties.
    plans=[(incumbent,1,False),(proposal,matrix,vectors),(incumbent,matrix,vectors)]
    if d.bank and incumbent=='staged':
        plans.append(('resident',matrix,vectors))
    for strategy,g,v in dict.fromkeys(plans):
        item=token_check(model,strategy,g,v)
        item.update(strategy=strategy,matrix_group=g,vector_group=v)
        result['trials'].append(item)
    winner=best_grouped(result['trials'])
    for key in KEYS:result[key]=winner[key]
    if hasattr(d,'use_combined'):
        d.use_combined(True)
        trial=token_check(model,*(winner[k] for k in KEYS))
        trial.update({k:winner[k] for k in KEYS})
        result.update(shared_trial=trial,combined=choose_shared(winner,trial))
    return result

def cached(profile):
    try:
        data=json.loads(profile.read_text())
        if data['strategy'] not in ('staged','resident') or data['exact'] is not True:return None
        if type(data['matrix_group'])!=int or data['matrix_group'] not in (1,2,4) or type(data['vector_group'])!=bool:return None
        if 'incumbent' in data:
            ref,*others=data['trials']
            if [ref[k] for k in KEYS]!=[data['incumbent'],1,False]:return None
            winner=best_grouped(data['trials'])
            if any(data[k]!=winner[k] for k in KEYS):return None
            shared='shared_trial' in data and choose_shared(winner,data['shared_trial'])
            if data.get('combined',False) is not shared:return None
        elif data['matrix_group']!=1 or data['vector_group'] or data.get('combined',False):return None
        return data
    except (OSError,ValueError,TypeError,KeyError):return None

def configure(name,model,choice,profile,hit):
    d=model.d
    if hasattr(d,'prepare_groups'):
        if not hit or choice['matrix_group']>1 or choice['vector_group'] or choice.get('combined'):d.prepare_groups()
        if not hit and choice['exact']:
            choice.update(optimize(model,INCUMBENT.get(name,'staged'),choice['strategy']))
        if not choice['exact']:choice.update(strategy='staged',matrix_group=1,vector_group=False)
        d.use_bank=choice['strategy']=='resident'
        d.matrix_group,d.vector_group=choice['matrix_group'],choice['vector_group']
        if hasattr(d,'use_combined'):d.use_combined(choice.get('combined',False))
    else:
        choice.update(matrix_group=1,vector_group=False)
    if not hit and choice['exact']:
        save_profile(profile,choice)

def save_profile(profile,choice):
    profile.parent.mkdir(parents=True,exist_ok=True)
    tmp=profile.with_suffix('.%d.pending'%os.getpid())
    tmp.write_text(json.dumps(choice,indent=2))
    tmp.replace(profile)
