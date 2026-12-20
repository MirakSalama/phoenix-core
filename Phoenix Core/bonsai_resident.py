"""Pinned NPU schedules for the four locally verified PTQ1 checkpoints."""
from pathlib import Path
import hashlib,json,sys
import optimizer

E=optimizer.PROGRAMS.parent
BASE=E/'225_bonsai_family'
FUSED=E/'226_bonsai_consolidation'
LAYER=E/'223_bonsai_layer'
FULL=E/'224_bonsai_full'
SUBMIT=E/'222_bonsai_submissions'
OLD=E/'050_bonsai_native'
# (width, greedy ID, digest of all logits and full state after input 760).
# Reference signatures from 221, confirmed independently by 225 and 226.
REFERENCE={
    'bonsai2':(2048,11,'8c81f52ad4a9b0476c9be0d14f60e3418847d19b6dbcdf4b7ad4a1abf778f2f2'),
    'bonsai4':(2560,2614,'00cfeb2ea910757ab5e2345026c21d4ed0cafec6e18b8ffcd77f146400c4b7a6'),
    'bonsai9':(4096,151353,'4e6d7865bed24d124506b25545a651a4906bc678c720f8e6212b0e93f0409ff4'),
    'bonsai27':(5120,6253,'80d066172e3268aef42a0549a3d5a5d89da80856a351404a68e47102f9d12a37'),
}

def files(name):
    k=REFERENCE[name][0]
    common=[Path(__file__),BASE/'layout225.py',OLD/'device.py']
    if k==2048:
        return common+[LAYER/'stream.py',FULL/'decoder.py',BASE/'small.py',BASE/'rolling.py',
                       BASE/'att256.bin',BASE/'att1024.bin']+[
            BASE/f'{p}.{ext}' for p in ('fast','head','att64') for ext in ('xclbin','bin')]
    rows={2560:(2560,4096,8192,9216),4096:(2560,4096,12288),5120:(2560,5120,6144,10240,12288,17408)}
    return common+[SUBMIT/'fused.py',SUBMIT/'schedule.py',BASE/'large.py',BASE/'pack.dll',
                   OLD/'attention.bin',OLD/'attention.xclbin',FUSED/'tuned.py',
                   FUSED/f'p{k}.xclbin',FUSED/f'p{k}-0.bin',FUSED/f'd{k}.bin',FUSED/f'd{k}.xclbin',
                   *[BASE/f'p{k}-{n}.bin' for n in (0,1024,16384,*rows[k])]]

def available(name):
    return all(f.is_file() for f in files(name)) and (name=='bonsai2' or
        (optimizer.available(REFERENCE[name][0]) and (optimizer.SHARED/'combined.py').is_file()))

def load(name,path,m,t,offset,profile):
    k,token,signature=REFERENCE[name]
    if m['qwen35.embedding_length']!=k:
        raise ValueError('Unexpected Bonsai width')
    small=k==2048
    choice=dict(kernel=225 if small else 226,strategy='resident',matrix_group=2 if small else 4,
                vector_group=True,combined=True,exact=True,token=token,signature=signature)
    if small:
        sys.path[:0]=list(map(str,(BASE,FULL,LAYER)))
        from small import Small
        model=Small(path,m,t,offset)
    else:
        if hashlib.sha256((BASE/'pack.dll').read_bytes()).hexdigest()!='d9d3ea078c1f9cfab282d04222444644d15f6398c1a7f6636eb99eef35495a38':
            raise ValueError('Unverified Bonsai weight packer')
        sys.path[:0]=list(map(str,(FUSED,BASE,SUBMIT,optimizer.SHARED,optimizer.PROGRAMS)))
        from tuned import Tuned,Engine
        d=Tuned(k,m['qwen35.attention.head_count'],m['qwen35.attention.head_count_kv'],m['qwen35.ssm.time_step_rank'])
        d.configure(m)
        model=Engine(path,m,t,offset,d)
        optimizer.configure(name,model,choice,profile,True)
    try:
        hit=json.loads(profile.read_text())==choice
    except (OSError,ValueError):
        hit=False
    if not hit:
        trial=optimizer.token_check(model,*(choice[key] for key in optimizer.KEYS))
        if trial['token']!=token or trial['signature']!=signature:
            raise RuntimeError('Bonsai resident NPU self-check failed')
        optimizer.save_profile(profile,choice)
    return model,choice,hit
