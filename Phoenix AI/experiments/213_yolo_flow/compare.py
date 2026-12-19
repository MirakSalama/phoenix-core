"""Single bounded NPU-only screen. Preserve logs, samples and raw prediction arrays."""
from pathlib import Path
import time, json, statistics as st, subprocess, ctypes, sys
import numpy as np

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[2]/'Phoenix Core'))
import engine
core=engine.core
cases={'bus':[0,5],'dog':[16],'zidane':[0],'tabby':[15],'African_elephant':[20],'banana':[46]}
read=engine.read

def check_ac():
    ac=(ctypes.c_ubyte*12)()
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1

def idle():
    return 'No hardware contexts running' in core.p.xrt('examine','--report','aie-partitions')

def launch(dest,t,variant,subset):
    check_ac()
    assert idle() and core.p.current_mode()=='performance'
    dest.mkdir()
    with (dest/'run.log').open('w') as log:
        subprocess.run([core.p.PYTHON,'-B','-u',H/'trial.py',dest,str(t),variant,*subset],
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=45+65*len(subset),
                       creationflags=subprocess.CREATE_NO_WINDOW)
    assert core.p.current_mode()=='performance' and idle()
    rows=[]
    for name in subset:
        r=read(dest/f'{name}.json')
        assert r['case']==name and r['tiles']==t and r['compact']==(variant=='compact')
        if name!='banana':
            original=read(engine.V/'runs/yolo'/f'{list(cases).index(name)}-20/result.json')['rows'][0]
            assert original['case']==name and original['sha']==r['sha'],(name,'208 mismatch')
        pred=np.load(dest/f'{name}.npy',allow_pickle=False)
        boxes=pred[:,:8].copy().view('<i2')/16
        scores=pred[:,8:].view('u1')
        r['hits']=sum(int(scores[j,k]>=128 and min(boxes[j,2:])>0)
                      for k in cases[name] for j in [int(scores[:,k].argmax())])
        rows.append(r)
    return rows

def score(rows):
    a=rows['current']
    b=rows['compact']
    gains=[]
    for u,v in zip(a,b,strict=True):
        assert u['case']==v['case'] and u['calls']==v['calls'] and u['sha']==v['sha']
        assert u['sent']==v['sent']==u['returned']==4*v['returned']
        gains.append(1-v['ms']/u['ms'])
    def stats(seq):
        return dict(mean_ms=st.mean(r['ms'] for r in seq),median_ms=st.median(r['ms'] for r in seq),
                    max_ms=max(r['ms'] for r in seq),peak_mib=max(r['peak_mib'] for r in seq),
                    load_s=st.mean(r['load_s'] for r in seq),
                    scheduled_mb=st.mean((r['sent']+r['returned'])/1e6 for r in seq))
    mid=st.median(gains)
    mad=st.median(abs(g-mid) for g in gains)
    x,y=stats(a),stats(b)
    return dict(current=x,compact=y,calls=a[0]['calls'],matched=len(gains),
                hits=sum(r['hits'] for r in b),expected=sum(map(len,cases.values())),
                median_gain=mid,mad=mad,wins=sum(g>0 for g in gains),
                passes=mid>=.05 and mid>3*mad and min(gains)>0 and y['max_ms']<=x['max_ms'])

def run():
    if not __debug__:raise RuntimeError('Assertions required')
    out=H/time.strftime('data-%Y%m%d-%H%M%S')
    out.mkdir()
    print(out,flush=True)
    check_ac()
    assert engine.run('yolo',[],inspect=True)['tiles']==20
    assert (H/'math.cc').read_bytes()==(engine.V/'math.cc').read_bytes()
    initial=core.p.current_mode()
    summary={}
    try:
        with core.performance():
            for t in (20,16,8):
                rows={'current':[],'compact':[]}
                for block,order in enumerate([['current','compact'],['compact','current']]):
                    for v in order:
                        dest=out/f'{t}-{block}-{v}'
                        print(dest.name,flush=True)
                        rows[v].extend(launch(dest,t,v,list(cases)[3*block:3*block+3]))
                (out/f'{t}.json').write_text(json.dumps(rows,indent=2))
                summary[t]=score(rows)
                (out/'summary.json').write_text(json.dumps(summary,indent=2))
                print(t,summary[t],flush=True)
    finally:
        status=dict(initial=initial,restored=core.p.current_mode(),idle=idle())
        (out/'power.json').write_text(json.dumps(status))
        print(status,flush=True)
        assert initial==status['restored'] and status['idle']

if __name__=='__main__':run()
