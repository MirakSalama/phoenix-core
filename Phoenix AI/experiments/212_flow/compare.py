"""One isolated comparison. Never replace a production file during the trial."""
from audit import HERE,PC,E,read
import sys,time,ctypes,json,statistics as st
from unittest.mock import patch
sys.path.insert(0,str(PC))
import engine

OLD="""        for token in ids:
            y = model.step(token)"""
NEW="""        if tiles == 8:
            y = model.prefill(ids)
        else:
            for token in ids:
                y = model.step(token)"""

def variants():
    original=(HERE/'worker_before.py').read_text()
    assert original.count(OLD)==1
    for label in ['current','batch','wide']:
        area=HERE/label
        area.mkdir(exist_ok=True)
        s=original.replace(OLD,NEW) if label=='batch' else original
        s=s.replace('HERE = Path(__file__).resolve().parent',
                    "HERE = Path(__file__).resolve().parents[4]/'Phoenix Core'")
        (area/'worker.py').write_text(s)

class Trial(engine.Session):
    def _start(self):
        # Select only the isolated worker. Keep the regular session request path,
        # power lease, partition checks, IPC and input checks.
        self.record=dict(self.record,tiles=16 if label=='wide' else 8)
        self.summary['tiles']=self.record['tiles']
        with patch.object(engine,'ROOT',HERE/label):
            super()._start()

def run(label,idx,out):
    examples=read(E/'066_lfm16/results.json')['8'][:4]
    prompts=[(r['prompt'],len(r['ids'])) for r in examples]+[
        ('What is the capital of Egypt? Reply with the city name only.',12),
        ('What is 2 plus 2?',8)]
    rows=[]
    with Trial('lfm',cache=out/f'profile-{idx}') as session:
        first=session.run([prompts[0][0]],prompts[0][1])
        assert first['rows'][0]['ids']==examples[0]['ids']
        for i in (range(len(prompts)) if idx<3 else reversed(range(len(prompts)))):
            q,n=prompts[i]
            start=time.perf_counter()
            r=session.run([q],n)
            r.update(case=i,elapsed_ms=(time.perf_counter()-start)*1000)
            assert r['load_s']==0 and r['pid']==first['pid'] and r['mode']=='performance'
            rows.append(r)
            (out/f'{idx}-{label}.json').write_text(json.dumps(dict(start=first,rows=rows),indent=1))
            if i<len(examples):
                assert r['rows'][0]['ids']==examples[i]['ids'],(label,i,'archived IDs differ')
    return sorted(rows,key=lambda r:r['case'])

def summary(a,b):
    def score(rows):
        visible=[r['rows'][0] for r in rows]
        return dict(mean_ms=st.mean(r['elapsed_ms'] for r in rows),
                    max_ms=max(r['elapsed_ms'] for r in rows),
                    first_ms=st.mean(r['first_ms'] for r in visible),
                    peak=max(r['peak_worker_mib'] for r in rows),
                    tokens=sum(len(r['ids']) for r in visible))
    gains=[]
    for u,v in zip(a,b,strict=True):
        x,y=u['rows'][0],v['rows'][0]
        assert u['case']==v['case'] and x['ids']==y['ids'] and x['text']==y['text']
        assert x['stopped_on_eos']==y['stopped_on_eos']
        gains.append(1-v['elapsed_ms']/u['elapsed_ms'])
    med=st.median(gains)
    mad=st.median(abs(x-med) for x in gains)
    pre,post=score(a),score(b)
    return dict(before=pre,after=post,median=med,mad=mad,wins=sum(g>0 for g in gains),
                pairs=len(a),gate=bool(len(gains)>=5 and min(gains)>0 and med>=.05 and med>3*mad
                  and post['max_ms']<=pre['max_ms'] and post['peak']<1024))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    variants()
    ac=(ctypes.c_ubyte*12)()
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1
    out=HERE/time.strftime('data-%Y%m%d-%H%M%S')
    out.mkdir()
    print(out,flush=True)
    engine.LOGS=out/'runs'
    power=engine.core.p
    initial=power.current_mode()
    runs=[]
    try:
        with engine.core.performance():
            for i,label in enumerate(('current','batch','wide','batch','current')):
                runs.append(run(label,i,out))
    finally:
        status=dict(initial=initial,restored=power.current_mode(),
                    idle='No hardware contexts running' in power.xrt('examine','--report','aie-partitions'))
        (out/'power.json').write_text(json.dumps(status))
        assert status['idle'] and initial==status['restored']
    result=dict(paired=summary(runs[0]+runs[4],runs[1]+runs[3]),wide=summary(runs[2],runs[1]))
    (out/'comparison.json').write_text(json.dumps(result,indent=1))
    print(result)
