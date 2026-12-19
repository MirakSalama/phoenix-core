"""Matched ten-turn reference replay. No model changes and no speculative decoding."""
import hashlib, json, os, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import engine as e
sys.path.insert(0,str(e.E/'158_conversations'))
from cases import cases

def control(folder):
    work = e.E/'188_adaptive'
    if not (folder/'188-1.json').exists():
        with (folder/'control.log').open('w') as log:
            subprocess.run([e.core.p.PYTHON,'-B','-u','run.py'],cwd=work,
                           env=dict(os.environ, ARMS='188-1', RESUME=str(folder)),
                           stdout=log, stderr=subprocess.STDOUT, timeout=490, check=True)
    state = e.read(folder/'power.json')
    assert state['initial']==state['restored'] and state['idle']
    return e.read(folder/'188-1.json'),e.read(folder/'188-1-metrics.json')


def compare(folder):
    ref,metrics = control(folder)
    assert len(ref)==10 and sum(len(t['generated_ids']) for t in ref)==526
    historical=e.read(e.E/'188_adaptive/data-20261217-165507/188-1.json')
    assert all(a['generated_ids']==b['generated_ids'] for a,b in zip(ref,historical,strict=True))
    bakery=e.read(e.E/'115_project_replay/visible.json')[:4]
    prompts={name:[a,b] for name,a,b in cases}
    rows=[]
    initial=e.core.p.current_mode()
    assert psutil.virtual_memory().available>3.1*2**30
    with e.performance(), e.Session('lfm3') as model:
        for t in ref:
            turn=t['turn']
            if turn==0:
                model.history.clear()
            start=time.perf_counter()
            if t['case']=='bakery':
                job=dict(messages=bakery[turn]['messages'],reset=turn==0,resume=turn==3)
                r=model.run([job],t['budget'])
            else:
                r=model.ask(prompts[t['case']][turn],t['budget'])
            r['caller_s']=time.perf_counter()-start
            rows.append(r)
            (folder/'resident.json').write_text(json.dumps(rows,indent=1))
            out=r['rows'][0]
            assert r['pid']==rows[0]['pid'] and r['columns']==list(range(5))
            assert len(rows)==1 or r['load_s']==0
            assert out['input_digest']==hashlib.sha256(np.asarray(t['input'],'<i4').tobytes()).hexdigest()
            assert out['ids']==t['generated_ids'] and out['text']==t['response']
            for field in ['prefix_source','cache_read_tokens','prefill_batch_tokens','stopped_on_eos']:
                assert out[field]==t[field],(field,t['case'],turn,out[field],t[field])
    assert e.core.p.current_mode()==initial
    assert not psutil.pid_exists(rows[0]['pid'])
    assert 'No hardware contexts running' in e.core.p.xrt('examine','--report','aie-partitions')
    results=[r['rows'][0] for r in rows]
    tokens=sum(len(r['ids']) for r in results)
    assert sum(r['prefill_batch_tokens'] for r in results)==327*4
    stats=dict(control_s=sum(t['seconds'] for t in ref),resident_s=sum(r['ms'] for r in results)/1000,
               control_load_s=metrics['load'],resident_load_s=rows[0]['load_s'],
               control_first_s=statistics.mean(t['first'] for t in ref),
               resident_first_s=statistics.mean(r['first_ms'] for r in results)/1000,
               control_tps=(tokens-len(ref))/sum(t['stream'] for t in ref),
               resident_tps=(tokens-len(ref))/sum(r['stream_s'] for r in results),
               control_peak_mib=metrics['peak'],resident_peak_mib=max(r['peak_worker_mib'] for r in rows),
               resident_final_mib=rows[-1]['worker_mib'],caller_total_s=sum(r['caller_s'] for r in rows),
               planning_ms=rows[0]['planning_ms'],verification_ms=rows[0].get('verification_ms',0),
               cache=rows[0]['cache'],weights=results[0]['weight_cache'],matched_tokens=tokens,
               matched_turns=len(rows),restored=initial)
    (folder/'comparison.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats))

if __name__=='__main__':
    assert sys.flags.optimize==0
    folder=HERE/(sys.argv[1] if len(sys.argv)>1 else time.strftime('lfm3-%Y%m%d-%H%M%S'))
    folder.mkdir(exist_ok=True)
    compare(folder)
