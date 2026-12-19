"""Bounded sequential NPU comparison, fresh profile per arm. Only public QA fixtures."""
import importlib.util, json, statistics, sys, time, tempfile
from pathlib import Path
from contextlib import nullcontext
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import engine
spec = importlib.util.spec_from_file_location('baseline',HERE/'baseline/engine.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def cases(name):
    if name=='lfm':
        examples = engine.read(engine.L/'results.json')['8']
        return [(examples[i]['prompt'],'ids',examples[i]['ids']) for i in (0,1,0,1,0)]
    return [(str(engine.V/(case+'.jpg')),'sha',
             engine.read(engine.V/f'runs/yolo/{i}-20/result.json')['rows'][0]['sha'])
            for i,case in [(0,'bus'),(1,'dog'),(0,'bus')]]


def arm(name,resident,folder):
    tag='resident' if resident else 'baseline'
    rows=[]
    with tempfile.TemporaryDirectory() as temp:
        cache=Path(temp)
        with engine.Session(name,cache=cache) if resident else nullcontext() as session:
            for i,(item,key,expected) in enumerate(cases(name)):
                t=time.perf_counter()
                r=session.run([item]) if resident else old.run(name,[item],cache=cache)
                r['elapsed_s']=time.perf_counter()-t
                r['host_mib']=psutil.Process().memory_info().rss/2**20
                r['matched']=r['rows'][0][key]==expected
                rows.append(r)
                (folder/f'{name}-{tag}.json').write_text(json.dumps(rows,indent=2))
                assert r['matched'] and r['tiles']==(8 if name=='lfm' else 20)
                assert r['cache']==('miss' if not i else 'resident' if resident else 'hit')
                assert r['mode']=='performance'
                if resident:
                    assert r['pid']==rows[0]['pid'] and (r['load_s']==0)==bool(i)
                    assert psutil.pid_exists(r['pid'])
                else:
                    assert not psutil.pid_exists(r['pid'])
        assert not psutil.pid_exists(rows[-1]['pid'])
    assert engine.core.p.current_mode()=='performance'
    return rows


def compare(name,folder):
    results={}
    arms={}
    for resident in (False,True):
        rows=arm(name,resident,folder)
        tag='resident' if resident else 'baseline'
        arms[tag]=rows
        warm=rows[1:]
        results[tag]=dict(first=rows[0]['elapsed_s'],
            warm_median=statistics.median(r['elapsed_s'] for r in warm),
            warm_total=sum(r['elapsed_s'] for r in warm),
            peak_worker=max(r['peak_worker_mib'] for r in rows),
            retained_worker=rows[-1].get('worker_mib',0),
            host_end=rows[-1]['host_mib'],
            inference_ms=statistics.median(r['rows'][0]['ms'] for r in warm),
            matched=len(rows))
    for a,b in zip(*arms.values()):
        for key in ('ids','text','stopped_on_eos','sha','best_per_class'):
            assert a['rows'][0].get(key)==b['rows'][0].get(key)
    results['warm_savings_pct']=100*(1-results['resident']['warm_total']/results['baseline']['warm_total'])
    (folder/f'{name}-summary.json').write_text(json.dumps(results,indent=2))
    print(name,json.dumps(results),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    initial=engine.core.p.current_mode()
    folder=HERE/time.strftime('%Y%m%d-%H%M%S')
    folder.mkdir()
    print(folder,flush=True)
    try:
        with engine.core.performance():
            for model in sys.argv[1:] or ['lfm','yolo']:
                compare(model,folder)
    finally:
        actual=engine.core.p.current_mode()
        print('power',initial,actual,flush=True)
        assert initial==actual
