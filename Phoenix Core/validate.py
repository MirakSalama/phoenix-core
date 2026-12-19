"""Core and Flow regression suite. Replays archived fixtures without tuning."""
from pathlib import Path
import ctypes,hashlib,json,sys,time,traceback
import numpy as np
import psutil
import engine as e

def idle():
    return 'No hardware contexts running' in e.core.p.xrt('examine','--report','aie-partitions')

def check(name,root):
    stats=[]
    def verify(r,expected):
        row=r['rows'][0]
        plan=row['flow']
        expected_width={'lfm':8,'lfm350':8,'vl':8}.get(name,20)
        expected_stages=[(name,expected_width)]
        if name=='vl' and not row['image_cached']:
            expected_stages.insert(0,('vl-image',20))
        assert [(s['program'],s['tiles']) for s in plan['stages']]==expected_stages
        if name=='vl':
            assert plan['scenario']==['cached-image','follow-up','new-image','follow-up'][len(stats)]
        if name=='denoise':
            assert plan['scenario']==['small','full'][len(stats)]
        if name=='lfm3':
            assert plan['stages'][0]['prefix']==row['prefix_source']
        if name=='lfm':
            assert plan['stages'][0]['history']==('adaptive' if row['adaptive_steps'] else 'standard')
        assert row.get('ids',row.get('sha'))==expected,(name,row.get('ids'),expected)
        assert r['mode']=='performance' and r['cache']==('resident' if stats else 'miss')
        assert r['columns']==([1,2,3,4] if name in ('vl','lfm','lfm350') else list(range(5)))
        if stats and not row.get('vision_ms'):
            assert r['pid']==stats[-1]['pid'] and r['load_s']==0
        stats.append({**{k:r[k] for k in ['pid','cache','load_s','wall_s','peak_worker_mib','columns','tiles']},
                      **{k:row[k] for k in ['first_ms','ms','weight_cache','prefix_source','cache_read_tokens',
                         'prefill_batch_tokens','image_cached','vision_ms','vision_peak_mib','calls','decode_tps',
                         'adaptive_steps','input_tokens','flow'] if k in row},
                      'matched':len(row['ids']) if 'ids' in row else 'digest'})
        return row
    if name in ('lfm3','gemma') and psutil.virtual_memory().available<3.1*2**30:
        raise RuntimeError('Insufficient free memory for '+name)
    with e.Session(name,cache=root/'profiles') as s:
        if name=='vl':
            ref=e.read(e.VL/'bf16-control/cases.json')
            for image in ['bus','dog']:
                q=ref[image]
                out=verify(s.ask(q['question'],12,image=e.V/(image+'.jpg')),q['answer'])
                if image=='bus':
                    assert out['image_cached'] and not out['cache_read_tokens']
                else:
                    assert out['calls']==909 and out['vision_columns']==list(range(5))
                f=ref[image+'-follow']
                out=verify(s.ask(f['question'],12),f['answer'])
                assert out['image_cached'] and out['cache_read_tokens']>90 and not out['calls']
        elif name=='denoise':
            for key in ('small','full'):
                folder=e.E/'207_phoenix_core/examples'
                raw=np.load(folder/key/'output.npy')
                out=verify(s.run([folder/(key+'.npy')]),hashlib.sha256(raw.tobytes()).hexdigest())
                assert np.array_equal(out['patches'],raw)
        elif name=='yolo':
            for i,scene in enumerate(['bus','dog']):
                ref=e.read(e.V/f'runs/yolo/{i}-20/result.json')['rows'][0]
                verify(s.run([e.V/(scene+'.jpg')]),ref['sha'])
        elif name=='lfm3':
            archive=e.read(e.E/'188_adaptive/data-20261217-165507/188-1.json')
            bakery=e.read(e.E/'115_project_replay/visible.json')
            for t in archive:
                if t['case']!='bakery':continue
                i=t['turn']
                r=s.run([dict(messages=bakery[i]['messages'],reset=i==0,resume=i==3)],t['budget'])
                row=verify(r,t['generated_ids'])
                for key in ['prefix_source','cache_read_tokens','prefill_batch_tokens','stopped_on_eos']:
                    assert row[key]==t[key],key
            assert len(stats)==4
        elif name=='lfm':
            for f in e.read(e.L/'results.json')['8'][:2]:
                verify(s.run([f['prompt']],len(f['ids'])),f['ids'])
            def user(s):return dict(role='user',content=s)
            turns=[
                [user('What is the capital of France? Reply with the city name only.')],
                [user('Read these meeting notes. '+'The team discussed transport costs and maintenance for the city. '*100+
                      'The agreed project name was Blue River.'),dict(role='assistant',content='Understood.'),
                 user('What project name did we agree on? Answer only with its name.')],
                [user('What is the capital of Italy? Reply with the city name only.')]]
            for messages,ref in zip(turns,e.read(e.E/'071_native_cache/adaptive.json'),strict=True):
                row=verify(s.run([dict(messages=messages,reset=True)],32),ref['generated_ids']+[7])
                assert row['input_tokens']==ref['prompt_tokens'] and row['adaptive_steps']==ref['adaptive_steps']
        elif name=='lfm350':
            src=e.E/'203_inventory'
            prompts=e.read(src/'cases.json')
            for (prompt,limit),t in zip(prompts[:2],e.read(src/'lfm25-350m_npu_native.json')['trials'][:2],strict=True):
                verify(s.run([prompt],limit),t['raw']['generated_ids'])
        elif name=='gemma':
            for t,limit in zip(e.read(e.E/'204_gemma_int8/byte.json')['rows'][:2],[24,40],strict=True):
                verify(s.run([t['prompt']],limit),t['generated_ids'])
        assert len(stats)>=2
        assert e.read(s.path)==s.record
    assert all(not psutil.pid_exists(r['pid']) for r in stats)
    return stats

def main(names):
    assert __debug__ and all(n in e.MODELS for n in names)
    initial=e.core.p.current_mode()
    ac=(ctypes.c_ubyte*12)()
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1 and idle()
    dest=e.ROOT/'qa'/time.strftime('phase2-%Y%m%d-%H%M%S')
    dest.mkdir(parents=True)
    print(dest.name,flush=True)
    failed=[]
    try:
        with e.performance():
            for name in names:
                try:
                    stats=check(name,dest)
                    (dest/(name+'.json')).write_text(json.dumps(stats,indent=2))
                    print(name,'PASS',len(stats),flush=True)
                except Exception as ex:
                    failed.append(name)
                    (dest/(name+'.error')).write_text(traceback.format_exc(),encoding='utf8')
                    print(name,'FAIL',str(ex)[:175],flush=True)
                assert idle() and e.core.p.current_mode()=='performance'
    finally:
        status=dict(initial=initial,restored=e.core.p.current_mode(),idle=idle(),failed=failed)
        (dest/'power.json').write_text(json.dumps(status))
        print(status)
        assert status['initial']==status['restored'] and status['idle']
    return bool(failed)
if __name__=='__main__':
    sys.exit(main(sys.argv[1:] or ['vl','denoise','lfm350','gemma','lfm3','lfm','yolo']))
