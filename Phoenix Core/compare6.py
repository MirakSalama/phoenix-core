"""Run NPU chat comparisons without changing the installed runtimes."""
import ctypes, json, statistics, sys, time, traceback
from validate51 import server, e, idle

def turn(q,expected,source='',copies=0,history=()):
    evidence=[{'source':'dispatch.txt','text':source} for _ in range(copies)]
    messages=[dict(role=r,content=c) for r,c in history]+[dict(role='user',content=q)]
    return messages,evidence,expected

def fixtures():
    shipment='Shipment BX7 is due on Friday. The driver will collect the sealed crates at the south gate. The receiving clerk is Nadia. Reference number 682. The packing slip is in the blue folder.'
    schedule='The maintenance visit is booked for Tuesday at 14:30. The repair technician is Mina. Bring the replacement cable and the signed service sheet. Check in at reception first.'
    return {
      'direct':turn('What is the capital of Japan? Reply with just the city name.','Tokyo'),
      'shipment':turn('Who is the receiving clerk? Reply with the name only.','Nadia',shipment,3),
      'follow':turn('Which gate? Answer with just the direction.','south',shipment,1,
                      [('user','Track order BX7.'),('assistant','Order BX7.')]),
      'repair':turn('What day is the maintenance visit? Reply with the weekday only.','Tuesday',schedule,3),
      'correction':turn('Correction: move the appointment to Monday. What day is it now? Reply with the weekday only.','Monday',
                     history=[('user','Schedule the appointment on Friday.'),('assistant','Friday.')]),
      'single':turn('Who is the repair technician? Reply with the name only.','Mina',schedule,1),
    }

def body(name,phase):
    messages,evidence,expected=fixtures()[name]
    data=dict(model='lfm3-1.7b-npu',messages=messages,max_tokens=12)
    if phase=='before':
        prefix=''.join('['+x['source']+']\n'+x['text']+'\n\n' for x in evidence)
        messages[-1]['content']=prefix+messages[-1]['content']
    else:
        data['phoenix']=dict(evidence=evidence,max_autonomy=phase)
    return data,expected

def run(phase):
    dest=e.ROOT/'qa'/time.strftime('phase6-'+phase+'-%Y%m%d-%H%M%S')
    ac=(ctypes.c_ubyte*12)()
    assert __debug__ and ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1 and idle()
    dest.mkdir()
    print(dest.name,flush=True)
    before=set(e.LOGS.iterdir())
    initial=e.core.p.current_mode()
    results=[]
    try:
        with e.performance(), server('lfm3',dest,evaluation=None if phase=='before' else phase) as (url,http):
            folder,=set(e.LOGS.iterdir())-before
            for key in fixtures():
                payload,expected=body(key,phase)
                t=time.perf_counter()
                r=http.post('/v1/chat/completions',json=payload)
                elapsed=time.perf_counter()-t
                if r.status_code!=200:raise RuntimeError(r.text[:250])
                reply=r.json()
                answer=reply['choices'][0]['message']['content']
                info=reply['phoenix']
                if phase!='before':
                    assert info['breath']['mode']==phase and info['breath']['evaluation']
                usage=reply['usage']
                stats=e.read(folder/f'metrics-{len(results)+2}.json')
                assert stats['mode']=='performance' and stats['columns']==list(range(5)) and stats['tiles']==20
                assert info['device']=='Phoenix NPU1'
                result=dict(task=key,seconds=elapsed,first_s=info['time_to_first_token_s'],
                    uncached=usage['prompt_tokens']-info['cache_read_tokens'],generated=usage['completion_tokens'],
                    correct=answer.strip().rstrip('.').lower()==expected.lower(),answer=answer,
                    finish=reply['choices'][0]['finish_reason'],peak_mib=stats['peak_worker_mib'],
                    folder=folder.name,pid=stats['pid'],breath=info.get('breath'))
                results.append(result)
                (dest/'cases.json').write_text(json.dumps(results,indent=2))
    finally:
        state=dict(initial=initial,restored=e.core.p.current_mode(),idle=idle())
        (dest/'power.json').write_text(json.dumps(state))
        assert state['restored']==initial and state['idle']
    print(sum(x['correct'] for x in results),len(results),sum(x['uncached'] for x in results),round(sum(x['seconds'] for x in results),2))
    assert len({x['pid'] for x in results})==1
    return results

if __name__=='__main__':
    for phase in sys.argv[1:]:
        assert phase in ('before','guided','assisted','independent')
        run(phase)
