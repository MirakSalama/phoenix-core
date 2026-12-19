"""One local synthetic repair, guarded approval and held-context exercise."""
import json,time,threading,sys,ctypes,traceback
from validate51 import server,e,idle
sys.path.insert(0,str(e.ROOT.parent/'Phoenix AI/apps/phoenix_terminal'))
from core_service import CoreService
from coding import run_repair

def repair(dest,url):
    folder=dest/'example'
    folder.mkdir()
    original='def add(a, b):\n    return a - b\n'
    (folder/'calc.py').write_text(original,encoding='utf8')
    (folder/'test_calc.py').write_text("import unittest\nfrom calc import add\nclass Check(unittest.TestCase):\n    def test_sum(self): self.assertEqual(add(4, 2), 6)\n",encoding='utf8')
    endpoint=CoreService(url.split(':')[-1])
    endpoint.key='npu'
    endpoint.begin()
    events=[]
    def emit(kind,**values):events.append(dict(kind=kind,**values))
    def approve(diff):
        return diff.splitlines()==['--- a/calc.py','+++ b/calc.py','@@ -1,2 +1,2 @@',' def add(a, b):','-    return a - b','+    return a + b']
    try:
        r=run_repair(folder,'Fix add in calc.py to add its arguments. Change only the return line.',
            ['python','-m','unittest','test_calc'],endpoint,threading.Event(),emit,approve,team_size=2)
        r.pop('undo',None)
        if r['status']=='passed':
            assert (folder/'calc.py').read_text()==original.replace('a - b','a + b')
            # Evaluate only the exact allowlisted source and compare held-out inputs.
            namespace={}
            exec((folder/'calc.py').read_text(),{'__builtins__':{}},namespace)
            assert all(namespace['add'](a,b)==a+b for a in range(-4,5) for b in range(-4,5))
            r['held_out']=81
        else:
            assert (folder/'calc.py').read_text()==original
        print('repair',r['status'],r.get('held_out',0))
        (dest/'repair.json').write_text(json.dumps(r,indent=2))
        assert r['status']=='passed'
    except ValueError as error:
        assert (folder/'calc.py').read_text()==original
        print('repair held',str(error)[:90])
        raise
    finally:(dest/'events.json').write_text(json.dumps(events,indent=2))

def main():
    dest=e.ROOT/'qa'/time.strftime('policy6-%Y%m%d-%H%M%S')
    dest.mkdir()
    print(dest.name,flush=True)
    ac=(ctypes.c_ubyte*12)()
    assert __debug__ and ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1 and idle()
    initial=e.core.p.current_mode()
    try:
        only_repair='--repair' in sys.argv
        with e.performance(),server('lfm3',dest,evaluation=None if only_repair else 'independent') as (url,http):
            if only_repair:
                repair(dest,url)
                return
            payload=dict(model='lfm3-1.7b-npu',max_tokens=12,messages=[dict(role='user',content='Which city? Reply with just its name.')])
            evidence=[dict(source='plan',text='The city is Alexandria.'),dict(source='extra',text='archived '*1000,optional=True)]
            for mode in ('guided','assisted','independent'):
                r=http.post('/v1/chat/completions',json=dict(payload,phoenix=dict(evidence=evidence,max_autonomy=mode)))
                if mode=='guided':
                    assert r.status_code==400 and http.get('/phoenix/status').json()['breath']['state']=='held'
                    print('guided held')
                    continue
                data=r.raise_for_status().json()
                report=data['phoenix']['breath']
                assert report['omitted']==1 and report['retries']==int(mode=='assisted')
                answer=data['choices'][0]['message']['content']
                print(mode,answer[:35],report['retries'])
                assert answer.strip().rstrip('.')=='Alexandria'
            repair(dest,url)
    finally:
        state=dict(initial=initial,restored=e.core.p.current_mode(),idle=idle())
        (dest/'power.json').write_text(json.dumps(state))
        assert state['restored']==initial and state['idle']

if __name__=='__main__':main()
