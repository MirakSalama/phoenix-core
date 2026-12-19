"""Headless, isolated replay using the real terminal transport and the auto listener."""
import json,os,subprocess,sys,time,ctypes,traceback
from validate51 import e,idle,server,hidden
app=e.ROOT.parent/'Phoenix AI/apps/phoenix_terminal'
dest=e.ROOT/'qa'/time.strftime('terminal6-%Y%m%d-%H%M%S')
dest.mkdir()
print(dest.name,flush=True)
ac=(ctypes.c_ubyte*12)()
assert __debug__ and ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1 and idle()
old=e.core.p.current_mode()
before=set(e.LOGS.iterdir())
def cli(*args):
    p=subprocess.run([sys.executable,'-B',app/'cli.py',*args,'--json'],env=env,cwd=dest,timeout=145,
        creationflags=hidden,capture_output=True,encoding='utf8',errors='replace')
    with (dest/'cli.log').open('a',encoding='utf8') as log:log.write(p.stdout+p.stderr)
    p.check_returncode()
    return [json.loads(s) for s in p.stdout.splitlines() if s.strip()]

try:
    with e.performance(),server('auto',dest) as (url,http):
        env=dict(os.environ,PHOENIX_CORE_PORT=url.split(':')[-1],PHOENIX_CORE_KEY='npu',
                 PHOENIX_CORE_D1='0',PHOENIX_TERMINAL_STATE=str(dest/'private'),PYTHONUTF8='1')
        try:
            greeting=cli('run','hello')[-1]
            assert greeting['breath']['worker']=='lfm' and greeting['reply'].strip()
            answer=cli('run','What is the capital of France? Reply with only the city name.')[-1]
            assert answer['breath']['worker']=='lfm3' and answer['reply'].strip().rstrip('.')=='Paris'
            correction=cli('run','Correction: I meant Italy. Reply with only its capital city.','--resume',answer['session'])[-1]
            assert correction['reply'].strip().rstrip('.')=='Rome'
            status=cli('status')[-1]
            assert status['core']['breath']['worker']=='lfm3' and status['budget']['used']==correction['breath']['generated']
            assert not status['router_pid'] and not status['gatekeeper_pid']
            # Required input must survive a rejected, overfull request.
            bad=dict(model='phoenix-auto-npu',messages=[dict(role='user',content='required '*1100)])
            assert http.post('/v1/chat/completions',json=bad).status_code==400
            assert http.get('/phoenix/status').json()['breath']['state']=='held'
            ok=cli('run','What is the capital of Spain? Reply with only the city name.')[-1]
            assert ok['reply'].strip().rstrip('.')=='Madrid'
        finally:
            if list((dest/'private').glob('*/host.json')):cli('stop')
    runs=[]
    for folder in sorted(set(e.LOGS.iterdir())-before):
        rows=[e.read(f) for f in folder.glob('metrics-*.json')]
        assert len({row['pid'] for row in rows})==1 and all(row['mode']=='performance' for row in rows)
        runs.append(dict(model=rows[0]['model'],pid=rows[0]['pid'],tiles=rows[0]['tiles'],calls=len(rows),folder=folder.name))
    assert [r['tiles'] for r in runs]==[8,20] and runs[-1]['calls']>=4
    print('PASS',runs)
finally:
    restored=e.core.p.current_mode()
    (dest/'power.json').write_text(json.dumps(dict(initial=old,restored=restored,idle=idle())))
    assert old==restored and idle()
