"""Live Bionic desktop service parity. Run from Phoenix Core with the app open."""
import json, os, subprocess as sp, sys, time, urllib.request as web
from pathlib import Path
qa=Path(__file__).resolve().parent
root=qa.parents[1]
sys.path.insert(0,str(root))
from validate51 import e,idle
cli=Path(os.environ['BIONIC_LMS_CLI'])
home=Path(os.environ['BIONIC_APP_DATA'])/'.internal'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def selected():
    s=read(home/'backend-preferences-v2.json')
    key=s['formatDefaults']['gguf']
    return key+'@'+s['versions'][key]
target='phoenix-core-lfm3-win-x86_64-avx2@1.0.0'
tag='phoenix-core-desktop-qa'
out=qa/time.strftime('bionic-%Y%m%d-%H%M%S')
out.mkdir()
print(out.name,flush=True)
def lms(*args,timeout=90):
    p=sp.run([str(cli),*args],creationflags=sp.CREATE_NO_WINDOW,capture_output=True,encoding='utf8',errors='replace',timeout=timeout)
    with (out/'cli.log').open('a',encoding='utf8') as f:f.write(' '.join(args)+'\n'+p.stdout+p.stderr+'\n')
    if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-420:])
    return (p.stdout.strip() or p.stderr.strip()) if '--json' in args else (p.stdout+p.stderr).strip()
def select(key):
    lms('runtime','select',key)
    for i in range(12):
        if selected()==key:return
        time.sleep(.4)
    raise RuntimeError('Runtime selection did not persist: '+selected())
def chat(messages):
    body=dict(model=tag,messages=messages,temperature=0,max_tokens=32,stream=False)
    req=web.Request('http://127.0.0.1:1235/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    try:
        with web.build_opener(web.ProxyHandler({})).open(req,timeout=80) as r:return json.load(r)
    except web.HTTPError as ex: raise RuntimeError(ex.read().decode()[:380])
def metrics():
    return set(e.LOGS.glob('*/metrics-*.json'))
if __name__=='__main__':
    assert __debug__ and idle()
    prev=selected()
    assert prev=='phoenix-xdna1-win-x86_64-avx2@0.6.1'
    conf=read(home/'http-server-config.json')
    assert conf['port']==1235 and conf['networkInterface']=='127.0.0.1' and not conf['cors']
    assert 'not running' in lms('server','status') and json.loads(lms('ps','--json'))==[]
    assert target in lms('runtime','ls')
    cases=read(root.parent/'Phoenix AI/experiments/115_project_replay/visible.json')
    report=dict(previous=prev,answers=[])
    started=loading=False
    power=e.core.p.current_mode()
    try:
        with e.performance():
            try:
                select(target)
                report['selected']=selected()
                print('selected',selected(),flush=True)
                loading=True
                model,=[m for m in json.loads(lms('ls','--json')) if m.get('modelKey')=='lfm3-1.7b']
                assert model['path']=='LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf'
                lms('load',model['modelKey'],'--identifier',tag,'--gpu','off','-c','1024','-y',timeout=135)
                assert tag in lms('ps','--json')
                log=Path.home()/'AppData/Roaming/Bionic/logs/main.log'
                pos=log.stat().st_size
                started=True
                lms('server','start','--bind','127.0.0.1','--port','1235')
                with log.open('rb') as f:
                    f.seek(pos)
                    assert b'[SystemExternalAPIProvider] 1235 false 127.0.0.1' in f.read()
                with web.build_opener(web.ProxyHandler({})).open('http://127.0.0.1:1235/v1/models',timeout=10) as reply:
                    assert tag in [m['id'] for m in json.load(reply)['data']]
                report['desktopListenerConfirmed']=True
                for i in range(2):
                    ref,=[v for v in map(json.loads,(qa/f'full-{i}.log').read_text().strip().splitlines()) if v.get('kind')=='reply']
                    messages=cases[i]['messages']
                    if i:assert messages[-2]['content']==report['answers'][-1]['text']
                    before=metrics()
                    response=chat(messages)
                    (out/f'answer-{i}.json').write_text(json.dumps(response,indent=2))
                    rows=[read(f) for f in sorted(metrics()-before)]
                    assert rows and all(r['model']=='lfm3' and r['mode']=='performance' for r in rows),'Missing LFM3 NPU evidence'
                    choice=response['choices'][0]
                    info=dict(text=choice['message']['content'],finish=choice['finish_reason'],pid=rows[-1]['pid'],tiles=rows[-1]['tiles'],mode=rows[-1]['mode'],match=choice['message']['content']==ref['response'])
                    report['answers'].append(info)
                    print(info,flush=True)
                    assert info['match'] and info['finish']=='stop'
                tree="$n="+str(int(info['pid']))+"; for($i=0;$i -lt 10 -and $n;$i++){ $p=Get-CimInstance Win32_Process -Filter ('ProcessId='+$n); if(!$p){break}; $p.Name; if($p.Name -eq 'Bionic.exe'){break}; $n=$p.ParentProcessId }"
                report['parents']=sp.check_output(['powershell.exe','-NoProfile','-Command',tree],creationflags=sp.CREATE_NO_WINDOW,text=True).splitlines()
                print(report['parents'])
            finally:
                try:
                    if started and 'not running' not in lms('server','status'): lms('server','stop')
                finally:
                    try:
                        if loading and tag in lms('ps','--json'):lms('unload',tag)
                    finally:
                        if selected()==target:select(prev)
    finally:
        time.sleep(2)
        report.update(restored=selected(),power=e.core.p.current_mode(),idle=idle(),server=lms('server','status'))
        (out/'report.json').write_text(json.dumps(report,indent=2))
        print('restored',report['restored'],report['power'],report['idle'],report['server'])
        assert report['restored']==prev and report['power']==power and report['idle'] and 'not running' in report['server']
