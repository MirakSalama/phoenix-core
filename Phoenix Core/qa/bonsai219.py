"""Test deployed adapters without opening any UI or changing Bionic settings."""
import sys,time,json,subprocess as sp,os,psutil,socket,urllib.request as web
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from validate import e, idle
hidden=sp.CREATE_NO_WINDOW
from stage_bonsai import installed
from bonsai_core import PATHS,LAB
app=e.route.P/'App'
dest=root/'qa'/'bonsai219'/time.strftime('%Y%m%d-%H%M%S')
if __name__=='__main__':dest.mkdir(parents=True)
env=dict(os.environ,PHOENIX_QA_PROFILE=str(dest/'profiles'))
for key in ('PHOENIX_CORE_HOME','PHOENIX_CORE_DISABLE'):env.pop(key,None)
messages=[dict(role='user',content='Capital of France? Answer in one word.')]
def desktop(n,limit=3):
    probe=root/'qa/consolidation-1.0/bin/Release/net10.0/Probe.dll'
    job=dict(kind='chat',id=1,messages=messages,max_tokens=limit)
    p=sp.run(['dotnet',probe,app,'Bonsai'+n],input=json.dumps(job)+'\n',encoding='utf8',
          capture_output=True,timeout=380,env=env,creationflags=hidden)
    (dest/f'{n}-desktop.log').write_text(p.stderr+'\n'+p.stdout,encoding='utf8')
    p.check_returncode()
    events=[json.loads(l) for l in p.stdout.splitlines()]
    row,=[r for r in events if r['kind']=='reply']
    assert row['device']=='Phoenix NPU1' and row['breath']['worker']=='bonsai'+n
    assert ''.join(r['text'] for r in events if r['kind']=='chunk')==row['response']
    return row
def bionic(n,chat,*,limit=None):
    model=PATHS['bonsai'+n]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    def request(route,obj=None):
        data=json.dumps(obj).encode() if obj is not None else None
        req=web.Request('http://127.0.0.1:'+str(port)+'/'+route,data,{'Content-Type':'application/json'})
        with web.build_opener(web.ProxyHandler({})).open(req,timeout=350) as resp:return json.load(resp)
    with (dest/f'{n}-bionic.log').open('w') as log:
        p=sp.Popen([installed/'llama-server.exe','-m',model,'--port',str(port),'-c','1024'],env=env,
            cwd=installed,stdout=log,stderr=sp.STDOUT,creationflags=hidden)
        try:
            deadline=time.monotonic()+60
            while time.monotonic()<deadline and p.poll() is None:
                try:
                    if request('health')['status']=='ok':break
                except OSError:time.sleep(.35)
            else:raise RuntimeError('Bionic adapter did not become ready')
            props=request('props')
            assert props['model_path']==str(model) and '<|im_start|>' in props['chat_template']
            if limit is not None:
                answer=request('v1/chat/completions',dict(messages=messages,max_tokens=limit))
                (dest/f'{n}-chat.json').write_text(json.dumps(answer,indent=2))
                return answer
            body=dict(prompt='The capital of France is',n_predict=3,cache_prompt=False)
            result=request('completion',body)
            (dest/f'{n}-raw.json').write_text(json.dumps(result,indent=2))
            ref=e.read(root/'qa/bonsai226/fixtures.json')[n][0]
            ids=[x for x in ref['tokens'] if x!=248046]
            assert result['tokens']==ids and result['content'].strip()=='Paris.' and result['phoenix']['device']=='Phoenix NPU1'
            if chat:
                answer=request('v1/chat/completions',dict(messages=messages,max_tokens=3))
                (dest/f'{n}-chat.json').write_text(json.dumps(answer,indent=2))
                return answer['phoenix']['generated_ids']
            return ids
        finally:
            p.terminate()
            p.wait(timeout=10)
            time.sleep(1)
def run():
    assert __debug__ and idle()
    mode=e.core.p.current_mode()
    print(dest.name,flush=True)
    with e.performance():
        for case in sys.argv[1:]:
            kind,n=case.split('-')
            assert idle()
            available=psutil.virtual_memory().available
            if available<PATHS['bonsai'+n].stat().st_size*1.25+1600*2**20:
                raise RuntimeError('Low RAM for '+case+' '+str(available))
            before=set(e.LOGS.iterdir())
            if kind=='desktop':ids=desktop(n)['generated_ids']
            else:ids=bionic(n,kind=='both')
            folder,=set(e.LOGS.iterdir())-before
            results=[e.read(f) for f in sorted(folder.glob('metrics-*.json'))]
            assert results and all(r['model']=='bonsai'+n and r['columns']==[1,2,3,4] and r['rows'][0]['exact'] for r in results)
            (dest/(case+'.json')).write_text(json.dumps(results,indent=2))
            assert idle() and e.core.p.current_mode()=='performance'
            row=results[0]['rows'][0]
            print(case,ids,row['strategy'],round(results[0]['load_s'],2),round(row['decode_tps'],3),round(results[0]['peak_worker_mib']),row['calibration_hit'],flush=True)
    assert idle() and mode==e.core.p.current_mode()
if __name__=='__main__':run()
