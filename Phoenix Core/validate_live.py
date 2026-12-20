"""Bounded device replay of 072 and 188 via the actual worker and server protocols."""
import ctypes,json,os,socket,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
import engine as e
from validate import idle
from stage import stage

models=Path(os.environ.get('BIONIC_MODELS',Path.home()/'.lmstudio/models/LiquidAI'))
q4=models/'LFM2.5-230M-GGUF/LFM2.5-230M-Q4_K_M.gguf'
qad=models/'LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf'
cases=[t for t in e.read(e.E/'188_adaptive/data-20261217-165507/188-1.json') if t['case']=='bakery'][:2]
prompts=e.read(e.E/'115_project_replay/visible.json')
python=e.core.p.PYTHON
hidden=subprocess.CREATE_NO_WINDOW


def imported(dest):
    archive=e.read(e.compat.GGUF/'results.json')['gguf']['answers']
    stats=[]
    for i,state in enumerate(('miss','hit')):
        case=archive[1-i]
        out=e.run(q4,[case['prompt']],24,cache=dest/'profiles')
        r=out['rows'][0]
        expected=case['reply']['generated_ids']+[7]
        assert r['ids']==expected and out['cache']==state
        assert out['tiles']==8 and out['columns']==[1,2,3,4] and r['prefill']==out['prefill']
        stats.append(dict(cache=state,ids=len(expected),flow=r['flow'],load=out['load_s'],
                          memory_mib=out['peak_worker_mib'],ms=r['ms'],tps=r['decode_tps']))
    assert stats[0]['flow']==stats[1]['flow']
    return stats


def winui(dest):
    jobs=[dict(kind='chat',id=i+1,messages=prompts[i]['messages'],max_tokens=c['budget'])
          for i,c in enumerate(cases)]+[dict(kind='shutdown')]
    with (dest/'winui.log').open('w') as log:
        out=subprocess.run([python,'-B','-X','utf8',e.ROOT/'winui.py'],
            input=''.join(json.dumps(j)+'\n' for j in jobs),stdout=subprocess.PIPE,stderr=log,
            encoding='utf8',timeout=130,creationflags=hidden,env=dict(os.environ,PHOENIX_QA_PROFILE=str(dest/'profiles')))
    (dest/'winui-events.jsonl').write_text(out.stdout,encoding='utf8')
    out.check_returncode()
    events=[json.loads(line) for line in out.stdout.splitlines()]
    assert any(r['kind']=='ready' for r in events)
    assert any(r['kind']=='chunk' for r in events)
    rows=[r for r in events if r['kind']=='reply']
    assert len(rows)==2
    for row,case in zip(rows,cases):
        assert row['generated_ids']==case['generated_ids'] and row['device']=='Phoenix NPU1'
        assert row['flow']['stages'][0]['tiles']==20 and row['prefix_source']==case['prefix_source']
    return [r['flow'] for r in rows]


def bionic(dest,pack=None):
    if pack is None:pack=stage()
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,body=None):
        data=json.dumps(body).encode() if body else None
        with client.open(f'http://127.0.0.1:{port}/'+path,data,timeout=65) as reply:
            if body and body.get('stream'):
                return reply.read().decode()
            return json.load(reply)
    with (dest/'bionic.log').open('w') as log:
        p=subprocess.Popen([pack/'llama-server.exe','-m',qad,'--host','127.0.0.1','--port',str(port),
             '-c','1024','-np','1','--no-warmup'],cwd=pack,stdout=log,stderr=log,creationflags=hidden,
             env=dict(os.environ,PHOENIX_QA_PROFILE=str(dest/'profiles')))
        try:
            deadline=time.monotonic()+100
            while time.monotonic()<deadline:
                if p.poll()!=None:
                    raise RuntimeError('Bionic exited '+str(p.returncode))
                try:
                    if request('health')['status']=='ok':
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('Bionic startup')
            assert request('props')['total_slots']==1
            prompt=request('apply-template',dict(messages=prompts[0]['messages']))['prompt']
            first=request('completion',dict(prompt=prompt,n_predict=cases[0]['budget'],cache_prompt=True))
            assert first['tokens']==cases[0]['generated_ids']
            stream=request('v1/chat/completions',dict(messages=prompts[1]['messages'],
                    max_tokens=cases[1]['budget'],cache_prompt=True,stream=True))
            (dest/'bionic-stream.txt').write_text(stream,encoding='utf8')
            text=''.join(json.loads(line[6:])['choices'][0]['delta'].get('content','')
                         for line in stream.splitlines() if line.startswith('data: {'))
            assert '[DONE]' in stream and text==cases[1]['response']
            return dict(ids=len(first['tokens']),stream_match=True)
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(10)


if __name__=='__main__':
    tests=dict(imported=imported,winui=winui,bionic=bionic)
    names=sys.argv[1:] or list(tests)
    dest=e.ROOT/'qa'/time.strftime('live-%Y%m%d-%H%M%S')
    ac=(ctypes.c_ubyte*12)()
    assert __debug__ and ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1 and idle()
    dest.mkdir(parents=True)
    print(dest.name,flush=True)
    initial=e.core.p.current_mode()
    failed=[]
    try:
        with e.performance():
            for name in names:
                try:
                    rows=tests[name](dest)
                    (dest/(name+'.json')).write_text(json.dumps(rows,indent=2))
                    print(name,'PASS',flush=True)
                except Exception as exc:
                    failed.append(name)
                    (dest/(name+'.error')).write_text(traceback.format_exc(),encoding='utf8')
                    print(name,'FAIL',str(exc)[:110],flush=True)
                time.sleep(1)
                assert idle() and e.core.p.current_mode()=='performance'
    finally:
        state=dict(initial=initial,restored=e.core.p.current_mode(),idle=idle(),failed=failed)
        (dest/'power.json').write_text(json.dumps(state))
        print(state)
        assert initial==state['restored'] and state['idle']
    sys.exit(bool(failed))
