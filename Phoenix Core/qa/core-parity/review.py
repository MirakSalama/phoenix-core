"""One bounded validation of the existing adapters. No benchmarking or tuning."""
import sys,os,json,ctypes,time,traceback,subprocess,threading
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[1]))
import clients51,validate51 as v,stage
from contextlib import nullcontext
from validate51 import live,e,idle,server,case,hidden
app=e.ROOT.parent/'Phoenix AI/dist/Phoenix-AI-Portable-win-x64/App'
dest=base/time.strftime('%Y%m%d-%H%M%S')
summary={}

def gateway(alias,here):
    msgs,n,ids,answer=case(alias)
    checks={}
    with server(alias,here) as (url,http):
        v.verify(alias,url,http,here,checks)
        body=dict(model=http.get('/v1/models').json()['data'][0]['id'],messages=msgs,max_tokens=n)
        for label,path,data in [('ollama','/api/chat',dict(model=body['model'],messages=msgs,stream=False,options=dict(num_predict=n))),
                                ('lmstudio','/api/v0/chat/completions',body)]:
            row=http.post(path,json=data).raise_for_status().json()
            content=(row['message'] if label=='ollama' else row['choices'][0]['message'])['content']
            assert content==answer and row['phoenix']['generated_ids']==ids,label
            assert row['phoenix']['device']=='Phoenix NPU1'
            checks[label]=True
        if alias=='lfm3':
            nextcase=live.cases[1]
            follow=dict(body,messages=live.prompts[1]['messages'],max_tokens=nextcase['budget'])
            row=http.post('/v1/chat/completions',json=follow).raise_for_status().json()
            assert row['choices'][0]['message']['content']==nextcase['response']
            assert row['phoenix']['generated_ids']==nextcase['generated_ids']
            checks['follow']=True
    return checks

def terminal(here,standalone=False):
    # Exercise the real Core launcher settings on a private port and synthetic history.
    with (nullcontext((None,None)) if standalone else server('auto',here)) as (url,http):
        env=dict(os.environ,PHOENIX_QA_PROFILE=str(here/'profiles'),
                 PHOENIX_CORE_D1='1',PHOENIX_MAX_AUTONOMY='guided',PHOENIX_TERMINAL_STATE=str(here/'private'),PYTHONUTF8='1')
        if standalone:
            for k in ('PHOENIX_CORE_PORT','PHOENIX_CORE_KEY','PHOENIX_CORE_HOME','PHOENIX_CORE_DISABLE'):
                env.pop(k,None)
        else:
            env.update(PHOENIX_CORE_PORT=url.split(':')[-1],PHOENIX_CORE_KEY='npu')
        def cli(*args):
            p=subprocess.run([sys.executable,'-B',app/'apps/phoenix_terminal/cli.py',*args,'--json'],cwd=here,
                env=env,timeout=140,capture_output=True,encoding='utf8',creationflags=hidden)
            with (here/'cli.log').open('a',encoding='utf8') as f:f.write(p.stdout+p.stderr)
            p.check_returncode()
            return json.loads(p.stdout.strip().splitlines()[-1])
        answers=[]
        try:
            greeting=cli('run','hello')
            assert greeting['breath']['worker']=='lfm' and greeting['reply'].strip()
            # Replay the same terminal system message and history through the SDK protocol.
            transcript=[dict(role='system',content='You are Phoenix, a local assistant. Never claim actions without tool evidence. Request /test for code edits.')]
            session=[]
            for question,city in [('What is the capital of France? Reply with only the city name.','Paris'),
                                  ('Correction: I meant Italy. Reply with only its capital city.','Rome')]:
                row=cli('run',question,*session)
                session=['--resume',row['session']]
                assert row['breath']['worker']=='lfm3' and row['reply'].strip().rstrip('.')==city
                transcript.append(dict(role='user',content=question))
                if standalone:
                    assert cli('status')['core']['local']
                    answers.append(row['reply'])
                    continue
                result=http.post('/v1/chat/completions',json=dict(messages=transcript,model='phoenix-auto-npu',
                    max_tokens=96,phoenix=dict(role='writer',max_autonomy='guided'))).raise_for_status().json()
                assert result['choices'][0]['message']['content']==row['reply']
                transcript.append(dict(role='assistant',content=row['reply']))
                answers.append(row['reply'])
            device=cli('status')['router_device']
            assert device and 'RTX' in device
            return dict(answers=answers,router=device)
        finally:
            if list((here/'private').glob('*/*.json')):cli('stop')

def packaged(here):
    probe=base.parent/'consolidation-1.0/bin/Release/net10.0/Probe.dll'
    messages,n,ids,text=case('lfm3')
    job=dict(kind='chat',id=1,messages=messages,max_tokens=n)
    env=dict(os.environ,PHOENIX_QA_PROFILE=str(here/'profiles'))
    for k in ('PHOENIX_CORE_HOME','PHOENIX_CORE_DISABLE'):env.pop(k,None)
    p=subprocess.run(['dotnet',probe,app,'Lfm3'],input=json.dumps(job)+'\n',encoding='utf8',
        capture_output=True,timeout=155,env=env,creationflags=hidden)
    (here/'probe.log').write_text(p.stderr+'\n'+p.stdout,encoding='utf8')
    p.check_returncode()
    events=[json.loads(l) for l in p.stdout.splitlines()]
    row,=[r for r in events if r['kind']=='reply']
    assert row['device']=='Phoenix NPU1' and row['generated_ids']==ids and row['response']==text
    assert ''.join(r['text'] for r in events if r['kind']=='chunk')==text
    return dict(compiled=True,preview=False,tokens=len(ids))

def run(key):
    here=dest/key
    here.mkdir()
    prior=set(e.LOGS.iterdir())
    try:
        if key.startswith('api-'): proof=gateway(key[4:],here)
        elif key.startswith('desktop-'):proof=clients51.win(key[8:],here)
        elif key=='packaged':proof=packaged(here)
        elif key in ('terminal','standalone'):proof=terminal(here,key=='standalone')
        elif key in ('bionic','installed-bionic'):
            # Inspect the actual development pack in place, without rebuilding it.
            pack=stage.INSTALLED if key=='installed-bionic' else stage.PACK
            assert (pack/'core.txt').read_text().strip()==str(e.ROOT)
            assert all((pack/t['name']).is_file() for t in e.read(pack/'backend-manifest.json')['target_libraries'])
            proof=live.bionic(here,pack=pack)
        elif key in ('llama','opencode'):proof=getattr(clients51,key)(here)
        elif key=='gguf':proof=live.imported(here)
        else:raise ValueError(key)
        rows=[]
        for folder in sorted(set(e.LOGS.iterdir())-prior):
            rows.extend(e.read(f) for f in folder.glob('metrics-*.json'))
        assert rows and all(r['mode']=='performance' and r['columns']==([1,2,3,4] if r['tiles']==8 else list(range(5))) for r in rows)
        summary[key]=dict(ok=True,calls=len(rows),models=sorted({r['model'] for r in rows}),pids=sorted({r['pid'] for r in rows}),proof=proof)
    except Exception:
        (here/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        summary[key]=dict(ok=False)
    print(key,summary[key]['ok'],flush=True)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    assert idle() and e.core.p.current_mode()=='performance'

if __name__=='__main__':
    ac=(ctypes.c_ubyte*12)()
    assert __debug__ and ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1 and idle()
    old=e.core.p.current_mode()
    dest.mkdir()
    print(dest.name,flush=True)
    try:
        with e.performance():
            keys=[p+'-'+a for a in ('lfm3','230m','350m','gemma4') for p in ('api','desktop')]
            for key in sys.argv[1:] or keys+['terminal','standalone','bionic','llama','opencode','gguf']:
                run(key)
    finally:
        state=dict(initial=old,restored=e.core.p.current_mode(),idle=idle())
        (dest/'power.json').write_text(json.dumps(state))
        assert old==state['restored'] and state['idle']
    sys.exit(int(any(not item['ok'] for item in summary.values())))
