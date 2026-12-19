"""Real local clients and NPU evidence. Run with system Python and QA-only SDKs."""
import contextlib, json, os, socket, subprocess, sys, time, traceback, ctypes
from pathlib import Path
import validate_live as live
from validate_live import e, idle, hidden
sys.path.insert(0,str(e.ROOT/'qa/sdk51'))
import httpx,openai,ollama

def case(alias):
    if alias=='lfm3':
        c=live.cases[0]
        return live.prompts[0]['messages'], c['budget'],c['generated_ids'],c['response']
    if alias=='230m':
        c=e.read(e.L/'results.json')['8'][0]
        prompt,n,ids,text=c['prompt'],len(c['ids']),c['ids'][:-1],c['answer']
    elif alias=='350m':
        src=e.E/'203_inventory'
        prompt,n=e.read(src/'cases.json')[0]
        c=e.read(src/'lfm25-350m_npu_native.json')['trials'][0]['raw']
        ids,text=c['generated_ids'],c['response']
    else:
        c=e.read(e.E/'204_gemma_int8/byte.json')['rows'][0]
        prompt,n,ids,text=c['prompt'],24,c['generated_ids'],c['response']
    return [dict(role='user',content=prompt)],n,ids,text

@contextlib.contextmanager
def server(alias,dest,*,auth=True,evaluation=None):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    with (dest/(alias+'.log')).open('a') as log,httpx.Client(base_url=url,timeout=120,trust_env=False,
            headers={'Authorization':'Bearer npu'}) as http:
        p=subprocess.Popen([live.python,'-B','-X','utf8',e.ROOT.parent/'npu-openai/server.py','--model',alias,
            '--port',str(port),*(['--api-key','npu'] if auth else []),'--shutdown-on-eof',
            *(['--evaluate-mode',evaluation] if evaluation else [])],stdin=subprocess.PIPE,
            stdout=log,stderr=log,creationflags=hidden,env=dict(os.environ,PHOENIX_QA_PROFILE=str(dest/'profiles')))
        try:
            deadline=time.monotonic()+100
            while time.monotonic()<deadline:
                if p.poll()!=None:raise RuntimeError('server exited')
                try:
                    if http.get('/health').json()['status']=='ok':break
                except httpx.ConnectError:time.sleep(.4)
            else:raise TimeoutError('startup')
            yield url,http
        finally:
            p.stdin.close()
            try:p.wait(120)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                raise

def verify(alias,url,http,dest,stats):
    messages,n,ids,text=case(alias)
    api=openai.OpenAI(base_url=url+'/v1',api_key='npu',http_client=http,max_retries=0)
    name=api.models.list().data[0].id
    cfg=e.read(e.ROOT.parent/'npu-openai/opencode.example.json')['provider']['phoenix']
    assert name in cfg['models']
    payload=dict(messages=messages,max_tokens=n,model=name)
    assert http.get('/v1/models',headers={'Authorization':'Bearer bad'}).status_code==403
    assert http.get('/v1/models',headers={'Origin':'https://example.invalid'}).status_code==403
    for override in (dict(model='other'),dict(tools=[{}]),dict(messages=[])):
        assert http.post('/v1/chat/completions',json=payload|override).status_code in (400,404)
    first=api.chat.completions.create(**payload)
    assert first.choices[0].message.content==text and first.phoenix['generated_ids']==ids,first.phoenix
    assert first.phoenix['device']=='Phoenix NPU1' and first.usage.completion_tokens==len(ids)
    stats['openai']=first.phoenix
    b=first.phoenix['breath']
    assert b['input']==first.usage.prompt_tokens and b['mode']=='guided'
    assert http.get('/phoenix/status').json()['breath']==b
    streamed=list(api.chat.completions.create(**payload,stream=True))
    assert ''.join(c.choices[0].delta.content or '' for c in streamed)==text
    assert streamed[-1].phoenix['generated_ids']==ids
    stats['sse']=True
    if alias!='lfm3':
        assert http.post('/v1/chat/completions',json=payload|dict(messages=[
            dict(role='user',content='word '*4500)])).status_code==400
        assert api.chat.completions.create(**payload).phoenix['generated_ids']==ids
        return
    tagged=api.chat.completions.create(model=name,messages=messages,max_tokens=n,stop=' entrance')
    assert tagged.choices[0].message.content=='East' and not tagged.phoenix['generated_ids']
    o=ollama.Client(host=url,headers={'Authorization':'Bearer npu'},trust_env=False,timeout=90)
    with o._client:
        assert o.list().models[0].model==name and o.show(name).capabilities==['completion']
        resp=o.chat(model=name,messages=messages,options={'num_predict':n})
        assert resp.message.content==text and resp.eval_count==len(ids)
        follow=list(o.chat(model=name,messages=live.prompts[1]['messages'],options={'num_predict':2},stream=True))
        assert ''.join(x.message.content for x in follow)==live.cases[1]['response'] and follow[-1].done
        assert o.generate(model=name,prompt=messages[-1]['content'],options={'num_predict':n}).response==text
    stats['ollama']=True
    assert http.get('/api/v0/models').json()['data'][0]['id']==name
    lm=http.post('/api/v0/chat/completions',json=payload).raise_for_status().json()
    assert lm['phoenix']['generated_ids']==ids
    stats['lm_rest']=True
    prompt=http.post('/apply-template',json=dict(messages=messages)).json()['prompt']
    tokens=http.post('/tokenize',json=dict(content=prompt)).json()['tokens']
    proc=subprocess.run([e.ROOT.parent/'Phoenix AI/cache/llama-vulkan/llama-tokenize.exe','-m',live.qad,
         '--no-bos','--stdin','--ids','--log-disable'],input=prompt.encode(),capture_output=True,
         timeout=30,creationflags=hidden,check=True)
    native=json.loads(proc.stdout)
    assert native==tokens,(native[:6],tokens[:6],len(native),len(tokens))
    raw=http.post('/completion',json=dict(prompt=native,n_predict=n)).raise_for_status().json()
    assert raw['content']==text and raw['tokens']==ids
    assert api.completions.create(model=name,prompt=prompt,max_tokens=n).choices[0].text==text
    stats['llama_tokenizer']=True

def batch(names):
    dest=e.ROOT/'qa'/time.strftime('api-%Y%m%d-%H%M%S')
    ac=(ctypes.c_ubyte*12)()
    assert __debug__ and ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1 and idle()
    dest.mkdir()
    print(dest.name,flush=True)
    initial=e.core.p.current_mode()
    failed=[]
    try:
        with e.performance():
            for alias in names:
                stats={}
                before=set(e.LOGS.iterdir())
                try:
                    with server(alias,dest) as (url,http):
                        verify(alias,url,http,dest,stats)
                    folder,=set(e.LOGS.iterdir())-before
                    rows=[e.read(f) for f in folder.glob('metrics-*.json')]
                    tiles=20 if alias in ('gemma4','lfm3') else 8
                    assert len(rows)>=2 and len({r['pid'] for r in rows})==1
                    assert all(r['mode']=='performance' and r['tiles']==tiles and
                        r['columns']==([1,2,3,4] if tiles==8 else list(range(5))) and
                        r['rows'][0]['flow']['stages'][0]['tiles']==tiles for r in rows)
                    stats.update(folder=folder.name,calls=len(rows),pid=rows[0]['pid'],tiles=tiles)
                    print(alias,'PASS',len(rows),tiles,flush=True)
                except Exception as exc:
                    failed.append(alias)
                    (dest/(alias+'.error')).write_text(traceback.format_exc(),encoding='utf8')
                    print(alias,'FAIL',str(exc)[:100],flush=True)
                (dest/(alias+'.json')).write_text(json.dumps(stats,indent=2))
                time.sleep(1)
                assert idle() and e.core.p.current_mode()=='performance'
    finally:
        state=dict(initial=initial,restored=e.core.p.current_mode(),idle=idle(),failed=failed)
        (dest/'power.json').write_text(json.dumps(state))
        print(state)
        assert initial==state['restored'] and state['idle']
    return bool(failed)

if __name__=='__main__':
    sys.exit(batch(sys.argv[1:] or ['lfm3','230m','350m','gemma4']))
