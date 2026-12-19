"""Headless app checks. Offline fixtures, no changes to installed provider defaults."""
import os,json,sys,ctypes,subprocess,time,traceback
from pathlib import Path
from validate51 import live,case,e,idle,server,hidden

def win(alias,dest):
    messages,n,ids,text=case(alias)
    job=dict(kind='chat',id=1,messages=messages,max_tokens=n)
    p=subprocess.run([live.python,'-B','-X','utf8',e.ROOT/'winui.py',alias],creationflags=hidden,
        input=json.dumps(job)+'\n{"kind":"shutdown"}\n',encoding='utf8',capture_output=True,timeout=160,
        env=dict(os.environ,PHOENIX_QA_PROFILE=str(dest/'profiles')))
    (dest/(alias+'.txt')).write_text(p.stderr+'\n'+p.stdout,encoding='utf8')
    p.check_returncode()
    events=[json.loads(l) for l in p.stdout.splitlines()]
    row,=[r for r in events if r['kind']=='reply']
    pre,=[r['breath'] for r in events if r['kind']=='breath']
    assert pre['input']==row['prompt_tokens'] and pre['reserved_reply']==n
    assert row['breath']['mode']=='guided' and row['breath']['generated']==len(ids)
    assert row['generated_ids']==ids and row['device']=='Phoenix NPU1'
    assert row['generation_stop'] in ('eos','context','limit')
    assert row['response']==text and ''.join(r['text'] for r in events if r['kind']=='chunk')==text
    assert row['flow']['stages'][0]['tiles']==(20 if alias in ('lfm3','gemma4') else 8)

def llama(dest):
    with server('lfm3',dest,auth=False) as (url,http):
        messages,n,ids,text=case('lfm3')
        exe=e.ROOT.parent/'Phoenix AI/cache/llama-vulkan/llama-cli.exe'
        p=subprocess.run([exe,'--server-base',url,'--simple-io','--single-turn','--color','off',
                  '--no-display-prompt','-n',str(n),'-p',messages[0]['content']],
                  creationflags=hidden,stdin=subprocess.DEVNULL,capture_output=True,timeout=75)
        (dest/'cli.txt').write_bytes(p.stderr+b'\n'+p.stdout)
        assert p.returncode==0 and text in p.stdout.decode('utf8').splitlines()

def opencode(dest):
    with server('lfm3',dest) as (url,http):
        exe=Path(os.environ['APPDATA'])/'npm/node_modules/opencode-ai/bin/opencode.exe'
        home=dest/'test-home'
        work=home/'work'
        work.mkdir(parents=True)
        env={k:v for k,v in os.environ.items() if not k.startswith(('OPENCODE_','OPENAI_','ANTHROPIC_'))}
        env.update({'XDG_'+s.upper()+'_HOME':str(home/s) for s in ('data','config','state','cache')})
        cfg=e.read(e.ROOT.parent/'npu-openai/opencode.example.json')
        cfg['provider']['phoenix']['options']['baseURL']=url+'/v1'
        cfg.update(enabled_providers=['phoenix'],permission={'*':'deny'},share='disabled',
                   small_model='phoenix/lfm3-1.7b-npu',agent=dict(localtest=dict(mode='primary',
                   prompt='Answer the user with just one word. No tools.',tools={'*':False})))
        env.update(HOME=str(home),USERPROFILE=str(home),OPENCODE_DISABLE_MODELS_FETCH='1',
                   OPENCODE_DISABLE_AUTOUPDATE='1',OPENCODE_DISABLE_DEFAULT_PLUGINS='1',
                   OPENCODE_DISABLE_PROJECT_CONFIG='1',OPENCODE_DISABLE_CLAUDE_CODE='1',
                   OPENCODE_CONFIG_CONTENT=json.dumps(cfg))
        p=subprocess.run([exe,'run','--pure','--format','json','--title','Local test','--agent','localtest',
             '-m','phoenix/lfm3-1.7b-npu','What is the capital of France? Answer with one word.'],
             cwd=work,env=env,creationflags=hidden,stdin=subprocess.DEVNULL,capture_output=True,timeout=95)
        (dest/'opencode.txt').write_bytes(p.stderr+b'\n'+p.stdout)
        events=[json.loads(line) for line in p.stdout.splitlines() if line.startswith(b'{')]
        answer=''.join(x['part']['text'] for x in events if x['type']=='text')
        assert p.returncode==0 and answer.strip().rstrip('.')=='Paris',answer
        assert any(x['type']=='step_finish' for x in events)

def main(names):
    dest=e.ROOT/'qa'/time.strftime('clients-%Y%m%d-%H%M%S')
    ac=(ctypes.c_ubyte*12)()
    assert __debug__ and ctypes.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1 and idle()
    dest.mkdir()
    print(dest.name,flush=True)
    initial=e.core.p.current_mode()
    results={}
    try:
        with e.performance():
            for key in names:
                before=set(e.LOGS.iterdir())
                try:
                    if key=='opencode':opencode(dest)
                    elif key=='llama':llama(dest)
                    else:win(key,dest)
                    folder,=set(e.LOGS.iterdir())-before
                    rows=[e.read(f) for f in folder.glob('metrics-*.json')]
                    assert len(rows)>=(2 if key in ('llama','opencode','lfm3') else 1)
                    assert all(r['mode']=='performance' and r['rows'][0]['flow']['stages'][0]['tiles']==r['tiles'] for r in rows)
                    results[key]=dict(folder=folder.name,calls=len(rows),pid=rows[0]['pid'],tiles=rows[0]['tiles'])
                    print(key,'PASS',flush=True)
                except Exception:
                    results[key]=None
                    (dest/(key+'.error')).write_text(traceback.format_exc(),encoding='utf8')
                    print(key,'FAIL',flush=True)
                time.sleep(1)
                assert idle() and e.core.p.current_mode()=='performance'
    finally:
        state=dict(initial=initial,restored=e.core.p.current_mode(),idle=idle(),results=results)
        (dest/'results.json').write_text(json.dumps(state,indent=2))
        assert initial==state['restored'] and state['idle']
    return not all(results.values())

if __name__=='__main__':
    sys.exit(main(sys.argv[1:] or ['llama','opencode','230m','350m','gemma4','lfm3']))
