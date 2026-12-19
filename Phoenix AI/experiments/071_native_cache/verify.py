"""Use the installed Phoenix host's serialized NPU bridge, isolated from personal chats."""
import sys,os,json,threading
from pathlib import Path
here=Path(__file__).resolve().parent
app=here.parent.parent/'dist/Phoenix-AI-Portable-win-x64/App'
sys.path.insert(0,str(app/'apps/phoenix_terminal'))
from shared_bridge import SharedBridge
bridge=SharedBridge(app)
def user(text):return dict(role='user',content=text)
cases=[
    ('short',[user('What is the capital of France? Reply with the city name only.')]),
    ('long',[user('Read these meeting notes. '+'The team discussed transport costs and maintenance for the city. '*100+
        'The agreed project name was Blue River.'),dict(role='assistant',content='Understood.'),
        user('What project name did we agree on? Answer only with its name.')]),
    ('short_again',[user('What is the capital of Italy? Reply with the city name only.')])]
mode=sys.argv[1]
assert mode in ('baseline','adaptive')
rows=[]
try:
    for label,messages in cases:
        reply=bridge.request(dict(kind='chat',messages=messages,max_tokens=32),threading.Event(),lambda e:None)
        rows.append(reply)
        (here/(mode+'.json')).write_text(json.dumps(rows,indent=2))
        print(label,reply['prompt_tokens'],reply['device'],reply['response'][:85],reply.get('adaptive_steps'),flush=True)
        assert reply['device']=='Phoenix NPU1' and reply['generated_ids']
        assert (reply['prompt_tokens']>256)==(label=='long')
    if mode=='adaptive':
        old=json.loads((here/'baseline.json').read_text())
        assert len(old)==len(rows) and all(a['generated_ids']==b['generated_ids'] and a['prompt_tokens']==b['prompt_tokens'] for a,b in zip(old,rows))
        assert rows[0]['adaptive_steps']==rows[2]['adaptive_steps']==0 and rows[1]['adaptive_steps']>0
        print('identical replies and correct switching')
finally:
    bridge.close()
