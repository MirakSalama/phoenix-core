from pathlib import Path
import sys,json,socket,subprocess,time,urllib.request
h=Path(__file__).resolve().parent
pack=Path(sys.argv[1]) if len(sys.argv)>1 else next(h.glob('phoenix-lfm3-*'))
gg=Path('D:/Dev/BionicData/models/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf')
with socket.socket() as s:
    s.bind(('127.0.0.1',0))
    port=s.getsockname()[1]
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def call(path,data=None):
    with client.open('http://127.0.0.1:'+str(port)+path,None if data is None else json.dumps(data).encode(),timeout=80) as f:
        return f.read() if data and data.get('stream') else json.load(f)
row=json.loads((h.parent/'163_full_int8/data-20261216-165344/163.json').read_text())[0]
with (h/'runtime.log').open('w') as log:
    t=time.perf_counter()
    p=subprocess.Popen([pack/'llama-server.exe','-m',gg,'--host','127.0.0.1','--port',str(port),'-c','1024','-np','1','--no-warmup'],cwd=pack,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        while time.perf_counter()-t<65:
            if p.poll()!=None:raise RuntimeError(p.returncode)
            try:
                if call('/health')['status']=='ok':break
            except OSError:time.sleep(.3)
        print('ready',round(time.perf_counter()-t,2),flush=True)
        assert call('/props')['cache']=='hit'
        out=call('/completion',dict(prompt=row['input'],temperature=0,n_predict=160,return_tokens=True))
        assert out['tokens']==row['generated_ids']
        print('Bionic match',len(out['tokens']))
        stream=call('/v1/chat/completions',dict(messages=[dict(role='user',content='What is the capital of France? Answer with one word.')],stream=True,max_tokens=12))
        assert b'Paris' in stream and b'[DONE]' in stream,stream[:250]
        print('stream pass')
    finally:
        if p.poll()==None:p.terminate()
        p.wait(10)
