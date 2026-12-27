"""Staged Rust desktop pipe only. Forecast, refuse, cancel a real stream, retry and change scope."""
from pathlib import Path
import subprocess as sp, os,json,time,sys,hashlib,re,threading,queue
if not __debug__:raise SystemExit("Require enabled assertions")
root=Path(__file__).resolve().parent
os.chdir(root)
home=Path('run')
target=home/'phoenix-core.exe'
assets=home/'program/dev/core2/dense-prefill'
model=Path(sys.argv[1]).resolve()
def check(p):
    with open(p,'rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
pin=check(target)
check_model=check(model)
assert check_model=='74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'
streams=json.loads((assets/'streams.json').read_bytes())
assert streams['streams']==json.loads(Path('expected.json').read_bytes())['streams']
assert check(assets/'layer.xclbin')==streams['binary']
import ctypes
def peak():
    pm=(ctypes.c_size_t*10)()
    h=ctypes.c_void_p(int(p._handle))
    assert ctypes.windll.psapi.GetProcessMemoryInfo(h,ctypes.byref(pm),ctypes.sizeof(pm))
    return round(pm[1]/1048576,2)
assert len(streams['streams'])==22 and all(check(assets/(k+'.bin'))==h for k,h in streams['streams'].items())
def status():
    return sp.check_output([Path(os.environ['SystemRoot'])/'System32/AMD/xrt-smi.exe','examine','--report','platform','--report','aie-partitions'],creationflags=sp.CREATE_NO_WINDOW,text=True)
snap=status()
assert re.search(r'Power Mode\s*:\s*Performance',snap) and 'No hardware contexts running' in snap
stem='raw/check-'+str(time.time_ns())
Path('raw').mkdir(exist_ok=True)
queue_in=queue.Queue()
def clock():return time.perf_counter()
def readproc():
    for line in p.stdout:queue_in.put((clock(),json.loads(line)))
    queue_in.put((clock(),{}))
def event(obj,t=None):
    log.write(json.dumps([round(((t or clock())-start)*1000,3),obj])+'\n');log.flush()
def recv(k=None,i=None):
    t,d=queue_in.get(timeout=55);event(d,t)
    assert d and (k is None or d['kind']==k) and (i is None or d['id']==i),(k,i,d.get('kind'),d.get('text'))
    return d
def send(obj):
    event({'sent':obj});p.stdin.write(json.dumps(obj)+'\n');p.stdin.flush()
def chat(i,kind='chat',project='first',**extra):
    o={'messages':[{'role':'user','content':'Write the first four days of the week separated by commas. No extra words.'}],'max_tokens':16};o.update(kind=kind,id=i,phoenix={'project':project});o.update(extra);send(o)
def answer(i,follow=False):
    chunks=[];t0=clock()
    while True:
        e=recv(i=i)
        if e['kind']=='reply':break
        assert e['kind']=='chunk' and not e['replace']
        if not chunks:first=clock()-t0
        chunks.append(e['text'])
    assert e['execution']['verified_device']=='XDNA 1' and e['execution']['worker_sha256']==pin
    assert chunks and ''.join(chunks)==e['response']==e['raw']==('Friday' if follow else 'Monday, Tuesday, Wednesday, Thursday')
    assert e['execution']['image_sha256']==streams['binary']
    assert e['execution']['backend']=='XRT' and e['execution']['plan']['tiles']==16
    assert e['cache_read_tokens']==(52 if follow else 0)
    if not follow:assert len(chunks)>1
    assert e['raw_eos'] and not e['empty_retry']
    assert e['generated_ids']==([34620,151645] if follow else [35239,11,7589,11,7920,11,7794,151645])
    assert e['execution']['mode']=='Performance' and e['execution']['pid']==p.pid
    assert e['execution']['execution_checkpoint_sha256']==check_model
    assert e['execution']['tokenizer_sha256']=='acdd2cd720ac04cda0479691a427665a9692930aaffc51105cf792add57887e8'
    assert e['prompt_tokens']==(72 if follow else 45) and e['xrt']['submissions']>0
    event(dict(turn=i,first=first,total=clock()-t0,peak_mib=peak()))
    print('turn',i,e['response'],'reused',e['cache_read_tokens'],'first',round(first,4))
    return e
with open(stem+'.jsonl','x') as log,open(stem+'.err','x') as err:
    start=clock()
    p=sp.Popen([target,'desktop',model],stdin=sp.PIPE,stdout=sp.PIPE,stderr=err,text=True,creationflags=sp.CREATE_NO_WINDOW)
    threading.Thread(target=readproc,daemon=True).start()
    try:
        ready=recv('ready')
        assert ready['execution']['worker_sha256']==pin and ready['capacity']==2048 and ready['admission']=='reused'
        check_model=ready['sha']
        assert check_model=='74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'
        snap=status();assert f'|{p.pid} ' in snap and 'Columns: [1, 2, 3, 4]' in snap
        Path(stem+'.placement').write_text(snap)
        chat(11);first_reply=answer(11)
        chat(12,messages=[dict(role='user',content='Write the first four days of the week separated by commas. No extra words.'),dict(role='assistant',content=first_reply['response']),dict(role='user',content='Which comes next? Reply with the day only.')],max_tokens=10)
        answer(12,True)
        chat(1,'forecast',max_tokens=2004)
        b=recv('forecast',1)['budget'];assert b['input']==45 and b['deficit']==1 and not b['admitted']
        chat(2,max_tokens=2004);recv('error',2)
        chat(3,grammar='json');recv('error',3)
        chat(4,phoenix={'project':'other','memory':True});recv('error',4)
        chat(5,project='cancel')
        recv('chunk',5);tick=clock();send(dict(kind='cancel',id=5))
        r=recv(i=5);late=0
        while r['kind']=='chunk':
            late+=1;r=recv(i=5)
        assert r['kind']=='cancelled'
        delay=1000*(clock()-tick)
        chat(6);retry=answer(6)
        assert retry['cache_read_tokens']==0
        chat(7,'forecast');warm=recv('forecast',7)['budget']
        chat(8,'forecast','other');isolated=recv('forecast',8)['budget']
        assert warm['reused']==44 and isolated['reused']==0
        chat(9,project='other');other=answer(9)
        assert other['cache_read_tokens']==0 and other['generated_ids']==retry['generated_ids']
        event({'result':'pass','cancel_ms':delay,'inflight_chunks':late,'reused_same':warm['reused'],'reused_other':other['cache_read_tokens']})
        Path(stem+'.end').write_text(status())
        print('pass','stop ms',round(delay,2),'inflight',late,'retry + switch exact')
    finally:
        p.stdin.close()
        try:p.wait(timeout=15)
        except sp.TimeoutExpired:p.kill();p.wait()
    assert p.returncode==0



