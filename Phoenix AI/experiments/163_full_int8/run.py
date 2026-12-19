from pathlib import Path
import sys,os,time,json,gc,traceback,subprocess,ctypes as c
h=Path(__file__).resolve().parent
e=h.parent
sys.path[:0]=[str(e/'150_parallel'),str(e/'158_conversations')]
from confirm import r
from cases import cases
clock=time.perf_counter
def memory():
    p=(c.c_size_t*10)()
    p[0]=c.sizeof(p)
    assert c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1),c.byref(p),c.sizeof(p))
    return dict(current=p[2]/2**20,peak=p[1]/2**20,commit=p[9]/2**20)
def worker(folder,tag):
    sys.path.insert(0,str(e))
    root=r.bench.app.parent/'Models'
    os.environ.update(PHOENIX_MODEL_DIR=str(root),PHOENIX_NPU_PROGRAMS=str(root/'lfm3-1.7b/npu-programs'),NPU_CHAT_X8_MODEL='lfm25-230m',PHOENIX_LFM3_FAST='0')
    import npu_direct as nd,phoenix_batch as pb
    import lfm3_x8_chat as api
    if tag=='163':
        from packed import Packed
        api.X8Lfm3=Packed
    else:
        original=nd.program_variant
        def use159(tier,head,design):
            _,inst=original(tier,head,design)
            return e/'159_decode/native256.xclbin',inst
        nd.program_variant=use159
    t=clock()
    chat=api.FusedChat(status=lambda *a:None,tiers=(1024,))
    load=clock()-t
    m=chat.model
    assert chat.prompt_engine is None
    m.blocked_token=chat.think_token
    gc.collect()
    log=r.power.xrt('examine','--report','aie-partitions')
    (folder/(tag+'-allocated.log')).write_text(log)
    assert 'Columns: [1, 2, 3, 4]' in log
    print('loaded',tag,load,memory())
    rows=[]
    for name,initial,correction in cases:
        messages=[]
        chat.consumed=[]
        for turn,prompt in enumerate([initial,correction]):
            messages.append(dict(role='user',content=prompt))
            ids=chat.encode(messages)
            assert r.power.current_mode()=='performance'
            ticks=[]
            print(name,turn,len(ids))
            start=clock()
            row=chat.respond_ids(ids,min(560,m.capacity-len(ids)) if name=='booking' and turn else 160,on_token=lambda _:ticks.append(clock()))
            done=clock()
            assert r.power.current_mode()=='performance' and row['device']=='Phoenix NPU1'
            assert len(ticks)==row['generated_tokens']
            row.update(case=name,turn=turn,input=ids,seconds=done-start,stream_s=ticks[-1]-ticks[0] if ticks else 0,memory=memory())
            print(ascii(row['response']),row['stopped_on_eos'])
            messages.append(dict(role='assistant',content=row['response']))
            rows.append(row)
            (folder/(tag+'.json')).write_text(json.dumps(rows,indent=2))
    total=lambda k:sum(item[k] for item in rows)
    result=dict(load=load,seconds=total('seconds'),tps=sum(max(0,item['generated_tokens']-1) for item in rows)/total('stream_s'),tokens=total('generated_tokens'),complete=total('stopped_on_eos'),first=total('time_to_first_token_s')/6,weights=sum(b.array.nbytes for b in m.weights)/2**20,**memory())
    (folder/(tag+'-metrics.json')).write_text(json.dumps(result))
    nd.finish()
if len(sys.argv)>1:
    try:worker(Path(sys.argv[1]),sys.argv[2])
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
else:
    assert __debug__ and r.idle()
    ac=(c.c_ubyte*12)()
    assert c.windll.kernel32.GetSystemPowerStatus(ac) and ac[0]==1
    folder=h/time.strftime('data-%Y%m%d-%H%M%S')
    folder.mkdir()
    print(folder.name)
    state=dict(initial=r.power.current_mode())
    results={}
    try:
        if state['initial']!='performance':r.switch('performance',state)
        time.sleep(5)
        for tag in os.getenv('LFM3_RUN','163 159').split():
            ram=(c.c_ulonglong*8)()
            ram[0]=64
            assert c.windll.kernel32.GlobalMemoryStatusEx(c.byref(ram)) and ram[2]>(3.1 if tag=='163' else 4.55)*2**30 and ram[4]>6*2**30,ram[2]/2**30
            assert r.idle() and r.power.current_mode()=='performance'
            with (folder/(tag+'.log')).open('w') as f:
                subprocess.run([sys.executable,'-B','-u',__file__,folder,tag],stdout=f,stderr=f,timeout=430,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
            results[tag]=json.loads((folder/(tag+'-metrics.json')).read_text())
            print(tag,results[tag],flush=True)
            (folder/'summary.json').write_text(json.dumps(results,indent=2))
    finally:
        try:
            if r.power.current_mode()!=state['initial']:r.switch(state['initial'],state)
        finally:
            time.sleep(4)
            state.update(restored=r.power.current_mode(),idle=r.idle())
            (folder/'power.json').write_text(json.dumps(state))
            print(state)
            assert state['restored']==state['initial'] and state['idle']

