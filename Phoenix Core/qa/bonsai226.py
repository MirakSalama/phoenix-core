"""End-to-end checks through the installed Bionic endpoint and the shipped Phoenix AI DLL."""
import json,sys,time,psutil
import bonsai219 as q
from bonsai219 import e,idle,root
refs_by_model=e.read(root/'qa/bonsai226/fixtures.json')
prompt='List the first five prime numbers, separated by commas. No explanation.'
q.messages=[dict(role='user',content=prompt)]
limit=20
dest=q.dest=root/'qa'/'bonsai226'/q.dest.name
q.env['PHOENIX_QA_PROFILE']=str(dest/'profiles')
dest.mkdir(parents=True)
def save(name,data):
    (dest/(name+'.json')).write_text(json.dumps(data,indent=2),encoding='utf8')

def core(n):
    with e.Session('bonsai'+n) as s:
        r=s.chat(q.messages,limit)['rows'][0]
        save(n+'-answer',r)
        print(n,'chat',repr(r['text']),round(r['decode_tps'],3),flush=True)
        if n=='2':
            runs=refs_by_model['2']
            assert r['ids']+([r['stop_id']] if r['stopped_on_eos'] else [])==runs[2]['tokens']
            refs=runs[:1]
        else:
            refs=refs_by_model[n]
        ids=[]
        for ref in refs:
            reset=ref.get('label')!='correction'
            ids=ref['ids'] if reset else ids+prev[:-1]+ref['ids']
            prev=ref['tokens']
            row=s.generate_ids(ids,len(prev),reset=reset)['rows'][0]
            assert row['ids']+([row['stop_id']] if row['stopped_on_eos'] else [])==prev
            if not reset:assert row['cache_read_tokens']>0
            save(n+'-'+ref.get('label','short'),row)
        return r['ids'],r['text']

def check(n,kind):
    assert idle() and e.core.p.current_mode()=='performance'
    assert psutil.virtual_memory().available>q.PATHS['bonsai'+n].stat().st_size*1.3+1550*2**20
    before=set(e.LOGS.iterdir())
    started=time.monotonic()
    if kind=='core':ids,text=core(n)
    elif kind=='desktop':
        out=q.desktop(n,limit)
        ids,text=out['generated_ids'],out['response']
    else:
        assert kind=='bionic'
        out=q.bionic(n,True,limit=limit)
        assert out['phoenix']['device']=='Phoenix NPU1'
        ids,text=out['phoenix']['generated_ids'],out['choices'][0]['message']['content']
    folder,=set(e.LOGS.iterdir())-before
    runs=[e.read(f) for f in sorted(folder.glob('metrics-*.json'))]
    assert runs and idle() and e.core.p.current_mode()=='performance'
    for run in runs:
        row=run['rows'][0]
        assert run['model']=='bonsai'+n and run['columns']==[1,2,3,4] and run['tiles']==16
        assert row['exact'] and row['flow']['stages'][0]['kernel']==(225 if n=='2' else 226)
        assert run['pid']==runs[0]['pid']
    row=runs[0]['rows'][0]
    save(n+'-'+kind,dict(ids=ids,text=text,folder=folder.name,runs=runs,elapsed=time.monotonic()-started))
    print(kind,n,repr(text),len(ids),round(row['ms']/1000,2),round(row['decode_tps'],3),round(runs[0]['peak_worker_mib']),row['calibration_hit'],flush=True)
    return ids,text

if __name__=='__main__':
    assert __debug__ and idle()
    initial=e.core.p.current_mode()
    print(dest.name,initial,flush=True)
    try:
        with e.performance():
            for arg in sys.argv[1:]:
                n,*kinds=arg.split('-')
                results=[check(n,k) for k in kinds or ['core','desktop','bionic']]
                assert all(x==results[0] for x in results)
    finally:
        power=dict(before=initial,after=e.core.p.current_mode(),idle=idle())
        save('power',power)
        print(power,flush=True)
        assert power['idle'] and initial==power['after']
