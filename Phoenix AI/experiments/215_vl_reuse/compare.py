"""One bounded 214 vs 215 comparison. No device calls in the offline audit."""
from pathlib import Path
import sys,json,statistics as stats,time
import numpy as np
D=Path(__file__).resolve().parent
B=D.parent/'214_lfm2_vl'
sys.path.insert(0,str(B))
from batch import launch,core,idle,p
ARCHIVE=B/'full-20261218-150858'
CHECK=B/'block-20261218-150711'
def read(f):return json.loads(f.read_text())
def same(a,b):
    x=np.load(a,allow_pickle=False)
    y=np.load(b,allow_pickle=False)
    if x.dtype!=y.dtype or x.shape!=y.shape or x.tobytes()!=y.tobytes():
        raise ValueError(f'Different output {a} vs {b}, shapes {x.shape}, {y.shape}')
def test(d):
    for t in (20,16):
        dest=d/f'gate-{t}'
        launch(dest,D/'visual215.py',str(t),'block','bus',timeout=100)
        for k in ['patch','block','bus']:
            same(dest/(k+'.npy'),CHECK/str(t)/(k+'.npy'))
        print('checked',t,flush=True)
    # Reverse which program goes first on the other photograph.
    for name,order,widths in [('bus',(214,215),(20,16)),('dog',(215,214),(16,20))]:
        for t in widths:
            for version in order:
                f=d/f'{name}-{t}-{version}'
                f.mkdir()
                visual=D/'visual215.py' if version==215 else B/'visual.py'
                launch(f/'vision',visual,str(t),'full',name,timeout=160)
                same(f/'vision'/(name+'.npy'),ARCHIVE/f'{name}-{t}'/'vision'/(name+'.npy'))
                launch(f/'text','conversation.py',f/'vision',name)
                r=row(f,name,t,version)
                print(f.name,r['calls'],round(r['vision_s'],3),r['answers'],flush=True)

def row(f,name,t,v):
    data=read(f/'vision/vision.json')
    assert data['tiles']==t
    vi=data['rows'][name]
    la=read(f/'text/conversation.json')
    assert la['name']==name
    first,follow,replay=[la[k] for k in ('first','cached','replay')]
    assert follow['ids']==replay['ids'] and follow['positions']==replay['positions'] and follow['input']<replay['input']
    for folder in ('bf16-control','fixtures'):
        ref=read(B/folder/'cases.json')
        assert first['ids']==ref[name]['answer'] and follow['ids']==ref[name+'-follow']['answer']
    answers=[q['text'].strip(' .\n').lower() for q in (first,follow)]
    assert answers==[name,('yes' if name=='bus' else 'no')]
    active=vi['image_s']+first['turn_ms']/1000
    ticks=144 if v==214 else 216
    return dict(model=v,tiles=t,scene=name,calls=vi['calls'],scheduled_bytes=vi['calls']*(t//4)*ticks*(4096+1024),
                vision_s=vi['image_s'],image_peak_mib=vi['peak_mib'],text_peak_mib=la['peak_mib'],
                active_s=active,load_s=data['load_s']+la['load_s'],cold_stages_s=active+data['load_s']+la['load_s'],
                cached_ms=follow['turn_ms'],replay_ms=replay['turn_ms'],answers=answers,sha=vi['sha'])

def audit(d):
    status=read(d/'power.json')
    assert status['idle'] and status['restored']==status['initial']
    results=[]; summary={}
    for t in (20,16):
        for k in ('patch','block','bus'):
            same(d/f'gate-{t}'/(k+'.npy'),CHECK/str(t)/(k+'.npy'))
        for v in (214,215):
            rows=[]
            for name in ('bus','dog'):
                f=d/f'{name}-{t}-{v}'
                same(f/'vision'/(name+'.npy'),ARCHIVE/f'{name}-{t}'/'vision'/(name+'.npy'))
                rows.append(row(f,name,t,v))
            results+=rows
            assert len({r['sha'] for r in rows})==2
            assert rows[0]['calls']==rows[1]['calls']
            report={k:round((max if 'peak' in k else stats.mean)(r[k] for r in rows),5)
                    for k in rows[0] if k not in ('model','tiles','scene','answers','sha')}
            summary[f'{t}-{v}']=report
            print(t,v,report)
        a,b=[summary[f'{t}-{v}'] for v in (214,215)]
        summary[f'{t}-savings_pct']={k:round(100*(1-b[k]/a[k]),2) for k in a}
    (d/'results.json').write_text(json.dumps(results,indent=2))
    (d/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    assert __debug__
    if len(sys.argv)==2:audit(Path(sys.argv[1]))
    else:
        d=D/time.strftime('data-%Y%m%d-%H%M%S')
        d.mkdir()
        mode=p.current_mode()
        print(d.name,flush=True)
        try:
            with core.performance():test(d)
        finally:
            power=dict(initial=mode,restored=p.current_mode(),idle=idle())
            (d/'power.json').write_text(json.dumps(power))
            print(power,flush=True)
        audit(d)
