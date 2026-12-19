"""Audit saved outputs only. No model loading or NPU access."""
import sys,json,hashlib,statistics as st
from pathlib import Path
H=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def audit(d):
    assert __debug__
    power=read(d/'power.json')
    assert power['idle'] and power['restored']==power['initial']
    scores=read(d/'results.json')
    ref=read(H/'bf16-control/cases.json')
    truth={'bus':['bus','yes'],'dog':['dog','no']}
    assert len(scores)==4 and {(r['name'],r['tiles']) for r in scores}=={(im,t) for im in truth for t in (16,20)}
    same={}
    for r in scores:
        k,t=r['name'],r['tiles']
        f=d/f'{k}-{t}'
        v=read(f/'vision/vision.json')
        a=read(f/'text/conversation.json')
        raw=(f/'vision'/(k+'.npy')).read_bytes()
        import numpy as np
        y=np.load(f/'vision'/(k+'.npy'),allow_pickle=False)
        assert y.shape==(64,1024) and y.dtype==np.uint16
        assert v['tiles']==t and hashlib.sha256(y.tobytes()).hexdigest()==r['sha']==same.setdefault(k,r['sha'])
        for item,expected,key in zip([a['first'],a['cached']],truth[k],[k,k+'-follow']):
            assert item['ids']==ref[key]['answer']
            assert item['text'].lower().strip(' .\n')==expected
        assert a['cached']['ids']==a['replay']['ids']
        assert a['cached']['input']<a['replay']['input'] and a['cached']['positions']==a['replay']['positions']
    assert same['bus']!=same['dog']
    fields=['vision_load','text_load','vision_s','active_s','cold_stages_s','language_first_ms','cached_ms','cached_first_ms','replay_ms','cosine']
    report={}
    for t in (20,16):
        subset=[r for r in scores if r['tiles']==t]
        report[t]={k:round(st.mean(r[k] for r in subset),5) for k in fields}
        report[t].update({k:round(max(r[k] for r in subset),2) for k in ('image_peak_mib','text_peak_mib')})
    (d/'verified.json').write_text(json.dumps(report,indent=2))
    print(report)
    print('vision reduction %',round(100*(1-report[20]['vision_s']/report[16]['vision_s']),2))
if __name__=='__main__':audit(Path(sys.argv[1]))
