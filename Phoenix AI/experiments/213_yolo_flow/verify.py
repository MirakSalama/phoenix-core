"""Post-run checks of actual command lengths, matched tensors and XRT reports."""
from pathlib import Path
import json,hashlib,struct,sys
import numpy as np
H=Path(__file__).resolve().parent
V=H.parent/'208_vision_calibration'
def read(p):return json.loads(p.read_text())
def commands():
    fingerprints={}
    for t,tag in [(8,'eight'),(16,'sixteen'),(20,'twenty')]:
        for compact in (False,True):
            root=H if compact or t==8 else V
            name='wide8' if t==8 and not compact else tag
            for ext in ('.xclbin','.bin'):
                path=root/(name+ext)
                fingerprints[str(path.relative_to(H.parent))]=hashlib.sha256(path.read_bytes()).hexdigest()
            b=path.read_bytes()
            assert struct.unpack_from('<II',b,8)==(8*(t//4),len(b))
            assert len(b)==16+284*(t//4)
            for i in range(t//4):
                assert struct.unpack_from('<I',b,32+268*i)[0]==(36864 if compact else 147456)
                assert struct.unpack_from('<I',b,180+268*i)[0]==147456
    return fingerprints

if __name__=='__main__':
    if not __debug__:raise RuntimeError
    files=commands()
    if len(sys.argv)==1:
        print('All 12 program files present. Per-lane output 576 to 144 KiB. Input 576 KiB.')
        sys.exit()
    folder=Path(sys.argv[1])
    power=read(folder/'power.json')
    assert power['initial']==power['restored'] and power['idle']
    result=read(folder/'summary.json')
    assert set(result)=={'8','16','20'}
    refs={}
    for t,s in result.items():
        data=read(folder/f'{t}.json')
        assert len(data['current'])==len(data['compact'])==6
        for i,(a,b) in enumerate(zip(data['current'],data['compact'],strict=True)):
            name=a['case']
            assert name==b['case'] and a['sha']==b['sha']==refs.setdefault(name,b['sha'])
            assert a['calls']==b['calls'] and a['returned']==a['sent']==b['sent']==4*b['returned']
            def prediction(variant,row):
                base=folder/f'{t}-{i//3}-{variant}'
                assert all(str(row['pid']) in (base/f'{phase}.log').read_text() for phase in ('start','end'))
                assert len(row['columns'])*4==int(t)
                return np.load(base/(name+'.npy'),allow_pickle=False)
            assert np.array_equal(prediction('current',a),prediction('compact',b))
        print(t,s['calls'],[round(s[z]['mean_ms'],2) for z in ('current','compact')],
              [round(s[z]['peak_mib'],2) for z in ('current','compact')],
              round(s['median_gain']*100,2),s['wins'],s['hits'],s['passes'])
    assert len(refs)==6
    (folder/'verified.json').write_text(json.dumps(dict(files=files,outputs=refs,power=power),indent=2))
    print(power)
