"""Two staged NPU workers per image. Counterbalance width order for the two scenes."""
from check import compare
from batch import H,launch,batch,json,time
import sys
from pathlib import Path
def read(p):return json.loads(p.read_text())
def run(d):
    rows=[]
    for name,order in [('bus',(20,16)),('dog',(16,20))]:
        for t in order:
            base=d/f'{name}-{t}'
            base.mkdir()
            vi=base/'vision'
            la=base/'text'
            print(base.name,flush=True)
            start=time.perf_counter()
            launch(vi,'visual.py',str(t),'full',name,timeout=220)
            launch(la,'conversation.py',vi,name)
            wall=time.perf_counter()-start
            visual=read(vi/'vision.json')
            image=visual['rows'][name]
            ans=read(la/'conversation.json')
            a,b,c=[ans[k] for k in ('first','cached','replay')]
            refs=read(H/'bf16-control/cases.json')
            f32=read(H/'fixtures/cases.json')
            expected=[refs[name]['answer'],refs[name+'-follow']['answer']]
            assert expected==[f32[name]['answer'],f32[name+'-follow']['answer']]
            row=dict(name=name,tiles=t,vision_load=visual['load_s'],text_load=ans['load_s'],
                     vision_s=image['image_s'],calls=image['calls'],sha=image['sha'],
                     image_peak_mib=image['peak_mib'],text_peak_mib=ans['peak_mib'],
                     answers=[a['text'],b['text']],exact=[v['ids']==ref for v,ref in zip((a,b),expected)],
                     replay_equal=b['ids']==c['ids'],cosine=compare(vi,name)['cosine'],
                     cold_stages_s=visual['load_s']+image['image_s']+ans['load_s']+a['turn_ms']/1000,
                     active_s=image['image_s']+a['turn_ms']/1000,language_first_ms=a['first_ms'],
                     cached_ms=b['turn_ms'],cached_first_ms=b['first_ms'],replay_ms=c['turn_ms'],
                     total_with_audit_s=wall)
            rows.append(row)
            print(row['answers'],row['exact'],round(row['vision_s'],3),round(row['cached_ms'],1),row['replay_equal'],flush=True)
            (d/'results.json').write_text(json.dumps(rows,indent=2))
        assert rows[-1]['sha']==rows[-2]['sha'],'different visual tensors across widths'
    assert all(all(r['exact']) and r['replay_equal'] for r in rows),'quality'
if __name__=='__main__':
    assert (Path(sys.argv[1])/'passed').is_file() and (Path(sys.argv[2])/'language/answers.json').is_file()
    assert all(r['exact'] for r in read(Path(sys.argv[2])/'language/answers.json')['rows'].values())
    if '--preflight' not in sys.argv:
        batch('full',run)
