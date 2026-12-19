from pathlib import Path
import json,sys,statistics as stats
h=Path(__file__).resolve().parent
d=Path(sys.argv[1])
controls={'184':h.parent/'185_matched/data-20261217-153322','186':h.parent/'186_shared/data-20261217-155615','187':d}
def read(key):
    return json.loads((controls.get(key.split('-')[0],d)/(key+'.json')).read_text())
for folder in controls.values():
    power=json.loads((folder/'power.json').read_text())
    assert power['idle'] and power['initial']==power['restored']
s185=(controls['184'].parent/'report.py').read_text()
s185=s185[s185.index("s=(h.parent/"):]
s185=s185.replace("arms=['native','163','184']","arms=list(controls)").replace("if a=='184':","if a in controls:").replace("runs['native-1']","runs['186-1']")
exec(compile(s185,'report185.py','exec'))
assert sum(counts)==526 and not any(v['extra'] for v in results.values())
assert all(v['repeat'] for v in results.values())
for i in range(1,4):
    key='187-'+str(i)
    assert read(key+'-metrics')['blocks']==[237,952]
    assert results[key]['peak']*2**20<3e9
    assert all(t['input']==u['input'] and t['generated_ids']==u['generated_ids'] for t,u in zip(runs[key],runs['186-'+str(i)],strict=True))
for a in ('184','186'):
    print('187 vs',a,{k:round(100*(out['187'][k]/out[a][k]-1),1) for k in ('wall','with_setup','peak','rate','first','resume')})
    print('exact replies',sum(t['generated_ids']==u['generated_ids'] for t,u in zip(runs[a+'-1'],runs['187-1'])))
for a in arms:
    print(a,'fresh TTFT sum', [round(sum(t['first'] for t in runs[a+'-'+str(i)] if not t['turn']),3) for i in range(1,4)])

