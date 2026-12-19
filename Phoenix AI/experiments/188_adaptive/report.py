from pathlib import Path
import sys,json,statistics as stats
h=Path(__file__).resolve().parent
d=Path(sys.argv[1])
controls={'187':h.parent/'187_prompt/data-20261217-163711','188':d}
def read(key):
    return json.loads((controls.get(key.split('-')[0],d)/(key+'.json')).read_text())
for folder in controls.values():
    power=json.loads((folder/'power.json').read_text())
    assert power['idle'] and power['initial']==power['restored']
s=(h.parent/'185_matched/report.py').read_text()
s=s[s.index("s=(h.parent/"):]
s=s.replace("arms=['native','163','184']","arms=list(controls)").replace("if a=='184':","if a in controls:").replace("runs['native-1']","runs['187-1']")
exec(compile(s,'report185.py','exec'))
assert sum(counts)==526 and all(v['repeat'] and not v['extra'] for v in results.values())
for i in range(1,4):
    key='188-'+str(i)
    rows=runs[key]
    assert results[key]['peak']*2**20 < 3e9
    for t,u in zip(rows,runs['187-'+str(i)],strict=True):
        assert t['input']==u['input'] and t['generated_ids']==u['generated_ids']
        n=len(t['input'])-t['cache_read_tokens']-1
        assert t['prefill_batch_tokens']==(n//4*4 if n>=8 else 0)
        assert t['prefix_source']==u['prefix_source']
    print(key,read(key+'-metrics')['blocks'],[t['prefill_batch_tokens'] for t in rows])
for a in arms:
    for source in ('fresh','live','checkpoint'):
        print(a,source,round(stats.median(sum(t['seconds'] for t in runs[a+'-'+str(i)] if t['prefix_source']==source) for i in (1,2,3)),3))
print({k:round(100*(out['188'][k]/out['187'][k]-1),2) for k in ('wall','with_setup','peak','rate','first','resume')})
