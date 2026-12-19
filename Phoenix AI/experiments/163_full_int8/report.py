from pathlib import Path
import json,statistics,re,unicodedata,sys
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent/'158_conversations'))
from cases import cases
def norm(s):
    return re.sub(r'[^a-z0-9]+','',unicodedata.normalize('NFKC',s).lower())
expected=[
    ['eg4812','thursday','2pm','4pm','free'],
    ['eg4812','friday','9am','11am','free'],
    ['signin','resolved','receipt','delay','karim','1630','cairo'],
    ['receipt','delay','nada','1715','cairo'],
    ['gardenhall','11500','20','13000'],
    ['marinahall','9000']]
report={}
for tag in ('159','163'):
    file=sorted(h.glob('data-*/'+tag+'-metrics.json'))[-1]
    folder=file.parent
    state=json.loads((folder/'power.json').read_text())
    assert state['initial']==state['restored'] and state['idle']
    rows=json.loads((folder/(tag+'.json')).read_text())
    assert [(a['case'],a['turn']) for a in rows]==[(case[0],t) for case in cases for t in (0,1)]
    if tag=='159':ref=rows
    checks=[]
    for a,b,words in zip(rows,ref,expected,strict=True):
        assert a['device']=='Phoenix NPU1'
        if a['turn']==0:assert a['input']==b['input']
        visible=a['response'].split('</think>')[-1]
        checks.append(dict(missing=[w for w in words if w not in norm(visible)],complete=a['stopped_on_eos'],tps=(a['generated_tokens']-1)/a['stream_s'],exact=a['generated_ids']==b['generated_ids'],reused=a['cache_read_tokens'],thought_tag='</think>' in a['response']))
    metrics=json.loads(file.read_text())
    report[tag]=dict(metrics=metrics,turns=checks,folder=folder.name)
    print(tag,[round(v['tps'],2) for v in checks], [v['missing'] for v in checks],sum(v['exact'] for v in checks))
for k in ('weights','peak','tps','seconds','first'):
    print(k,round(100*(report['163']['metrics'][k]/report['159']['metrics'][k]-1),2))
(h/'comparison.json').write_text(json.dumps(report,indent=2))
