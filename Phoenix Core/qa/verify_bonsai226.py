"""Audit saved application results and XRT logs without rerunning inference."""
from pathlib import Path
import json,sys,re
qa=Path(__file__).resolve().parent
core=qa.parent
refs_by_model=json.loads((qa/'bonsai226/fixtures.json').read_text())
def read(p):return json.loads(p.read_text(encoding='utf8'))
folders=[qa/'bonsai226'/f for f in sys.argv[1:]]
def one(name):
    paths=[f/name for f in folders if (f/name).is_file()]
    assert len(paths)==1,(name,paths)
    return read(paths[0])
def check_run(record,n):
    result=record['runs'][0]
    pid=result['pid']
    kernel=225 if n=='2' else 226
    log=core/'runs'/record['folder']
    for phase in ('start','end'):
        text=(log/(phase+'.log')).read_text()
        assert re.search(r'\|\s*'+str(pid)+r'\s*\|',text)
        assert re.findall(r'Columns:\s*\[([0-9, ]+)\]',text)==['1, 2, 3, 4']
    for run in record['runs']:
        assert run['pid']==pid and run['model']=='bonsai'+n and run['device']=='Phoenix NPU1'
        assert run['evidence']==str(kernel) and run['columns']==[1,2,3,4] and run['tiles']==16
        row,=run['rows']
        assert row['exact'] and row['flow']['stages'][0]['kernel']==kernel
        if n=='2':assert row['timing_ms']['recurrent']>0
        else:assert row['calls']['pipeline']>0
    return result['rows'][0]
def saved(n):
    if n=='2':
        runs=refs_by_model['2']
        return [('answer',runs[2]),('short',runs[0])]
    return [(x['label'],x) for x in refs_by_model[n]]
def spread(vals):return max(vals)/min(vals)-1

assert __debug__ and folders
for path in folders:
    power=read(path/'power.json')
    assert power['idle'] and power['before']==power['after']
lines=['# Bonsai resident integration — deployed NPU checks','',
    'Core Session, Phoenix AI portable LocalEngine via Probe.dll and the installed Bionic Bonsai llama-server via loopback. No UI automation or settings changes. Windows host orchestration with NPU-only inference in Performance mode. XRT verified worker PID and columns 1–4. Each batch restored its incoming power mode.','',
    'Each client started a new worker. Same chat input and 20-token limit. Match exact visible text and IDs. Compare worker time and decode rate with a 5% max-to-min tolerance within each model. Decode excludes first token and counts a generated stop ID when present. Times exclude worker setup and client transport. Load includes weight verification and any first-use kernel check. Peak MiB refers to the worker process.','',
    '| Model | Client | Kernel | Verified profile hit | Load s | First s | Response s | Decode tok/s | Peak MiB | Worker folder |',
    '|---|---|---|---|---|---|---|---|---|---|']
details=[]
for n in ('2','4','9','27'):
    records=[one(n+'-'+k+'.json') for k in ('core','desktop','bionic')]
    assert all(r['ids']==records[0]['ids'] and r['text']==records[0]['text'] for r in records)
    assert re.findall(r'\d+',records[0]['text'])==['2','3','5','7','11']
    rows=[check_run(r,n) for r in records]
    for label,record,row in zip(('Core','Phoenix AI','Bionic'),records,rows):
        run=record['runs'][0]
        lines.append(f"| {n}B | {label} | {run['evidence']} | {row['calibration_hit']} | {run['load_s']:.3f} | {row['first_ms']/1000:.3f} | {row['ms']/1000:.3f} | {row['decode_tps']:.3f} | {run['peak_worker_mib']:.1f} | {record['folder']} |")
    speed,duration=[spread([r[k] for r in rows]) for k in ('decode_tps','ms')]
    print(n,'B',len(records[0]['ids']),'IDs',records[0]['text'], 'tps spread %.2f%%, time %.2f%%'%(100*speed,100*duration))
    assert max(speed,duration)<=.05
    for label,ref in saved(n):
        row=one(n+'-'+label+'.json')
        tokens=row['ids']+([row['stop_id']] if row['stopped_on_eos'] else [])
        assert tokens==ref['tokens']
        if label=='correction':assert row['cache_read_tokens']>0
        details.append(f"| {n}B | {label} | {len(tokens)} | {ref['rate']:.3f} | {row['decode_tps']:.3f} | {row['cache_read_tokens']} |")
lines+=['','## Direct Core regression checks','',
    'Matched all recorded output IDs including stop IDs. 2B references come from 225. Other references come from 226. Short tests have just two timed decode steps. The continued correction carries the previous output ID and cached conversation.','',
    '| Model | Input | IDs | Archive tok/s | Current tok/s | Reused positions |','|---|---|---|---|---|---|',*details,
    '','One shared chat per model and client. No statistical equivalence or general model quality claim. Full score and state verification applies to the calibration token. The application comparison checks generated IDs and text.','',
    '## Repeat','',
    'Use the original Phoenix Core workspace with AC, an idle Phoenix NPU, pinned checkpoints, the portable Phoenix AI build, the installed Bonsai backend and local loopback access. Run the existing bonsai219_checks.py using the portable interpreter. From Phoenix Core use host Python with psutil for the following steps.','',
    '1. Run `python -Bu qa/bonsai226.py 4 2 9 27`. Individual checks accept a suffix such as 4-bionic.',
    '2. Run `python -B qa/verify_bonsai226.py` followed by the saved directory names. Supply exactly one copy of each client result.','',
    'Recorded batches: '+', '.join(p.name for p in folders)+'.']
(folders[-1]/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('PASS')
