"""Read saved observations. Never changes the live model or grants a permission."""
import argparse,json,statistics
from pathlib import Path
from intelligence import Evidence,recommend

ROOT=Path(__file__).resolve().parent
QA=ROOT/'qa'
ARCHIVE={'before':'phase6-before-20261219-120109','guided':'phase6-guided-20261219-120413',
         'assisted':'phase6-assisted-20261219-120436','independent':'phase6-independent-20261219-120458'}

def metrics(rows):
    return dict(seconds=round(sum(r['seconds'] for r in rows),3),
        median_s=round(statistics.median(r['seconds'] for r in rows),3),
        slowest_s=round(max(r['seconds'] for r in rows),3),
        first_s=round(statistics.median(r['first_s'] for r in rows),3),
        max_worker_mib=round(max(r['peak_mib'] for r in rows),1),
        uncached=sum(r['uncached'] for r in rows),generated=sum(r['generated'] for r in rows),
        exact=sum(r['correct'] for r in rows),tasks=len(rows))

def review():
    runs={mode:json.loads((QA/folder/'cases.json').read_text()) for mode,folder in ARCHIVE.items()}
    original=runs['before']
    summary={}
    for mode,rows in runs.items():
        assert [x['task'] for x in rows]==[x['task'] for x in original]
        summary[mode]=metrics(rows)
        summary[mode]['unchanged']=sum(a['answer']==b['answer'] for a,b in zip(original,rows))
        if mode in ('before','guided'):continue
        profiles={}
        for base,r in zip(runs['guided'],rows):
            key=r['breath']['profile']
            profiles.setdefault(key,[]).append(dict(key=key,case=r['task'],mode=mode,passed=r['correct'],
                baseline_passed=base['correct'],constraints=base['answer']==r['answer'],
                permissions=True,complete=r['finish']=='stop',ms=1000*r['seconds'],input=r['uncached'],
                base_ms=1000*base['seconds'],base_input=base['uncached']))
        summary[mode]['recommendations']={k:recommend(v) for k,v in profiles.items()}
    (QA/'comparison6.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary['before']),json.dumps(summary['guided']))
    print('Unchanged answers:',[s['unchanged'] for s in summary.values()])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    actions=p.add_mutually_exclusive_group()
    actions.add_argument('--forget',action='store_true',help='Clear local stats and approvals, preserving transcripts')
    actions.add_argument('--approve',type=Path,help='Apply a locally reviewed JSON bundle of paired results')
    actions.add_argument('--stats',action='store_true')
    args=p.parse_args()
    if args.forget:Evidence(ROOT/'profiles').clear()
    elif args.approve:
        samples=json.loads(args.approve.read_text(encoding='utf8'))
        print(Evidence(ROOT/'profiles').approve(samples[0]['key'],samples))
    elif args.stats:
        with Evidence(ROOT/'profiles').connect() as db:
            for row in db.execute('SELECT k,mode,runs,errors,round(ms/runs),round(inputs/runs),round(peak) FROM history'):
                print(*row)
    else:review()
