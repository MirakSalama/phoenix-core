from pathlib import Path
import json,re,statistics
h=Path(__file__).resolve().parent
report={}
base=None
for tag in ['original','fast','byte']:
 p=h/(tag+'.json')
 if not p.exists():continue
 d=json.loads(p.read_text());rows=d['rows']
 if len(rows)!=8:continue
 if base is None:base=rows
 assert [r['prompt'] for r in rows]==[r['prompt'] for r in base]
 assert all(r['generated_tokens']==40 for r in rows[1:4])
 a=[r['response'].strip().lower().rstrip('.') for r in rows]
 checks=['paris' in a[0],all(list(map(int,re.findall(r'\d+',v)))[:10]==list(range(1,11)) for v in a[1:4]),a[4]=='orchid',bool(re.fullmatch('friday (at )?3 ?pm',a[5])),a[6]=='17',re.findall(r'\d+',a[7])==['9','17','45','81']]
 report[tag]=dict(speed=statistics.median(r['decode_tokens_per_s'] for r in rows[1:4]),peak_mib=d['peak'],load=round(d['load'],2),seconds=round(sum(r['seconds'] for r in rows),2),checks=checks,same_ids=[a['generated_ids']==b['generated_ids'] for a,b in zip(rows,base)],long_first=rows[4]['time_to_first_token_s'],selector_ms=round(1000*d['timing'][1]/d['timing'][2],2) if d['timing'][2] else None)
 print(tag,report[tag])
(h/'summary.json').write_text(json.dumps(report,indent=2))
