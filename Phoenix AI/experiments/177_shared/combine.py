"""Compact results for both builds. Uses only already-verified run outputs."""
from pathlib import Path
import json,csv,hashlib,sys
from report import compare

H=Path(__file__).resolve().parent
def summary(folder):
    records=compare(folder)
    for name in ('176','direct','177'):
        assert sum(r['stream_total_ms'] for r in records[name]['by_width'].values())>0
    return records

def main(folder):
    original=H/json.loads((folder/'controls.json').read_text())['source']
    first,final=summary(original),summary(folder)
    for name in ('163','176'):
        assert first[name]==final[name]
    assert (H/'177-transfers.csv').read_bytes()==(original/'program/177-transfers.csv').read_bytes()
    out=H/'177-lfm3.csv'
    with out.open('w',encoding='utf8',newline='') as file:
        writer=csv.writer(file)
        cols='tokens stream_steps tps seconds first core_pass complete peak stream_calls proposed matched'.split()
        writer.writerow(['experiment',*cols,'median_single_ms','median_three_ms','median_four_ms'])
        for label,version,key in [('163',first,'163'),('176',first,'176'),
                                  ('177-direct',first,'direct'),('177',first,'177'),
                                  ('177.1-direct',final,'direct'),('177.1',final,'177')]:
            metrics=version[key]['metrics']
            peaks={int(k):v['stream_median_ms'] for k,v in version[key].get('by_width',{}).items()}
            vals=[metrics.get(k) for k in cols]+[peaks.get(k) for k in (1,3,4)]
            writer.writerow([label,*[round(x,5) if x is not None else '' for x in vals]])
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    programs={label:{k:digest(sub/k) for k in ('full.xclbin','body.bin','full.bin','verify2.bin','verify3.bin','verify4.bin')} for label,sub in [('177',original/'program'),('177.1',H)]}
    assert programs['177']['full.xclbin']!=programs['177.1']['full.xclbin']
    (H/'programs.json').write_text(json.dumps(programs,indent=2))
    print(out.read_text().strip())

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max(H.glob('data-*')))
