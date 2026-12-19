from pathlib import Path
import json,statistics as st,re,hashlib
H=Path(__file__).resolve().parent
summary={}
for name in ['original','shared','split']:
 data=[json.loads(f.read_text()) for f in sorted((H/'runs').glob('*-'+name+'/result.json'))]
 assert len(data)==2
 if name!='original':
  folder=H.parents[2]/'cache-npu-experiments'/H.name
  directory=next(d for d in folder.iterdir() if (d/'insts.bin').exists() and (d/'insts.bin').read_bytes()==(H/(name+'.bin')).read_bytes() and (d/'final.xclbin').read_bytes()==(H/(name+'.xclbin')).read_bytes())
  lines=[s.strip() for s in (directory/'input_with_addresses.mlir').read_text().splitlines() if 'aie.flow(' in s]
  (H/(name+'-routes.txt')).write_text(chr(10).join(lines))
  for pin,pout,expected in [('shim_noc_tile','mem_tile',[0,0,2,2]),('mem_tile','shim_noc_tile',[1,1,3,3])]:
   links=[s for s in lines if s.startswith('aie.flow(%'+pin) and '%'+pout in s]
   cols=sorted(int(s.split(pin+'_')[1][0]) for s in links)
   assert cols==(expected if name=='split' else [0,1,2,3]),links
 assert all(d['inputs']==134742016 and d['outputs']==1052672 and len(d['rows'])==12 for d in data)
 stats=dict(peak=max(d['peak_mib'] for d in data),pack=[d['pack_ms'] for d in data])
 for mode in [1,3]:
  groups=[[r for r in d['rows'][2:] if r['mode']==mode] for d in data]
  rows=sum(groups,[])
  stats[str(mode)]=dict(median=st.median(r['ms'] for r in rows),xrt=st.median(r['xrt'] for r in rows),blocks=[st.median(r['ms'] for r in group) for group in groups],worst=max(r['ms'] for r in rows))
 summary[name]=stats
 print(name, *(round(v,3) for v in (stats['1']['median'],stats['1']['xrt'],stats['3']['median'],*stats['1']['blocks'],stats['peak'])))
assert len({json.loads(f.read_text())['sha'] for f in (H/'runs').glob('*/result.json')})==1
(H/'summary.json').write_text(json.dumps(summary,indent=2))
