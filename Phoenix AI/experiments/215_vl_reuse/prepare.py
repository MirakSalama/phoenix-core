"""Stage only the 214 files whose packet dimensions change. Keep 214 immutable."""
from pathlib import Path
import shutil,re
H=Path(__file__).resolve().parent
B=H.parent/'214_lfm2_vl'
def write(name,s): (H/name).write_text(s)
def sub(s,src,dst):
    if src not in s:raise RuntimeError('214 layout changed: '+src)
    return s.replace(src,dst)

for f in ('pk_common.h','pk_math.h'):shutil.copyfile(B/f,H/f)
write('build.ps1',sub(sub((B/'build.ps1').read_text(),B.name,H.name),"in 'wide8','eight','sixteen','twenty'","in 'sixteen','twenty'"))
link=(B/'link20.py').read_text().replace('576 KiB input and a 144 KiB','864 KiB input and a 216 KiB')
# Both sections contain the same 8-entry selector plus four exp coefficients.
link=sub(link,'Four addresses','Eight addresses')
link=sub(link,'n==10 and all','n==14 and all')
link=sub(link,'w[i+3:i+7]','w[i+3:i+11]')
write('link20.py',sub(link,'w[i+7:i+n+1]','w[i+11:i+n+1]'))
src=(B/'math.cc').read_text()
src=src[:src.index('  if(op==1){')]+(H/'product.inc').read_text()+'\n'+src[src.index('  }else if(op==2){'):]
write('math.cc',src)
# Only three result slices travel upstream of the final tile. Shift them to
# the last 192 words. The raw product uses 776 words including its header.
s=(B/'chains.py').read_text()
for a,b in [('vl214_', 'vl215_'),('Experiment 214','Experiment 215'),('147456','221184'),('768+','832+')]:
    s=sub(s,a,b)
# Preserve the stack reservation of the measured image explicitly. Change only whole counts.
s=sub(s,'stack_size=6144','stack_size=6216')
s=re.sub(r'\b144\b','216',s)
write('chains.py',s)
# Keep all 214 non-matrix operations, avoiding a runtime dependency on patched imports.
s=(B/'visual.py').read_text()
s=s[:s.index('    def mat(')]+s[s.index('    def linear('):]
s=re.sub(r'\b144\b','216',s)
s=sub(s,'from device import',"""from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'214_lfm2_vl'))
from product import Product
from device import""")
s=sub(s,'class Vision:', 'class Vision(Product):')
s=sub(s,'nd.Program(H/(tag+', 'nd.Program(HERE/(tag+')
s=sub(s,"),H/(tag+'.bin')","),HERE/(tag+'.bin')")
write('visual215.py',s)
