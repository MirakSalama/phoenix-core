"""Reuse the verified 213 packet geometry and linker and 012 vector math source."""
from pathlib import Path
import shutil
H=Path(__file__).resolve().parent
p=H.parent/'kernels/pk'
y=H.parent/'213_yolo_flow'
link=(y/'link20.py').read_text()
# PEANO emits four branch addresses and pk_fast's four FP32 polynomial constants.
check='all(0<v<0x4000 and v%4==0 for v in w[i+3:i+n+1])'
assert link.count(check)==1
(H/'link20.py').write_text(link.replace(check,
    'all(0<v<0x4000 and v%4==0 for v in w[i+3:i+7]) and w[i+7:i+n+1]==[0x3d650e98,0x3e75fc83,0x3f317061,0x3f800001]').replace('No embedded parameters.', 'Four addresses and four exp coefficients.'))
(H/'build.ps1').write_text((y/'build.ps1').read_text().replace('213_yolo_flow',H.name))
src=(y/'chains.py').read_text()
assert 'vision213_' in src
(H/'chains.py').write_text(src.replace('vision213_','vl214_').replace('Experiment 213','Experiment 214').replace("'-O2'","'-Oz'"))
for f in ['pk_common.h','pk_math.h']:shutil.copyfile(p/f,H/f)
fast=(p/'pk_fast.cc').read_text()
core=(p/'pk_core.cc').read_text()
(H/'math.cc').write_text(fast[:fast.index('// Eight keys')]+core[core.index('// 1/sqrt(v)'):core.index('// GEMM epilogue')]+ '\n}\n'+(H/'vision.inc').read_text())
