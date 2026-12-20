from pathlib import Path
from sys import argv
root=Path(__file__).resolve().parent
old=root.parent/'219_bonsai_ternary'
s=(old/'build.py').read_text().replace('else (ins, outs)','else (count*ins, count*outs)')
s=s.replace('source_file=str(HERE /','source_file=str(HERE.parent / "219_bonsai_ternary" /')
s=s.replace('    shutil.copy2(binary, HERE / (name + ".xclbin"))','')
s=s.replace('name + ".bin"','name + f"-{count}.bin"')
s=s.replace('    build(sys.argv[1])','    for count in (2,3,4,5,6,8):\n        build("vector")')
s=s.replace('import Buffer, In','import Buffer, CompileTime, In').replace('program(data: In, result: Out):','program(data: In, result: Out, *, batches: CompileTime[int]):').replace('program.specialize()', 'program.specialize(batches=count)')
(root/'build.py').write_text(s)
ps=(old/'build.ps1').read_text().replace('219_bonsai_ternary','220_auto_optimizer')
(root/'vectors.ps1').write_text(ps)
