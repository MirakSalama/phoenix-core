"""Reuse 219's compiled cores and FIFOs. Only the DMA sequence changes."""
from pathlib import Path
from textwrap import indent
import sys
root=Path(__file__).resolve().parent
old=root.parent/'219_bonsai_ternary'
for width in map(int,sys.argv[1:]):
    name=f'ternary{width}'
    src=(old/(name+'.py')).read_text()
    src=src.replace('    transaction = TaskGroup()', '    transaction = TaskGroup()')
    start=src.index('        transaction = TaskGroup()')
    end=src.index('    runtime = Runtime(sequence',start)
    body=src[start:end]
    body=body.replace('k * local_rows','(batch * STREAMS + k) * local_rows').replace('ROWS * ROW_WORDS,','BATCH * ROWS * ROW_WORDS,').replace('((ROWS,),','((BATCH * ROWS,),')
    src=src[:start]+'        for batch in range(BATCH):\n'+indent(body,'    ')+src[end:].replace('[(ROWS * ROW_WORDS,','[(BATCH * ROWS * ROW_WORDS,').replace('[(ROWS,),','[(BATCH * ROWS,),')
    src=src.replace('import argparse','import argparse, os\nBATCH=int(os.environ["PHOENIX_BATCH"])')
    src=src.replace('Path(__file__).with_name(','''(Path(__file__).resolve().parent.parent/'219_bonsai_ternary'/(''').replace('"bonsai_q1.cc").resolve()', '"bonsai_q1.cc")).resolve()')
    src=src.replace('    shutil.copy2(binary, args.output / (PROGRAM_NAME + ".xclbin"))','').replace('PROGRAM_NAME + ".bin"', 'PROGRAM_NAME + f"-{BATCH}.bin"')
    (root/(name+'.py')).write_text(src)
    (root/(name+'.ps1')).write_text((old/(name+'.ps1')).read_text())
