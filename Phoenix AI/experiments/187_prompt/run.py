from build import build
from pathlib import Path
import sys
h=Path(__file__).resolve().parent
if len(sys.argv)==1:build()
source=(h.parent/'186_shared/run.py').read_text()
exec(source[:source.rindex("exec(compile(base")])
change("assert tag=='186'","assert tag=='187'")
change("m.program.entry(image/'verify4.bin')","m.program.entry(h/'prompt4.bin')")
change('(select or n==1)','((n==4 and not select) or n==1)')
change('self.verify[n] if select else','self.verify[n] if select or n==4 else')
change('m.block(ids[i:i+4])','m.block(ids[i:i+4],False)')
change('and all(counts)','and counts==[237,952]')
change('186-1 186-2 186-3','187-1 187-2 187-3')
change("'186':3.1","'187':3.1")
exec(compile(base,'187_worker.py','exec'))

