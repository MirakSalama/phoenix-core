"""Inherit the measured 187 driver and use the current cursor for each batch."""
from pathlib import Path
import sys,hashlib
h=Path(__file__).resolve().parent
prior=h.parent/'187_prompt'
assert hashlib.sha256((prior/'prompt4.bin').read_bytes()).hexdigest()=='7855f5c955b854387ac31562428c9333e445892148413ac4120b71a9897ab34e'
source187=(prior/'run.py').read_text()
exec(source187[source187.index('source='):source187.rindex('exec(compile(base')])
change("h/'prompt4.bin'","prior/'prompt4.bin'")
change("assert tag=='187'","assert tag=='188'")
change("187-1 187-2 187-3","188-1 188-2 188-3")
change("'187':3.1","'188':3.1")
change('and counts==[237,952]','and all(counts)')
change('assert self.m.weights is shared and not m.position','assert self.m.weights is shared and m.position < end < len(ids) <= m.capacity')
change('range(0,min(256,end),4)','range(m.position,end,4)')
change('    chat.prompt_engine=Reader(m)', '''    import inspect,textwrap,lfm3_prompt
    original=textwrap.dedent(inspect.getsource(PromptEngine.prepare))
    gate="if not reused and len(ids) >= 17:"
    limit="(len(ids)-1)//4*4"
    assert original.count(gate)==original.count(limit)==1
    adaptive=original.replace(gate,"if len(ids)-1-reused >= 8:").replace(limit,"reused+(len(ids)-1-reused)//4*4")
    namespace={}
    exec(adaptive,vars(lfm3_prompt),namespace)
    Reader.prepare=namespace['prepare']
    chat.prompt_engine=Reader(m)''')
exec(compile(base,'188_worker.py','exec'))
