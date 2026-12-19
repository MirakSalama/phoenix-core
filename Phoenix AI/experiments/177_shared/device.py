"""Reuse 174's normalization, conversation state, reduction and output logic."""
from pathlib import Path
h=Path(__file__).resolve().parent
src=h.parent/'174_predictive'
def edit(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def device(peer):
    orig=(src/('relay.cc' if peer else 'decode.cc')).read_text()
    s=orig[:orig.index('[[gnu::noinline]] void consume')]
    s=edit(s,'ACT = HIDDEN, WORK = ACT + FFN','ACT = 12800, WORK = 8192')
    s=edit(s,'AUX = WORK + HIDDEN','AUX = ACT')
    s+=orig[orig.index('[[gnu::noinline]] void quant'):orig.index('[[gnu::noinline]] void advance')]
    s=edit(s,'  case 1:', '  case 7:' if peer else '  case 6:')
    s=edit(s,'    copy(work, o, SLICE);','    copy(work+j*SLICE, o, SLICE);')
    s=edit(s,'    if(ctl[POS]+1!=ctl[WIDTH])return;','')
    if peer:
        s=edit(s,'  default:\n    auto *v=', '''  case 8:
    copy(work,o,SLICE);
    return;
  default: return;
  case 5:
    auto *v=''')
    s+=orig[orig.index('#include "input.inc"'):]
    if peer:
        s=edit(s,'ctl[SEG]!=1 || ctl[MODE]==VOCAB','ctl[SEG]!=6 && (!ctl[11] || ctl[SEG]<5)')
    return edit(s,'    advance(mem, state, ctl);','''    {
      __builtin_memcpy(ctl,obj,16);
      __builtin_memcpy(ctl+14,obj+8,8);
      ctl[BLOCKS]=read_i32(obj+12);
    }''')

def emit():
    for i,name in enumerate(('decode.cc','relay.cc')):
        (h/name).write_text(device(i))
    (h/'merge.cc').write_text(edit((src/'merge.cc').read_text(),'if(stage==1)','if(stage==6)'))
