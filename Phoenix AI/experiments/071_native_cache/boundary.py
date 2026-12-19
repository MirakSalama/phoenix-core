"""Check stock vs adaptive during one reply and pre-dispatch fallback."""
from pathlib import Path
import os,sys,traceback
here=Path(__file__).resolve().parent
app=here.parent.parent/'dist/Phoenix-AI-Portable-win-x64/App'
sys.path.insert(0,str(app/'experiments'))
os.environ.update(PHOENIX_MODEL_DIR=str(app.parent/'Models'),PHOENIX_NPU_PROGRAMS=str(app/'cache/phoenix-portable-programs'),NPU_CHAT_X8_MODEL='lfm25-230m')
import numpy as np
import npu_direct as nd
from lfm25_x8_model import X8Model,MODEL
from tokenizers import Tokenizer
def test():
    nd.require_phoenix()
    m=X8Model()
    history=m._history
    assert history is not None
    prompt=Tokenizer.from_file(str(MODEL/'tokenizer.json')).encode('The water is blue. '*100,add_special_tokens=False).ids
    for i in range(0,252,4):m.prefill_batch(prompt[i:i+4])
    io=m.io.from_device().copy()
    class Failure:
        def prepare(self,pos):raise RuntimeError('simulated upload failure')
    for name,option in [('control',None),('adaptive',history),('fallback',Failure())]:
        m._history=option
        m.position=252
        m.io.write(io)
        active=[]
        seq=[]
        t=prompt[252]
        for n in range(252,269):
            before=m.adaptive_steps
            t=m.step(t)
            if m.adaptive_steps>before:active.append(n)
            seq.append(t)
        if name=='control':expected=seq,m.hidden().copy()
        assert seq==expected[0] and np.array_equal(m.hidden(),expected[1])
        assert active==(list(range(257,269)) if name=='adaptive' else [])
        if name=='fallback':assert m._history is None
        print(name,'matched',len(seq),'active',active)
    nd.finish()
try:test()
except Exception:
    traceback.print_exc()
    nd.finish(1)
