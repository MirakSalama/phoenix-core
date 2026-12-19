"""Separate numerical validation. No reference tensors used in a full visual pass."""
from batch import H,launch,batch,json
import numpy as np
def compare(d,k):
    def read(folder):
        return (np.load(folder/(k+'.npy'),allow_pickle=False).astype('u4')<<16).view('f4')
    a,b=read(H/'fixtures'),read(d)
    assert a.shape==b.shape and np.isfinite(b).all()
    return dict(cosine=float(np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),
                relative=float(np.linalg.norm(a-b)/np.linalg.norm(a)),max_abs=float(np.abs(a-b).max()))
def screen(d):
    scores={}
    for t in (20,16):
        dest=d/str(t)
        launch(dest,'visual.py',str(t),'block','bus',timeout=140)
        s={k:compare(dest,k) for k in ('patch','block','bus')}
        scores[t]=s
        print(t,s,flush=True)
        (d/'quality.json').write_text(json.dumps(scores,indent=2))
        assert all(v['cosine']>.995 and v['relative']<.1 for v in s.values()),'First block or projector mismatch'
    for k in ('patch','block','bus'):
        assert (d/'16'/(k+'.npy')).read_bytes()==(d/'20'/(k+'.npy')).read_bytes()
    (d/'passed').write_text('patch, first block and standalone projector passed')
if __name__=='__main__':batch('block',screen)
