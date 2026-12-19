"""Build the experimental 16-way variant from Phoenix's exact 230M sources."""
from pathlib import Path
here=Path(__file__).resolve().parent
exp=here.parent
def sub(s,a,b):
    assert a in s,a
    return s.replace(a,b)
def section(s,start,end,fn):
    i=s.index(start)
    j=s.index(end,i)
    return s[:i]+fn(s[i:j])+s[j:]

c=(exp/'kernels/x8/x8_core.cc').read_text()
c=sub(c,'FFN_ROWS = VEC / 8','FFN_ROWS = VEC / 16')
c=section(c,'void conv_gate','// ---',lambda t:t.replace('128','64').replace('256','128'))
c=sub(c,'c < 8;', 'c < 16;').replace('c * 64','c * 32')
# Paired row streams alternate objects. Repeating an odd length broadcast
# gives both cores a permutation of the same data without a zero-stride DMA.
c=c.replace('switch (ctl[SEG]) {','''const int parity = ctl[CORE] & 1;
  if (ctl[SEG] == 0 && i < 3) {
    i = (2*i + parity) % 3;
  } else if ((ctl[SEG] == 2 || ctl[SEG] == 3) && ctl[MODE] != MODE_HEAD) {
    if (i < 3) {
      i = (2*i + parity) % 3;
      if (i == 2) return;
    } else --i;
  } else if (ctl[SEG] == 4 && i < 5) {
    i = (2*i + parity) % 5;
  }
  switch (ctl[SEG]) {''',1)
c=sub(c,'128 * ctl[CORE]', '64 * ctl[CORE]')
c=sub(c,'copy(sh + j * OBJ, o, j == 0 ? 128 : OBJ);',
      'copy(sh + j * OBJ + (j == 0 && ctl[MODE] == MODE_ATTENTION ? 64*(ctl[CORE]&1) : 0), o, j == 0 ? 64 : OBJ);')
c=section(c,'    cast(acc, work, 128);','// Per-segment',lambda t:t.replace('128','64'))
c=sub(c,'2 + 2 * 128, 4 + 4 * FFN_ROWS, FFN_INPUT_OBJECTS * 129','3 + 2 * 64, 5 + 4 * FFN_ROWS, FFN_INPUT_OBJECTS * 65')
c=sub(c,'384, 128, 2 * FFN_ROWS, 128','384, 64, 2 * FFN_ROWS, 64')
# One query per tile. Neighbours share the key/value weights.
c=c.replace('h < 2;', 'h < 1;').replace('  norm_rope(work + 64, work + HDR, cos, sin);','')
c=section(c,'void attn_prep','// ---',lambda t:t.replace('work + 128','work + 64'))
c=c.replace('sh + j * OBJ + (j == 0 && ctl[MODE] == MODE_ATTENTION ? 64*(ctl[CORE]&1) : 0)','sh + j * OBJ')
c=c.replace('(2*i + parity) % 3','ctl[11+i]').replace('(2*i + parity) % 5','ctl[14+i]')
c=c.replace('cast(acc, work, 384)','cast(acc, work, 192)').replace('{0, 384,','{0, 192,')
(here/'x8_math.h').write_text((exp/'kernels/x8/x8_math.h').read_text().replace('h < 2;', 'h < 1;'))
(here/'tile.cc').write_text(c)
p=(exp/'lfm25_x8.py').read_text()
p=section(p,'def token_design','def _tokens',lambda _: 'if not os.environ.get("PHOENIX_NPU_PROGRAMS"):\n'+__import__('textwrap').indent((here/'design.txt').read_text(),'    ')+'\n')
p=section(p,'def _tokens','# ---------------------------------------------------------------- packing',lambda _:'')
for a,b in [('CORES = 8','CORES = 16'),('384, 256','192, 256'),('_LEN = 128 *','_LEN = 64 *'),
            ('(2 * FFN_ROWS,),','(384,),'),('int(k == 0)','int(k < 2)'),
            ('KDIR = Path(__file__).resolve().parent /','KDIR = Path(__file__).resolve().parent.parent /'),
            ('str(KDIR / "x8_core.cc")','str(Path(__file__).with_name("tile.cc"))'),
            ('down[128 * k:128 * (k + 1)]','down[64 * k:64 * (k + 1)]'),
            ('slice(128 * k, 128 * (k + 1))','slice(64 * k, 64 * (k + 1))'),
            ('o[128 * k:128 * (k + 1)]','o[64 * k:64 * (k + 1)]'),
            ('q[128 * k:128 * (k + 1)]','q[128 * (k//2):128 * (k//2 + 1)]'),
            ('kk[64 * k:64 * (k + 1)]','kk[64 * (k//2):64 * (k//2 + 1)]'),
            ('v[64 * k:64 * (k + 1)]','v[64 * (k//2):64 * (k//2 + 1)]')]:
    p=sub(p,a,b)
p=sub(p,'q[128 * (k//2):128 * (k//2 + 1)]','q[64*k:64*(k+1)]')
p=sub(p,'192, 256','192, 192')
p=sub(p,'MAX_CAPACITY * 128 + OBJ','2 * (64 * 128 + OBJ)')
p=sub(p,'(CORES + 1) * CACHE_STRIDE','9 * CACHE_STRIDE')
p=sub(p,'(CORES - 1) * CACHE_STRIDE + OBJ','8 * CACHE_STRIDE')
p=p.replace('(16,), np.dtype[np.int32]', '(20,), np.dtype[np.int32]').replace('np.zeros(16, dtype=np.int32)','np.zeros(20, dtype=np.int32)')
p=sub(p,'    return ctl','    ctl[11:14]=(2*np.arange(3)+k%2)%3\n    ctl[14:19]=(2*np.arange(5)+k%2)%5\n    return ctl')
p=p[:p.index('    into[HEAD_OFFSET:W_LEN] = pack_head(ck)')]+'''    into[HEAD_OFFSET:W_LEN] = pack_head(ck)
    boundaries=LAYER_OFFSETS+[HEAD_OFFSET,W_LEN]
    for lo,hi in zip(boundaries,boundaries[1:]):
        rows=into[lo:hi].reshape(8,2,-1,OBJ)
        into[lo:hi]=rows.transpose(0,2,1,3).flatten()
        headers=into[lo:hi].reshape(8,-1,2,OBJ)[:,2,:,:].copy().view(np.int32)
        expected=MODE_HEAD if lo==HEAD_OFFSET else MODE_ATTENTION if KINDS[LAYER_OFFSETS.index(lo)]=='attention' else MODE_RECURRENT
        assert np.all(headers[:,:,250]==expected)
        assert np.all(headers[:,:,252]==(VOCAB_ROWS if lo==HEAD_OFFSET else REC_ROWS))
'''
(here/'x16.py').write_text(p)
