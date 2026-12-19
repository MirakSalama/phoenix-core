from pathlib import Path
import sys,inspect,shutil,hashlib
from layout import install
h=Path(__file__).resolve().parent
e=h.parent
sys.path.insert(0,str(e))
import aie.iron as iron
from aie.iron.device import NPU1
iron.set_current_device(NPU1())
import gemma4_x8_model as x
one='full' not in sys.argv
fast='ref' not in sys.argv and 'head' not in sys.argv
install(x,one,fast)
cc=x.KERNEL.read_text()
src=inspect.getsource(x.token_design)
if one:src=src.replace('range(LAYERS)','range(1)')
if fast:
    inc=(e/'162_int8/int8.inc').read_text().split('[[gnu::noinline]] void input8')[0]
    inc=inc.replace('ctl[10]','ctl[11]').replace('m+AUX+group','m+ACT+7168+group').replace('int group=part/width;','int group=ctl[12];').replace('int col=part-group*width;','int col=ctl[13]; ctl[13]=col+1;').replace('if(col+1==width){','if(col+1==width){ctl[13]=0;ctl[12]=group+1;').replace('unroll_count(3)','unroll(disable)')
    inc+="""
[[gnu::noinline]] void dense(const bfloat16 *o,bfloat16 *m,float *s,int32_t *ctl,int p,int n,int scales){
  if(!p){ quant(m+ACT,n,ctl);ctl[12]=0;ctl[13]=0; }
  if(p<scales)copy(o,m+ACT+7168+p*OBJ,OBJ);
  else project(o,m,s,ctl,p-scales,n/64);
}
"""
    a=cc.index('[[gnu::noinline]] void consume')
    cc=cc[:a]+inc+cc[a:]
    cc=cc.replace('row_part(o, act, s, work + i / HOBJ, i % HOBJ, HOBJ);','dense(o,m,s,ctl,i,HIDDEN,1+(head==512 && ctl[OWNER]));')
    for start,end,call in [('const int part = i - cols;','    }','dense(o,m,s,ctl,i-cols,cols*OBJ,1);'),('const int part = i - 3 * HOBJ, row','    }','dense(o,m,s,ctl,i-9,HIDDEN,rows/256);')]:
        while start in cc:
            a=cc.index(start);b=cc.index(end,a)
            cc=cc[:a]+call+'\n'+cc[b:]
    cc=cc.replace('(head + owner * head / 4) * HOBJ','(head + owner * head / 4)*3/2+1+(head==512 && owner)').replace('(8 * head / OBJ) * (SLICE + 1)','(8*head/OBJ)*97+1').replace('HOBJ * (3 + 2 * rows)','9+3*rows+rows/256').replace('cols * (SLICE + 1)','cols*97+1')
    src=src.replace('compile_flags=["-Oz"]','compile_flags=["-Oz","-mllvm","-enable-pipeliner=false","-fno-unroll-loops"]')
    if one:
        # The first layer always owns its cache and uses sliding attention.
        import re
        for field,val in [('KIND','SLIDING'),('OWNER','1'),('WIDTH','6144'),('FIRST','1'),('TIER','64')]:
            cc=re.sub(r'  ctl\['+field+r'\] = read_i32[^;]+;', '',cc)
            cc=cc.replace('ctl['+field+']',val)
    else:
        a=cc.index('    ctl[KIND] = read_i32')
        b=cc.index('    if (ctl[FIRST])',a)
        cc=cc[:a]+"""    __builtin_memcpy(ctl+4,m+HDR+64,32);
    ctl[PAST]=read_i32(m+AUX+256);
"""+cc[b:]
        a=cc.index('  const int head',cc.index('void advance('))
        b=cc.index('    s[0] = -1.0e30f;',a)
        cc=cc[:a]+"""  int seg=ctl[SEG]==8?0:ctl[SEG]+1;
  ctl[SEG]=seg;
  __builtin_memcpy(ctl,m+HDR+16+4*seg,8);
  if(seg==2){
    int head=ctl[KIND]==FULL?512:256;
"""+cc[b:]
        # A separate unmodified BF16 NPU program selects the next token.
        cc=cc.replace("kind == VOCAB","false").replace("ctl[KIND] == VOCAB","false")
        src=src.replace('compile_flags=["-Oz","-mllvm","-enable-pipeliner=false","-fno-unroll-loops"]','compile_flags=["-Oz","-fno-unroll-loops"]')
        cc=cc.replace('s[0] = -3.4028235e38f;', '')

    x.KERNEL=h/'decode.cc'
    x.KERNEL.write_text(cc)
if 'head' in sys.argv:
    src=src.replace('range(LAYERS)','range(0)')
if 'byte' in sys.argv:
    x.TABLE_LEN=8*64*769*512
    src=src.replace('k * rows * HIDDEN, rows * HIDDEN','k * 64*769*512, 64*769*512')
    inc=(h/'decode.cc').read_text()
    inc=inc[inc.index('// 16 output rows'):inc.index('[[gnu::noinline]] void consume')]
    inc=inc.replace('reinterpret_cast<int32_t*>(s)','reinterpret_cast<int32_t*>(s+16)')
    inc+="""
[[gnu::noinline]] void score8(const bfloat16 *o,bfloat16 *m,float *s,int32_t *ctl,int i){
  int p=i%769;
  if(!p){
    if(!i)quant(m+ACT,HIDDEN,ctl);
    ctl[12]=0;ctl[13]=0;
    copy(o,m+ACT+7168,OBJ);
    return;
  }
  project(o,m,s,ctl,p-1,24);
  if(p==768){
    float best=s[0];int idx=-1;
    for(int k=0;k<512;k++){
      float val=static_cast<float>(m[WORK+k]);
      if(val>best){best=val;idx=k;}
    }
    if(idx>=0){s[0]=best;s[1]=static_cast<float>((i/769)*512+idx);}
  }
}
"""
    a=cc.index('[[gnu::noinline]] void consume')
    cc=cc[:a]+inc+cc[a:]
    cc=cc.replace('head_score(o, act, s, i);','score8(o,m,s,ctl,i);').replace('32768 * HOBJ','64*769')
    cc=cc.replace('kind == VOCAB','true').replace('ctl[KIND] == VOCAB','true')
    x.KERNEL=h/'selector.cc'
    x.KERNEL.write_text(cc)
exec(src,vars(x))
for head in ([False] if one else ['head' in sys.argv]):
    name=('layer' if fast else 'ref') if one else ('head' if head else 'body')
    if 'byte' in sys.argv:name='byte'
    tag='gem204_'+name+hashlib.sha256((cc+src).encode()).hexdigest()[:10]
    files=x.token_design(64 if one else 256,head).specialize(tag=tag).compilable.compile()
    for f,ext in zip(files,('xclbin','bin'),strict=True):shutil.copy2(f,h/(name+'.'+ext))
    print('built',tag,flush=True)
