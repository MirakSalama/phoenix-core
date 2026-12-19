"""Adapted from 168 linker. Each column has a 864 KiB input and a 216 KiB return."""
import json,shutil,struct,subprocess,os,uuid,hashlib
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
L,R=[Path(p) for p in json.loads((here/'twenty-sections.json').read_text()).values()]
P=L
root=Path(os.environ['NPU_CACHE_HOME'])/'unified'
root.mkdir(exist_ok=True)
allcores={(i,j) for i in range(5) for j in range(2,6)}
def read_words(file):
    b=file.read_bytes()
    return list(struct.unpack('<%dI'%(len(b)//4),b))
def relocate(folder,name,width,base):
    w=read_words(folder/'cdo_main'/name)
    assert w[:3]==[4,0x4f4443,512] and len(w)==w[3]+5 and sum(w[:5])%2**32==0xffffffff
    i=5
    targets=Counter()
    while i<len(w):
        op=w[i]&65535
        n=(w[i]>>16)&255
        if n==255:
            i+=1
            n=w[i]
        assert op in (0x111,0x105,0x107,0x108)
        if op!=0x111:
            assert w[i+1]==0 and n>=3
            addr=w[i+2]
            col,row=addr>>25,(addr>>20)&31
            assert col<width and row<=5
            dest=(col+base,row)
            if row==0:assert dest[0] in (1,2,3,4)
            if op==0x105:assert (addr&0xfffff)+(n-2)*4<=0x100000
            w[i+2]=addr+(base<<25)
            if 'enable' in name:
                assert op==0x107 and addr&0xfffff==0x32000 and w[i+3:i+5]==[1,1]
                targets[dest]+=1
            if 'elfs' in name and op==0x105:
                if (addr&0xfffff)==0x20000:
                    assert 0<n-2<=4096
                    targets[dest]+=1
                else:
                     # Eight addresses and four exp coefficients.
                    assert dest in allcores and (addr&0xfffff)=={2:0x9000,3:0x5000,4:0x5000,5:0x8400}[row] and n==14 and all(0<v<0x4000 and v%4==0 for v in w[i+3:i+11]) and w[i+11:i+n+1]==[0x3d650e98,0x3e75fc83,0x3f317061,0x3f800001]
        i+=n+1
    assert i==len(w)
    return w[5:],targets
for label in ('elfs','init','enable'):
    name=f'main_aie_cdo_{label}.bin'
    a,ca=relocate(L,name,2,0)
    b,cb=relocate(R,name,3,2)
    if label!='init':
        assert ca+cb==Counter(allcores)
    # One zero-payload CDO NOOP preserves the compiler's 64-bit alignment.
    payload=a+([0x111] if len(a)%2 else [])+b
    head=[4,0x4f4443,512,len(payload)]
    words=head+[(~sum(head))&0xffffffff]+payload
    (root/name).write_bytes(struct.pack('<%dI'%len(words),*words))
    print(label,'verified',len(ca+cb),flush=True)

# The two tap plans use the global coordinates of their rows in both host buffers.
# Preserve local channel descriptors. Move only shim targets and completion columns.

tx=[];sync=[]
routes=[]
for folder,columns,shift in [(L,[0,1],0),(R,[2,3,4],2)]:
    b=bytearray((folder/'insts.bin').read_bytes())
    assert b[:8]==bytes([0,1,3,6,4,1,0,0])
    assert struct.unpack_from('<II',b,8)==(8*len(columns),16+284*len(columns))
    assert len(b)==16+284*len(columns)
    for j,column in enumerate(columns):
        col=max(column,1)
        channel=int(column==1)
        start=16+268*j
        for off,op in [(0,1),(48,129),(96,3),(124,0),(148,1),(196,129),(244,0)]:
            assert b[start+off]==op
            pos=start+off+(24 if op==129 else 8)
            addr=struct.unpack_from('<I',b,pos)[0]
            assert addr>>25==col-shift and 0x1d000<=(addr&0x1ffffff)<0x1d300
            struct.pack_into('<I',b,pos,addr+(shift<<25))
        tx.append(b[start:start+268])
        pos=16+268*len(columns)+16*j
        assert b[pos]==128 and b[pos+10]==col-shift and b[pos+15]==channel
        b[pos+10]=col
        sync.append(b[pos:pos+16])
        routes.append(dict(column=column,port=col,channel=channel,rows=[2,3,4,5]))
assert len({(r['port'],r['channel']) for r in routes})==5
body=b''.join(tx+sync)
(here/'twenty.bin').write_bytes(bytes([0,1,3,6,5,1,0,0])+struct.pack('<II',40,16+len(body))+body)
(here/'routes.json').write_text(json.dumps(routes,indent=2))
for f in root.glob('main_aie_cdo_*.bin'):
    (here/'image').mkdir(exist_ok=True)
    shutil.copy2(f,here/'image'/f.name)
bif=(P/'bif_main.bif').read_text().replace(str(P/'cdo_main'),str(root))
assert bif.count(str(root))==3
(root/'combined.bif').write_text(bif)
def tool(exe,*args):
    subprocess.run([str(exe),*args],cwd=root,check=True,timeout=25)
tool(Path(os.environ['MLIR_AIE_INSTALL_DIR'])/'bin/bootgen.exe','-arch','versal','-image','combined.bif','-o','unified.pdi','-w')
meta=json.loads((P/'partition_main.json').read_text())
part=meta['aie_partition']
part['partition']={'column_width':5,'start_columns':[0]}
part['PDIs'][0].update(uuid=str(uuid.uuid4()),file_name=str(root/'unified.pdi'))
(here/'twenty.json').write_text(json.dumps(meta,indent=2))
xrt=Path(os.environ['XRT_ROOT'])/'xclbinutil.exe'
tool(xrt,'--add-replace-section',f"MEM_TOPOLOGY:JSON:{P/'memTopology_main.json'}",
     '--add-kernel',P/'kernels_main.json','--add-replace-section',f"AIE_PARTITION:JSON:{here/'twenty.json'}",
     '--force','--output',here/'twenty.xclbin')
out=here/'inspect20'
out.mkdir(exist_ok=True)
tool(xrt,'--input',here/'twenty.xclbin','--dump-section',f"AIE_PARTITION:JSON:{out/'readback.json'}",'--force')
check=json.loads((out/'readback.json').read_text())['aie_partition']
assert check['partition']=={'column_width':'5','start_columns':['0']}
assert len(check['PDIs'])==1 and (out/check['PDIs'][0]['file_name']).read_bytes()==(root/'unified.pdi').read_bytes()
(here/'verified.json').write_text(json.dumps(dict(cores=sorted(allcores),ports=[1,2,3,4],sha256={file.name:hashlib.sha256(file.read_bytes()).hexdigest() for file in [here/'twenty.xclbin',here/'twenty.bin']}),indent=2))
print('Combined 20-core image verified.')







