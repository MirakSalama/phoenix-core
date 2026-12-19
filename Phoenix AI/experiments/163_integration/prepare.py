from pathlib import Path
import shutil,hashlib
e=Path(__file__).resolve().parents[1]
src=e/'163_full_int8'
dest=e/'lfm3_int8'
(dest/'__init__.py').touch()
files=['layout.py','full.bin','body.bin','full.xclbin']
for f in files:shutil.copyfile(src/f,dest/f)
s=(src/'packed.py').read_text().replace('from layout','from .layout').replace('import json, gc','import json, hashlib\nfrom .cache import load_or_pack')
s=s.replace('        self.program=',f'''        expected={ {f:hashlib.sha256((src/f).read_bytes()).hexdigest() for f in files[1:]}!r}
        for file,sha in expected.items():
            if hashlib.sha256((h/file).read_bytes()).hexdigest()!=sha:
                raise RuntimeError("Invalid LFM3 NPU program: "+file)
        self.program=''')
a=s.index('        gamma=')
b=s.index('        for buf in self.weights')
s=s[:a]+'''        version = tuple(hashlib.sha256(file.read_bytes()).digest() for file in
                        (Path(__file__), h/'layout.py', Path(x.__file__), x.MODEL/'config.json'))
        self.cache_status=load_or_pack(x.MODEL/'model.safetensors', version,
            (buf.array for buf in self.weights), lambda: self._pack(ck,layers))
        if log:
            log("LFM3 8-bit weights: " + self.cache_status)
'''+s[b:]+'''
    def _pack(self,ck,layers):
'''+s[a:b]
(dest/'packed.py').write_text(s)
def change(file,old,new):
    s=file.read_text(encoding='utf8')
    assert s.count(old)==1,old
    file.write_text(s.replace(old,new),encoding='utf8')
f=e/'lfm3_x8_chat.py'
change(f,'status=report_status, tiers=TIERS):','status=report_status, tiers=TIERS, *, shared=False):')
change(f,'        self.model = X8Lfm3(status, tiers)','''        use_int8 = (not shared and tiers == TIERS and os.environ.get("PHOENIX_NPU_PROGRAMS")
                    and os.environ.get("PHOENIX_LFM3_INT8", "1") != "0")
        if use_int8:
            from lfm3_int8.packed import Packed
            self.model = Packed(status)
        else:
            self.model = X8Lfm3(status, tiers)''')
change(f,'if (os.environ.get("PHOENIX_NPU_PROGRAMS") and tiers','if (not use_int8 and os.environ.get("PHOENIX_NPU_PROGRAMS") and tiers')
f=e/'phoenix_batch.py'
change(f,'def load_chat(name, gguf):','def load_chat(name, gguf, *, shared=False):')
change(f,'chat=module.FusedChat(lambda *args:None)','chat=module.FusedChat(lambda *args:None, **({"shared": shared} if name=="lfm3" else {}))')
change(f,'chat=load_chat(model,gguf)','chat=load_chat(model,gguf,shared=not native and not gguf and len(prompts)==4)')
p=e.parent/'scripts/package-phoenix.ps1'
key="Copy-Files (Join-Path $project 'experiments/npu_cohorts')"
change(p,key,"""Copy-Files (Join-Path $project 'experiments/lfm3_int8') (Join-Path $release 'experiments/lfm3_int8') @(
    '__init__.py','cache.py','layout.py','packed.py','full.xclbin','full.bin','body.bin'
)
"""+key)
