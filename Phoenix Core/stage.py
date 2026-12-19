"""Stage a development Bionic engine beside Core. Never modify installed packs."""
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
AI=ROOT.parent/'Phoenix AI'
BASE=AI/'experiments/163_integration/phoenix-lfm3-int8-win-x86_64-avx2-0.7.1'
PACK=ROOT/'dev/phoenix-core-lfm3-win-x86_64-avx2-1.0.0'


def stage():
    PACK.mkdir(parents=True,exist_ok=True)
    if (PACK/'phoenix-auto.exe').exists():
        raise ValueError('Refusing a mixed-provider pack')
    def read(name):
        return json.loads((BASE/name).read_text(encoding='utf8'))
    def write(name,data):
        (PACK/name).write_text(json.dumps(data,indent=2),encoding='utf8')
    manifest=read('backend-manifest.json')
    manifest.update(name='phoenix-core-lfm3-win-x86_64-avx2',version='1.0.0')
    write('backend-manifest.json',manifest)
    display=read('display-data.json')
    display[0][1].update(displayName='Phoenix Core · LFM3 NPU (development)',
        description='Local LFM3 QAD Q4_0 mapping to the verified 1024-position INT8 NPU model. Greedy text only.')
    write('display-data.json',display)
    artifacts=read('engine-protocol-server-artifacts.json')
    # Reuse the job-bound launcher. Its unsupported-model branch has no executable.
    files=['llama-server.exe','bridge.py','portable.txt','core.txt']
    artifacts['files']=[dict(relative_path=f,executable=f.endswith('.exe')) for f in files]
    write('engine-protocol-server-artifacts.json',artifacts)
    shutil.copyfile(BASE/'llama-server.exe',PACK/'llama-server.exe')
    shutil.copyfile(AI/'runtime-publication/lfm3-int8/bridge.py',PACK/'bridge.py')
    (PACK/'core.txt').write_text(str(ROOT),encoding='utf8')
    (PACK/'portable.txt').write_text(str(AI/'dist/Phoenix-AI-Portable-win-x64/App'),encoding='utf8')
    return PACK


if __name__=='__main__':
    print(stage().name)
