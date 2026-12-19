from pathlib import Path
import sys,os,subprocess,time,importlib,json,statistics,traceback,re,hashlib
from unittest.mock import patch
here=Path(__file__).resolve().parent
project=here.parent.parent
app=project/'dist/Phoenix-AI-Portable-win-x64/App'
source=Path('D:/Dev/BionicData/models/LiquidAI/LFM2.5-230M-GGUF/LFM2.5-230M-Q4_K_M.gguf')
if len(sys.argv)==1:
    with (here/'run.log').open('w') as log:
        proc=subprocess.run([app/'runtime/python/python.exe','-B','-u',__file__,'run'],stdout=log,stderr=subprocess.STDOUT,timeout=150)
    print('\n'.join((here/'run.log').read_text().splitlines()[-7:]))
    sys.exit(proc.returncode)
sys.path.insert(0,str(app/'experiments'))
sys.path.append(str(project/'cache/gemma-iron-env/Lib/site-packages'))
os.environ.update(PHOENIX_MODEL_DIR=str(app.parent/'Models'),PHOENIX_NPU_PROGRAMS=str(app/'cache/phoenix-portable-programs'),NPU_CHAT_X8_MODEL='lfm25-230m')
import npu_direct as nd
import lfm25_x8_model as engine
from checkpoint import GGUFCheckpoint
chat=importlib.import_module('010_lfm25_npu_chat')
def msg(p):return [dict(role='user',content=p)]
def main():
    nd.require_phoenix()
    result={'source':source.name,'bytes':source.stat().st_size,'sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    # Load candidate first. Only the constructor for the weight source is replaced.
    start=time.perf_counter()
    ck=GGUFCheckpoint(source)
    with patch.object(engine,'BF16Checkpoint',lambda _:ck):
        candidate=chat.NPUChat()
    result['gguf_load']=time.perf_counter()-start
    assert ck.used==set(ck.tensors),set(ck.tensors)-ck.used
    result['weights_read']=len(ck.used)
    del ck
    start=time.perf_counter()
    native=chat.NPUChat()
    result['native_load']=time.perf_counter()-start
    assert candidate.tokenizer.get_vocab()==native.tokenizer.get_vocab()
    assert candidate.model.table.array.tobytes()!=native.model.table.array.tobytes()
    print('load GGUF/native',round(result['gguf_load'],2),round(result['native_load'],2),'weights',result['weights_read'])
    models={'native':native,'gguf':candidate}
    cases=[
        ('What is the capital of France?','Paris'),('What is the capital of Italy?','Rome'),
        ('What is 7 plus 5? Give the answer in digits.','12'),('What is 9 times 6? Give the answer in digits.','54'),
        ('What color do you get by mixing blue and yellow paint?','green'),
        ('Which planet is known as the Red Planet?','Mars'),
        ('What is the opposite of hot? Give a single word.','cold'),
        ('Read the following meeting notes. '+'The council discussed water use, transport and the budget. '*100+
         'The final project name was Blue River. What was the project name?','Blue River')]
    result=json.loads((here/'first.json').read_text())
    for name,m in models.items():
        for row in result[name]['answers']:
            if row['expected'] not in ('12','54','green'):continue
            m.consumed.clear()
            r=m.respond(msg(row['prompt']),128)
            assert r['device']=='Phoenix NPU1'
            row['reply']=r
            row['correct']=bool(re.search(r'\b'+row['expected']+r'\b',r['response'],re.I))
            print(name,row['expected'],row['correct'],r['response'][:150])
    (here/'results.json').write_text(json.dumps(result,indent=2))
    nd.finish()
try:main()
except Exception:
    traceback.print_exc()
    nd.finish(1)
