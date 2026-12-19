import os,sys,time,json,traceback
from pathlib import Path
h=Path(__file__).resolve().parent
app=h.parents[1]/'dist/Phoenix-AI-Portable-win-x64/App'
models=app.parent/'Models'
sys.path.insert(0,str(app/'experiments'))
os.environ.update(PHOENIX_MODEL_DIR=str(models),PHOENIX_NPU_PROGRAMS=str(models/'lfm3-1.7b/npu-programs'),NPU_CHAT_X8_MODEL='lfm25-230m')
import npu_direct as nd,phoenix_batch
try:
    from lfm3_x8_chat import FusedChat
    t=time.perf_counter()
    chat=FusedChat(lambda *a:None)
    load=time.perf_counter()-t
    state=chat.model.cache_status
    print('load',load,state,flush=True)
    assert state==sys.argv[1]
    rows=json.loads((h.parent/'163_full_int8/data-20261216-165344/163.json').read_text())
    chat.model.blocked_token=chat.think_token
    for row in rows[:int(sys.argv[2])]:
        result=chat.respond_ids(row['input'],max(160,len(row['generated_ids'])+1))
        assert result['device']=='Phoenix NPU1' and result['generated_ids']==row['generated_ids']
        print(row['case'],row['turn'],result['generated_tokens'],'match',flush=True)
    nd.finish()
except BaseException:
    traceback.print_exc()
    nd.finish(1)
