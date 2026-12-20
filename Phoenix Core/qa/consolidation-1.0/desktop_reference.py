from pathlib import Path
import subprocess,json,os
root=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(root))
qa=root/'qa/consolidation-1.0'
app=root.parent/'Phoenix AI/dist/Phoenix-AI-Portable-win-x64/App'
cases=json.loads((root.parent/'Phoenix AI/experiments/115_project_replay/visible.json').read_text())
from validate51 import idle,e
assert idle()
with e.performance():
 for i in range(2):
  job=dict(kind='chat',id=i+1,messages=cases[i]['messages'],max_tokens=32)
  p=subprocess.run(['dotnet',qa/'bin/Release/net10.0/Probe.dll',app,'Lfm3'],input=json.dumps(job)+'\n',encoding='utf8',capture_output=True,timeout=150,env=dict(os.environ,PHOENIX_QA_PROFILE=str(qa/'profiles')),creationflags=subprocess.CREATE_NO_WINDOW)
  (qa/f'full-{i}.log').write_text(p.stderr+'\n'+p.stdout,encoding='utf8')
  p.check_returncode()
  row,=[r for r in map(json.loads,p.stdout.splitlines()) if r['kind']=='reply']
  print(row['response'],row['generated_ids'],row['generation_stop'],row['device'],flush=True)
assert idle()
