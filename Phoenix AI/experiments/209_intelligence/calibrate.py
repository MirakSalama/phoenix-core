from registry import *
import statistics as st,subprocess as sp
sys.path.insert(0,str(E/'207_phoenix_core'))
import core
def execute(path):
 spec=identify(path)
 name=spec['model']
 result={}
 for t in spec['tiles']:
  d=H/'runs'/f'{name}{t}'
  d.mkdir(parents=True,exist_ok=True)
  args=[H/'text_device.py',str(t),d] if name=='lfm' else [V/'device.py','yolo',str(t),d,'bus']
  with (d/'log.txt').open('w') as f:
   sp.run([core.p.PYTHON,'-B','-u',*args],timeout=85,stdout=f,stderr=sp.STDOUT,check=True,creationflags=sp.CREATE_NO_WINDOW)
  a=json.loads((d/'result.json').read_text())
  if name=='yolo':
   original=json.loads((V/'runs/yolo'/f'0-{t}'/'result.json').read_text())
   assert original['rows'][0]['sha']==a['rows'][0]['sha']
   a['rows'][0]['ok']=True
  result[t]=a
  print(name,t,round(st.mean(x['ms'] for x in a['rows']),2),round(a['peak_mib']),flush=True)
 a,b=spec['tiles']
 if name=='lfm':
  # 16 is the default here, and 8 is an archived native control.
  decision=core.decide(list(zip(result[b]['rows'],result[a]['rows'])))
  spec['selected']=8 if decision['tiles']==16 else 16
 else:
  old=json.loads((V/'yolo-profile.json').read_text())
  spec['selected']=old['tiles']
  assert result[20]['rows'][0]['ms']<result[16]['rows'][0]['ms']
 spec['performance']=result
 (H/(name+'-plan.json')).write_text(json.dumps(spec,indent=1))
 from route import freeze
 freeze(name)
if __name__=='__main__':
 with core.performance():
  for f in (TEXT,H/'inputs/renamed.bin'):
   try:execute(f)
   except sp.CalledProcessError as e:print(e)

