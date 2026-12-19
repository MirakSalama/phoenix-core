from screen import core,H,launch,json,time
import traceback
cases={'mobile':['dog','goldfish','African_elephant','tabby','banana'],'yolo':['bus','dog','zidane','tabby','African_elephant']}
def batch(folder):
 with core.performance():
  for name,images in cases.items():
   try:
    for i,case in enumerate(images):
     rows=[]
     for t in ([20,16] if i%2==0 else [16,20]):
      d=folder/name/f'{i}-{t}'
      r=launch(name,t,d,[case])
      rows.append(r['rows'][0])
      print(name,case,t,round(rows[-1]['ms'],1),rows[-1]['sha'][:8],flush=True)
     if rows[0]['sha']!=rows[1]['sha']:raise ValueError('layout mismatch')
   except Exception:
    traceback.print_exc()
    print((d/'worker.log').read_text()[-460:],flush=True)
if __name__=='__main__':batch(H/'runs')
