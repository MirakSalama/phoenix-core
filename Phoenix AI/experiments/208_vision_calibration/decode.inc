 def decode(self,graph,raw):
  p=self.p.reshape(-1,1024)
  buf=p.view('i1')
  p.fill(0)
  p[:,16:272]=graph['exp']
  if model=='mobile':
   p[0,0]=8
   buf[0,1088:2089]=raw[0].flatten()
   return self.send()[0,0].flatten()[:1001].view('u1')
  results=[]
  buf[:,1088:1344]=graph['sigmoid'].view('i1')
  for stride,v in zip((8,16,32),raw):
   h,w,c=v.shape
   assert h==w and h*stride==640 and c==144
   for j in range(0,h*w,len(p)*8):
    data=v.reshape(-1,c)[j:j+len(p)*8]
    n=len(data)
    assert n%8==0
    m=n//8
    p[:,0]=0;p[:m,0]=7;p[:m,1]=stride
    buf[:m,1344:2496]=data.reshape(m,-1)
    idx=np.arange(j,j+n)
    p[:m,624:640]=(np.stack([idx%w,idx//w],axis=1)*16*stride+8*stride).reshape(m,-1)
    results.append(self.send().reshape(-1,4,256)[:m,:,:176].copy().reshape(n,88))
  return np.concatenate(results)
