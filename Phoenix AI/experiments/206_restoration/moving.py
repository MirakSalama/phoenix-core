import train,quality
from train import *
files[:]=["../"+f for f in files]
rng=np.random.default_rng(2062)
def moving(i,kind,j):
    if i==2:return load(i,kind,j)
    with np.load('motion%d.npz'%i) as d:return d[kind+str(j)],d['y']
for i in [3,4,5]:
    if Path("motion%d.npz"%i).exists():continue
    a=ff(['-i',files[i],'-an','-vf','trim=start_frame=48,crop=224:224,format=gray','-frames:v','208','-f','rawvideo','-'])
    windows=np.frombuffer(a,'u1').reshape(-1,16,224,224)
    m=np.abs(np.diff(windows.astype('f'),axis=1)).mean((1,2,3))
    n=m.argmax();y=windows[n]
    print(i,48+n*16,m[n],len(np.unique(y,axis=0)))
    d={'y':y,'codec0':codec(y,'libx264',35),'codec1':codec(y,'libvpx-vp9',42)}
    for j,s in enumerate([12,20]):d['noise'+str(j)]=np.clip(np.rint(y+rng.normal(0,s,y.shape)),0,255).astype('u1')
    np.savez('motion%d.npz'%i,**d)
quality.load=moving
for k in ('noise','codec'):
    # preserve primary evidence. Redirect output paths in this module to separate review folder.
    quality.review(k)


