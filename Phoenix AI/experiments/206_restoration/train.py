import os,subprocess as sp,numpy as np,torch as t,torch.nn as nn,torch.nn.functional as F
from pathlib import Path
import json,hashlib
from scipy.ndimage import uniform_filter as box
t.set_num_threads(3)
rng=np.random.default_rng(206)
t.manual_seed(206)
src='../205_neural_enhancer/'
files=[src+'tree.avi','../../../Perch/Zuzu.mp4','../../../Perch/experiments/zuzu-rust/starlight/Starlight.mp4',src+'vtest.avi',src+'Megamind.avi','../../../Perch/qa/petclaw-motion/hakko1.mp4']
def ff(args,data=None):
    return sp.check_output(['ffmpeg','-nostdin','-v','error','-threads','2',*args],input=data,timeout=60)
def raw(x):
    return ['-f','rawvideo','-pix_fmt','gray','-s',f'{x.shape[2]}x{x.shape[1]}','-r','24','-i','-']
def movie(i):
    # temporal sequences, native 224px centre crops, no resampling
    n=48 if i<2 else 16
    a=ff(['-i',files[i],'-an','-vf','trim=start_frame=16,crop=224:224,format=gray','-frames:v',str(n),'-f','rawvideo','-'])
    return np.frombuffer(a,'u1').reshape(n,224,224).copy()
def codec(y,c,q):
    # replicate luma in Y plane, use lossless range conversion control
    opts=['-crf',str(q)]+(['-b:v','0','-deadline','realtime','-cpu-used','4'] if c=='libvpx-vp9' else ['-preset','fast'])
    b=ff(raw(y)+['-c:v',c,'-pix_fmt','yuv420p','-threads','2',*opts,'-f','matroska','-'],y.tobytes())
    a=ff(['-i','-','-pix_fmt','gray','-f','rawvideo','-'],b)
    return np.frombuffer(a,'u1').reshape(y.shape)
def prepare():
    for i,file in enumerate(files):
        y=movie(i)
        d={'y':y}
        for j,s in enumerate([10,22] if i<3 else [12,20]):
            d['noise'+str(j)]=np.clip(np.rint(y+rng.normal(0,s,y.shape)),0,255).astype('u1')
        for j,(c,q) in enumerate([('libx264',30),('libx264',39)] if i<3 else [('libx264',35),('libvpx-vp9',42)]):
            d['codec'+str(j)]=codec(y,c,q)
        np.savez(f'clip{i}.npz',**d)
        print(i,Path(file).name,hashlib.sha256(y.tobytes()).hexdigest(),np.std(y),flush=True)
def model():
    return nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,4,3,padding=1)).to(memory_format=t.channels_last)
def pack(x):
    return F.pixel_unshuffle((x.float()[:,None]-128)/128,2).contiguous(memory_format=t.channels_last)
def load(i,kind,j):
    with np.load(f'clip{i}.npz') as d:return d[kind+str(j)],d['y']
def train(kind):
    net=model()
    xs,ys=zip(*(load(i,kind,j) for i in (0,1) for j in (0,1)))
    x,y=[t.from_numpy(np.concatenate(a)) for a in [xs,ys]]
    opt=t.optim.Adam(net.parameters(),lr=.002)
    for step in range(1400):
        if step==1100:opt.param_groups[0]['lr']=.0005
        ii=t.randint(len(x),(12,1,1))
        a,b=[t.randint(0,184,(12,1,1)) + t.arange(40).reshape(shape) for shape in [(1,40,1),(1,1,40)]]
        dim=[d for d in [1,2] if rng.random()<.5]
        xx,yy=[pack(u[ii,a,b].flip(dim)) for u in (x,y)]
        e=(net(xx)+xx-yy)[:,:,4:-4,4:-4]
        loss=e.square().mean()
        opt.zero_grad();loss.backward();opt.step()
    t.save(net.state_dict(),kind+'.pt')
    print(kind,'trained',loss.item(),flush=True)
if __name__=='__main__':
    prepare()
    for kind in ['noise','codec']:train(kind)
