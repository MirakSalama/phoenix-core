"""Extract a fixed held-out batch from 206's saved side-by-side result. No inference."""
from PIL import Image
import numpy as np
y,x,_,ref=np.hsplit(np.asarray(Image.open('../206_restoration/noise-3-0.png')),4)
def pack(a):
 return a.reshape(len(a)//2,2,-1,2).transpose(1,3,0,2).reshape(4,len(a)//2,-1)
rng=np.random.default_rng(207)
coords=rng.choice(12*12,80,replace=False)
def patches(a,n):
 return np.stack([pack(a[8-n+16*(i//12):24+n+16*(i//12),8-n+16*(i%12):24+n+16*(i%12)]) for i in coords])
np.savez('patches.npz',inputs=(patches(x,8).astype('i2')-128).astype('i1'),clean=patches(y,0),noisy=patches(x,0),expected=patches(ref,0))
