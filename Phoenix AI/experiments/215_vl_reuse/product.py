"""Experiment 215. Reuse each weight stripe across 64 patch rows."""
import numpy as np
from ml_dtypes import bfloat16 as bf

class Product:
    def mat(self,a,b,bias=None):
        old=a.shape
        if a.ndim==2:a,b=a[None],b[None]
        g,m,k=a.shape
        n=b.shape[-1]
        assert b.shape==(g,k,n) and m%64==n%32==k%16==0
        depth=k//16
        steps=depth+4
        per=self.p.shape[1]//steps
        assert per>0
        aa=a.reshape(g,m//64,16,4,depth,2,8).transpose(0,1,4,2,5,3,6).reshape(g,m//64,depth,1024)
        bb=b.reshape(g,depth,2,8,n//32,8,4).transpose(0,4,1,2,5,3,6).reshape(g,n//32,depth,512)
        count=g*(m//64)*(n//32)
        span=self.n*per
        self.p[:,:,:4]=0
        pk=self.p[:,:per*steps].reshape(self.n,per,steps,1024)
        assert np.shares_memory(pk,self.p)
        pk[:,:,:depth,0]=1
        pk[:,:,0,1]=1
        pk[:,:,depth:,0]=8
        pk[:,:,depth:,2]=np.arange(4)
        payload=pk.view(bf)
        offsets=payload[:,:,depth:,16:144].reshape(self.n,per,4,8,4,4)
        assert np.shares_memory(offsets,self.p)
        if bias is None:offsets.fill(0)
        else:bias=bias.reshape(n//32,8,4)
        result=np.empty((count,4,4,8,4,4),dtype=bf)
        indices=np.arange(count+span)
        for i in range(0,count,span):
            idx=indices[i:i+span].reshape(self.n,per)%count
            h=idx//((m//64)*(n//32))
            r=idx//(n//32)%(m//64)
            c=idx%(n//32)
            payload[:,:,:depth,16:1040]=aa[h,r]
            payload[:,:,:depth,1040:1552]=bb[h,c]
            if bias is not None:offsets[:]=bias[c][:,:,None,:,None,:]
            valid=min(span,count-i)
            if valid<span:pk[np.arange(span).reshape(self.n,per)>=valid,:,0]=0
            raw=self.execute()[:,:per*steps].reshape(self.n,per,steps,4,128)[:,:,depth:]
            # Output order is drain, tile, column micro-block, row, column.
            result[i:i+valid]=raw.reshape(span,4,4,8,4,4)[:valid]
        return result.reshape(g,m//64,n//32,4,4,8,4,4).transpose(0,1,4,3,6,2,5,7).reshape(*old[:-1],n)
