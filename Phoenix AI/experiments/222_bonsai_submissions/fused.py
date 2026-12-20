"""Experiment 222. Same model, weight layout and auxiliary arithmetic as 221."""
from pathlib import Path
from time import perf_counter
from combined import Combined,root as prior,nd,np,baseline,commands
from schedule import ROWS

root=Path(__file__).resolve().parent

class Fused(Combined):
    def prepare_groups(self):
        super().prepare_groups()
        # Bind the same vector and 1/2/4-block commands to the new device image.
        self.original=self.gemv,self.batched
        program=nd.Program(root/f'fused{self.k}.xclbin',baseline/f'ternary{self.k}.bin')
        self.shared=program,{g:program.entry(commands/f'ternary{self.k}-{g}.bin') for g in (2,4)}
        self.elementwise=program.entry(prior/f'combined{self.k}.bin')
        self.whole=program.entry(root/f'fused{self.k}.bin')
        self.header=nd.Buffer(9*self.rw,np.uint16)
        self.header.array.fill(0)
        self.header.array[-1]=1
        self.header.to_device()
        self.chunks=(8192+self.rw-1)//self.rw
        self.payload=nd.Buffer(16*self.chunks*self.rw,np.uint16)
        self.result=nd.Buffer(16*1024,np.float32)
        self.local=np.zeros((16,self.chunks*self.rw//2),'f')
        self.pending_norm=self.pending_rotation=None
        rows=ROWS[self.k]
        if rows>self.scores.count:
            self.large=nd.Buffer(rows*self.rw,np.uint16)
            self.scores=nd.Buffer(rows,np.float32)

    def project(self,w,x):
        rows=ROWS[self.k]
        if not self.combined or len(w)!=rows or w.dtype!=np.uint16:
            return super().project(w,x)
        start=perf_counter()
        assert x.dtype==np.uint16 and len(x)<=self.k and len(x)*17==w.shape[1]*128
        self.x.array[:len(x)]=x
        self.x.array[len(x):self.k]=0
        self.x.array[-1]=2
        try:
            self.x.to_device()
            cached=self.bank.get(w.ctypes.data) if self.use_bank and len(x)==self.k else None
            if cached is None:
                weights=self.large
                view=weights.array[:rows*self.rw].reshape(rows,self.rw)
                view[:,:w.shape[1]]=w
                view[:,w.shape[1]:]=0
                weights.to_device(0,rows*self.rw)
            else:
                weights=cached.parent
                assert w.ctypes.data==weights.array.ctypes.data and weights.count==rows*self.rw
                self.calls['resident']+=rows//2048
            self.whole(weights,self.x,self.scores)
            self.calls['whole']+=1
            return self.scores.from_device(0,rows).copy()
        finally:
            # The next standard projection uploads its own activation header.
            self.x.array[-1]=0
            self.timings['matrix']+=perf_counter()-start

    def _dispatch(self,op,lanes):
        y=super()._dispatch(op,lanes)
        if op==4:self.partials=y[:,640].copy()
        return y

    def residual(self,x,w,packed):
        y=super().residual(x,w,packed)
        # Only the exact next immutable residual can consume these sums.
        if self.combined:self.pending_norm=(y,self.partials)
        return y

    def norm(self,x,gamma):
        if not self.combined:return super().norm(x,gamma)
        prior_sums,self.pending_norm=self.pending_norm,None
        n=self.k//8
        if prior_sums is not None and prior_sums[0] is x:
            sums=prior_sums[1]
        else:
            self.data[:,:n]=x.reshape(8,n)
            sums=self.run(2,n)[:,0].copy()
        start=perf_counter()
        block=min(1024,self.block)
        lanes=self.k//block
        assert lanes<=8 and block*lanes==self.k
        # First eight lanes return BF16 without rotation for the recurrent gates.
        # The remaining lanes normalize and immediately rotate complete blocks.
        raw=self.local[:8]
        scale=np.float32(1/self.k).view('i4')
        raw[:,:3].view('i4')[:]=(3,n,scale)
        raw[:,16:16+n]=x.reshape(8,n)
        raw[:,656:656+n]=gamma.reshape(8,n)
        raw[:,1296:1304]=sums
        dst=self.local[8:8+lanes]
        dst[:,:3].view('i4')[:]=(15,block,scale)
        dst[:,3]=1/np.sqrt(block)
        dst[:,4].view('i4')[:]=int(self.block==block)
        for i,value in enumerate((x,gamma,self.signs[self.k])):
            dst[:,16+1024*i:16+1024*i+block]=value.reshape(lanes,block)
        dst[:,3088:3096]=sums
        result=self._dispatch(15,8+lanes)
        normal=result[:8].view('u2')[:,:n].flatten()
        if block==self.block:
            rotated=result[8:].view('u2')[:,:block].flatten()
        else:
            rotated=result[8:,:block].flatten()
        self.pending_rotation=(normal,rotated)
        self.timings['vector']+=perf_counter()-start
        return normal

    def rotate(self,x,inverse=False):
        pending,self.pending_rotation=self.pending_rotation,None
        if not inverse and pending is not None and pending[0] is x:
            y=pending[1]
            if self.block<=1024:return y
            # Same second butterfly as 219 for 4096-wide blocks.
            assert self.k==self.block==4096
            self.data[:,:512]=y.reshape(4,1024).T.reshape(8,512)
            self.control[:,3]=0.5
            self.control.view('i4')[:,4]=4
            return self.run(14,512,4).view('u2')[:,:512].reshape(1024,4).T.flatten()
        return super().rotate(x,inverse)
