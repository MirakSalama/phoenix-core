"""Only XRT runs arithmetic. Numpy views here packetize inputs and copy outputs."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import npu_direct as nd


def program(path):
    return nd.Program(path.with_suffix(".xclbin"), path.with_suffix(".bin"))


class Device:
    def __init__(self):
        nd.require_phoenix()
        self.calls = Counter()
        self.vector = program(HERE / "vector")
        self.attention = program(HERE / "attention")
        self.state = program(HERE / "state")
        self.gemv = program(HERE.parent / "034_bonsai_q1_kernel/kernel/paired-programs/bonsai-q1-3072x5120")
        self.src = nd.Buffer(8*4096, np.float32)
        self.dst = nd.Buffer(8*1280, np.float32)
        self.control = self.src.array.reshape(8,4096)[:,:16]
        self.data = self.src.array.reshape(8,4096)[:,16:]
        self.state_in = nd.Buffer(48*132*128, np.float32)
        self.state_out = nd.Buffer(48*129*128, np.float32)
        self.w = nd.Buffer(3072*360, np.uint16)
        self.x = nd.Buffer(5400, np.uint16)
        self.y = nd.Buffer(3072, np.float32)

    def run(self, op, count=0, flag=0):
        self.control.view(np.int32)[:,:3] = (op,count,flag)
        self.src.to_device()
        kernel = self.attention if op in (10,11) else self.vector
        kernel(self.src,self.dst)
        self.calls[f"op{op}"] += 1
        self.dst.from_device()
        return self.dst.array.reshape(8,1280)

    def embed(self, row):
        self.data.view(np.uint16)[:,:45] = row.reshape(8,45)
        return self.run(1)[:,:640].flatten()

    def norm(self, x, gamma):
        self.data[:,:640] = x.reshape(8,640)
        self.data[:,640:1280] = gamma.reshape(8,640)
        self.data[:,1280:1288] = self.run(2)[:,0]
        return self.run(3).view(np.uint16)[:,:640].flatten()

    def project(self, w, x):
        # Pad only the tail of each 3072-row tile. No unpacking on the host.
        assert x.dtype == w.dtype == np.uint16 and len(x) <= 5120
        assert w.shape[1] == len(x)//128*9
        self.x.write(x)
        if len(x) < 5120:
            self.x.array[len(x):] = 0
            self.x.to_device()
        weights = self.w.array.reshape(3072,360)
        out = np.empty(len(w),np.float32)
        if w.shape[1] != 360:
            weights.fill(0)
        for start in range(0,len(w),3072):
            chunk = w[start:start+3072]
            weights[:len(chunk),:w.shape[1]] = chunk
            self.w.to_device()
            self.gemv(self.w,self.x,self.y)
            self.calls["gemv"] += 1
            self.y.from_device()
            out[start:start+len(chunk)] = self.y.array[:len(chunk)]
        return out

    def residual(self, x, w, packed):
        self.data[:,:640] = x.reshape(8,640)
        pieces = 0
        for i in range(0,len(packed),5120):
            result = self.project(w[:,i//128*9:(i+5120)//128*9],packed[i:i+5120])
            pieces += 1
            self.data[:,640*pieces:640*(pieces+1)] = result.reshape(8,640)
        assert pieces in (2,4)
        return self.run(4,pieces)[:,:640].flatten()

    def feed(self, gate, up):
        out = np.empty(17408,np.uint16)
        for i in (0,8704):
            self.data[:,:1088] = gate[i:i+8704].reshape(8,1088)
            self.data[:,1088:2176] = up[i:i+8704].reshape(8,1088)
            out[i:i+8704] = self.run(5,1088).view(np.uint16)[:,:1088].reshape(-1)
        return out

    def convolve(self, history, current, kernel):
        out = np.empty(10240,np.float32)
        for i in range(0,10240,2560):
            for j, values in enumerate((*history,current)):
                self.data[:,j*320:(j+1)*320] = values[i:i+2560].reshape(8,320)
            self.data[:,1280:2560] = kernel[i:i+2560].reshape(8,1280)
            out[i:i+2560] = self.run(6,320)[:,:320].reshape(-1)
        history.append(current)
        return out

    def delta(self, state, qkv, alpha, beta, dt, a, z, gamma):
        self.data[:,:512] = qkv[:4096].reshape(8,512)
        normalized = self.run(7)[:,:512].reshape(2,16,128).copy()
        for i, arr in enumerate((alpha,beta,dt,a)):
            self.data[:,6*i:6*(i+1)] = arr.reshape(8,6)
        params = self.run(8)[:,:12].reshape(48,2)
        packet = self.state_in.array.reshape(48,132,128)
        # The original GGUF orders value heads in three groups of 16.
        packet[:,:2].reshape(3,16,2,128)[:] = normalized.transpose(1,0,2)
        packet[:,2] = qkv[4096:].reshape(48,128)
        packet[:,3,:2] = params
        packet[:,4:] = state
        self.state_in.to_device()
        self.state(self.state_in,self.state_out)
        self.calls["state"] += 1
        self.state_out.from_device()
        result = self.state_out.array.reshape(48,129,128)
        state[:] = result[:,:128]
        self.data[:,:768] = result[:,128].reshape(8,768)
        self.data[:,768:1536] = z.reshape(8,768)
        self.data[:,1536:1664] = gamma
        return self.run(9).view(np.uint16)[:,:768].flatten()

    def rotary(self, heads, gamma, pos):
        n = 3 if len(heads)==24 else 1
        self.data[:len(heads)//n,:n*256] = heads.reshape(-1,n*256)
        self.data[:,768:1024] = gamma
        self.data[:,1024:1056] = FREQUENCIES
        self.control[:,2] = pos
        return self.run(10,n,self.control.view(np.int32)[0,2])[:,:n*256].reshape(-1,256)[:len(heads)].copy()

    def attend(self, query, gate, cache):
        packed = np.empty((24,256),np.uint16)
        for h in range(0,24,8):
            self.data[:,:256] = query[h:h+8]
            self.data[:,256:512] = gate[h:h+8]
            self.data[:,512:770] = 0
            self.data[:,768] = -1e30
            for start in range(0,len(cache),6):
                chunk = cache[start:start+6]
                final = start+len(chunk)==len(cache)
                for j, kv in enumerate(chunk):
                    self.data[:,784+512*j:784+512*(j+1)] = kv[HEADS[h:h+8]]
                result = self.run(11,len(chunk),int(final))
                if final:
                    packed[h:h+8] = result.view(np.uint16)[:,:256]
                else:
                    self.data[:,512:770] = result[:,:258]
        return packed.reshape(-1)

    def select(self, logits):
        # 248320 scores = 8 passes of 8 x 3880 scores. The final reduction
        # consumes the 64 winners and their global indices on the NPU.
        winners = np.empty((64,2),np.float32)
        for i in range(8):
            self.data[:,:3880] = logits[i*31040:(i+1)*31040].reshape(8,3880)
            self.control.view(np.int32)[:,3] = range(i*31040,(i+1)*31040,3880)
            winners[8*i:8*i+8] = self.run(12,3880)[:,:2]
        self.data[:,:64] = winners[:,0]
        self.data[:,64:128] = winners[:,1]
        return int(self.run(12,64,1)[0,1])


HEADS = np.repeat(np.arange(4),6)
# Fixed model constants, base 10,000,000, rotary width 64.
FREQUENCIES = np.array([10000000**(-i/32) for i in range(32)],dtype=np.float32)
