from ternary import Ternary, tensor, np, deque

class Model:
    def __init__(self,path,m,t,base,d):
        self.d=d
        self.depth=m["qwen35.block_count"]
        self.weights={}
        for name,desc in t.items():
            self.weights[name]=d.load(path,base,desc)
        self.weights.setdefault('output.weight',self.weights['token_embd.weight'])
        self.reset()

    def reset(self):
        d=self.d
        self.layers=[]
        self.position=0
        for i in range(self.depth):
            prefix=f'blk.{i}.'
            w={n[len(prefix):]:v for n,v in self.weights.items() if n.startswith(prefix)}
            cache=[] if i%4==3 else (deque(np.zeros((3,4096+d.v*128),'f'),maxlen=3),np.zeros((48,128,128),'f'))
            self.layers.append((w,cache))
    def step(self,token,predict):
        d=self.d
        h=d.rotate(d.embed(self.weights['token_embd.weight'][token]),True)
        for index,(w,cache) in enumerate(self.layers):
            x=d.norm(h,w['attn_norm.weight'])
            rotated=d.rotate(x)
            def project(name):
                key=name+'.weight'
                return d.project(w[key],rotated if f'blk.{index}.{key}' in d.rotated else x)
            def residual(key,values):
                assert f'blk.{index}.{key}' in d.rotated
                return d.residual(h,w[key],d.rotate(values))
            if index%4==3:
                q=project('attn_q').reshape(-1,2,256)
                key=project('attn_k').reshape(-1,256)
                value=project('attn_v').reshape(-1,256)
                query=d.rotary(q[:,0],w['attn_q_norm.weight'],self.position)
                key=d.rotary(key,w['attn_k_norm.weight'],self.position)
                cache.append(np.concatenate((key,value),axis=1))
                z=d.attend(query,q[:,1],cache)
                h=residual('attn_output.weight',z)
            else:
                history,state=cache
                qkv=project('attn_qkv')
                z=project('attn_gate')
                alpha,beta=project('ssm_alpha'),project('ssm_beta')
                mixed=d.convolve(history,qkv,w['ssm_conv1d.weight'])
                y=d.delta(state,mixed,alpha,beta,w['ssm_dt.bias'],w['ssm_a'],z,w['ssm_norm.weight'])
                if d.grouped:
                    # Only the output weights expect adjacent repeats of each key head.
                    y=y.reshape(-1,16,128).transpose(1,0,2).flatten()
                h=residual('ssm_out.weight',y)
            x=d.norm(h,w['post_attention_norm.weight'])
            rotated=d.rotate(x)
            h=residual('ffn_down.weight',d.feed(project('ffn_gate'),project('ffn_up')))
        self.position+=1
        if predict:
            x=d.norm(h,self.weights['output_norm.weight'])
            if 'output.weight' in d.rotated:x=d.rotate(x)
            return d.select(d.project(self.weights['output.weight'],x))
