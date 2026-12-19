from train import *
def classical(x,mode):
    if mode=='identity':return x
    if mode.startswith('deblock'):
        a=ff(raw(x)+['-vf',mode,'-pix_fmt','gray','-f','rawvideo','-'],x.tobytes())
        return np.frombuffer(a,'u1').reshape(x.shape)
    if mode.startswith('gauss'):
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(x.astype('f'),(0,float(mode[5:]),float(mode[5:])))
    if mode.startswith('bilateral'):
        a=ff(raw(x)+['-vf',mode,'-pix_fmt','gray','-f','rawvideo','-'],x.tobytes())
        return np.frombuffer(a,'u1').reshape(x.shape)
    # 5x5 patches, 11x11 nonlocal search
    h=float(mode[3:])
    p=np.pad(x.astype('f'),((0,0),(5,5),(5,5)),mode='reflect')
    y=np.zeros_like(x,dtype='f');z=y.copy()
    for i in range(11):
        for j in range(11):
            v=p[:,i:i+224,j:j+224]
            w=np.exp(-box((v-x)**2,(1,5,5))/(h*h))
            y+=v*w;z+=w
    return y/z
def metrics(im,y):
    im=np.clip(np.rint(im),0,255).astype('f');y=y.astype('f')
    err=im-y
    smooth=lambda x:box(x,(1,7,7))
    a,b=smooth(im),smooth(y)
    ss=((2*a*b+6.5025)*(2*(smooth(im*y)-a*b)+58.5225))/((a*a+b*b+6.5025)*(smooth(im**2)+smooth(y**2)-a*a-b*b+58.5225))
    ar=[]
    for axis in (1,2):
        g=np.diff(y,axis=axis)
        ar.append(np.mean(np.diff(err,axis=axis)[abs(g)>=12]**2))
    mask=box(abs(np.diff(y,axis=0)),(1,5,5))<=2
    return np.array([np.mean(err**2),ss.mean(),np.mean(ar),np.mean(np.abs(np.diff(err,axis=0)[mask]))],dtype=float)
@t.no_grad()
def review(kind):
    net=model();net.load_state_dict(t.load(kind+'.pt',weights_only=True));net.eval()
    a=pack(t.from_numpy(np.concatenate([load(2,kind,j)[0] for j in (0,1)])))
    params={};s=1/128
    for i in range(4):
        layer=net[2*i]
        w=layer.weight
        ws=w.abs().amax((1,2,3)).clamp(min=1.e-8)/127
        a=layer(a)
        if i<3:a=a.relu()
        so=float(a.abs().max()/127) if i<3 else 1/128
        params['w'+str(i)]=(w/ws[:,None,None,None]).round().numpy().astype('i1')
        params['b'+str(i)]=(layer.bias/(s*ws)).round().numpy().astype('i4')
        params['mul'+str(i)]=(s*ws/so).numpy()
        s=so
    np.savez(kind+'-int8.npz',**params)
    def infer(x):
        f=pack(t.from_numpy(x.copy()))
        fp=F.pixel_shuffle(net(f),2)[:,0].numpy()*128+x
        q=f*128
        for i in range(4):
            w,b,m=[t.tensor(params[k+str(i)],dtype=t.float32) for k in ('w','b','mul')]
            q=(F.conv2d(q,w,b,padding=1)*m[None,:,None,None]).round().clamp(0 if i<3 else -128,127)
        return fp,F.pixel_shuffle(q,2)[:,0].numpy()+x
    opts=['identity','gauss0.6','gauss1.0','bilateral=sigmaS=2:sigmaR=0.06','bilateral=sigmaS=2:sigmaR=0.13']
    opts+=['nlm12','nlm20','nlm28'] if kind=='noise' else ['deblock=filter='+f+':block='+str(v) for f in ('weak','strong') for v in (4,8,16)]
    def validate(mode):
        return float(np.mean([metrics(classical(x,mode),y)[0] for x,y in [load(2,kind,j) for j in (0,1)]]))
    val={k:validate(k) for k in opts}
    chosen=min(val,key=val.get)
    print(kind,chosen,flush=True)
    rows=[]
    for i in [3,4,5]:
        for j in [0,1]:
            x,y=load(i,kind,j)
            fp,qi=infer(x)
            control=classical(x,chosen)
            rows.append([metrics(o,y) for o in (x,control,fp,qi)])
            from PIL import Image
            Image.fromarray(np.clip(np.rint(np.hstack([o[8] for o in (y,x,control,qi)])),0,255).astype('u1')).save(f'{kind}-{i}-{j}.png')
    r=np.array(rows)
    assert np.isfinite(r).all()
    ref,ctrl,flt,q=r.mean(0)
    best=min(ref[0],ctrl[0])
    checks=dict(gain=1-q[0]/best,ssim_delta=q[1]-ctrl[1],edge_change=q[2]/ctrl[2]-1,flicker_change=q[3]/ctrl[3]-1,quant_error=q[0]/flt[0]-1)
    passed=bool(checks['gain']>=.10 and checks['ssim_delta']>=0 and max(checks['edge_change'],checks['flicker_change'])<=.05 and checks['quant_error']<=.02)
    Path(kind+'.json').write_text(json.dumps(dict(validation=val,control=chosen,rows=r.tolist(),means=r.mean(0).tolist(),checks=checks,passed=passed),indent=2))
    print(kind,passed,{k:round(v,5) for k,v in checks.items()},flush=True)
if __name__=='__main__':
    for k in ('noise','codec'):review(k)
