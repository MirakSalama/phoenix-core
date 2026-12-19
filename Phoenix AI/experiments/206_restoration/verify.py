from train import *
for k in ['noise','codec']:
 d=json.load(open(k+'.json'))
 r=np.array(d['rows'])
 np.testing.assert_allclose(r.mean(0),d['means'])
 assert not d['passed'] and (r[:,3,0]>r[:,1,0]).all()
 for i in range(3,6):
    for j in range(2):
        x,y=load(i,k,j)
        assert np.array_equal(y,movie(i)) if k=='noise' and j==0 else True
        assert np.array_equal(F.pixel_shuffle(pack(t.tensor(x)),2)[:,0].numpy()*128+128,x)
        assert np.isclose(np.mean((x.astype(float)-y)**2),r[(i-3)*2+j,0,0])
        if k=='codec':
            err=[np.mean((x[1:-1].astype(float)-y[l:l+14])**2) for l in range(3)]
            print(i,j,np.round(err,2))
 print(k,'int8 error reduction vs input %',round(100*(1-r[:,3,0].mean()/r[:,0,0].mean()),2))
