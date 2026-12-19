labels=Path('labels.txt').read_text().splitlines()
for case in ['dog','bus','zidane','goldfish','tabby','African_elephant','banana']:
 path=Path(case+'.jpg') if case in ('dog','bus','zidane') else next(Path('.').glob('*_'+case+'.JPEG'))
 im=Image.open(path).convert('RGB')
 np.save('mobile-'+case,(np.asarray(ImageOps.fit(im,(128,128))).astype('i2')-128).astype('i1'))
 np.save('yolo-'+case,q(np.asarray(ImageOps.pad(im,(640,640),color=(114,114,114)))*(64/255)))
np.savez('maps.npz',**{str(x):q(ident.astype(float)*x) for x in (.5,2.)},
         yolo=np.rint(2**20*np.exp(-np.arange(256)*.125)).astype('i4'),
         mobile=np.rint(2**20*np.exp(-np.arange(256)*.13083283603191376)).astype('i4'),
         sigmoid=np.rint(255/(1+np.exp(-ident.astype(float)*.125))).astype('u1'))
