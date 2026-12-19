from pathlib import Path
h=Path(__file__).resolve().parent
src=(h.parent/'161_pipeline/test.py').read_text()
src=src.replace("    args=(*m.weights,m.io,m.kv,append)", """    from pack import convert
    packed,memory=convert(m,x,nd)
    outputs=[]
    inputs=[]
    for seq in sequences:
        for token in seq[6:]:
            inputs.append(m.table[token].astype(np.float32))""")
src=src.replace("nd.Program(h/'twenty.xclbin',h/'head.bin')","nd.Program(h/'layer.xclbin',h/'layer.bin')")
src=src.replace("        if name=='161':assert 'Columns: [0, 1, 2, 3, 4]' in log","""        assert 'Columns: [1, 2, 3, 4]' in log
        args=(m.weights[0] if name=='159' else packed,m.weights[1],m.io,m.kv,append)
        samples=[]""")
src=src.replace('                hashes.append','''                if pos>=6:
                    samples.append(np.concatenate([buf[a:a+n].astype(np.float32) for a,n in slices]))
                hashes.append''')
src=src.replace('        result=dict(engine','''        outputs.append(np.stack(samples))
        assert np.isfinite(outputs[-1]).all()
        result=dict(engine''')
src=src[:src.index("        if data[0]['hashes']")]+"""    assert data[0]['hashes']==data[3]['hashes'] and data[1]['hashes']==data[2]['hashes']
    summary={'memory':memory}
"""+src[src.index("    for name in ('159','161')"):]
src=src.replace("    summary['exact_per_pass']=len(data[0]['hashes'])","""    def metrics(a,b):
        norm=lambda v:np.linalg.norm(v,axis=1)
        cos=np.sum(a*b,axis=1)/(norm(a)*norm(b))
        return dict(mean_cos=float(cos.mean()),min_cos=float(cos.min()),relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(a)),same_values=float((a==b).mean()),max_abs=float(np.max(abs(a-b))))
    quality={}
    offset=0
    for label,n in zip(['conv','out','gated','down','final','state'],[256,256,960,256,256,1536]):
        a,b=[q[:,offset:offset+8*n] for q in outputs[:2]]
        quality[label]=metrics(a,b)
        if label=='final':
            quality['change']=metrics(a-inputs,b-inputs)
            np.savez(folder/'outputs.npz',native=a,int8=b)
        offset+=n*8
    assert offset==outputs[0].shape[1]
    (folder/'quality.json').write_text(json.dumps(quality,indent=2))
    summary.update(final=quality['final'],repeatable=True,under_target=bool(summary['161']['median_ms']<2.3))""")
exec(compile(src.replace('161','162'),__file__,'exec'))
