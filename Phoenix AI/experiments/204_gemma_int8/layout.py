def install(x,one,fast):
    raw=x.parts
    def parts(i):
        a,b,c,d,f,*rest=raw(i)
        n=x.head_size(i)*(5 if x.owner(i)==i else 4)//4
        return (2048+512*((n+511)//512)+n*768,b,c//2+512,3072+(d-3072)//2+x.width(i)//4,f//2+512,*rest)
    if fast:x.parts=parts
    if one:
        x.WEIGHTS=[(0,0)]
        x.W_LEN=(8*sum(x.parts(0)),512,512)
    else:x.WEIGHTS,x.W_LEN=x.weight_layout()
    return raw
