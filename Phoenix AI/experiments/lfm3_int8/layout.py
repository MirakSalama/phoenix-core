# Counts in 512-word packets. First projection padded to 528 attention rows.
HEAD_LEN=32032*512
def segments(kind):
    return tuple(n*512 for n in ((1547 if kind==0 else 1063),513,3852,1921,4))
def layout(kinds):
    sizes=[8*(HEAD_LEN+2560),0]
    layers=[]
    for i,kind in enumerate(kinds):
        bank=int(i>=10)
        layers.append((bank,sizes[bank]))
        sizes[bank]+=8*sum(segments(kind))
    return layers,tuple(sizes)
