# Executed inside token_design. Only causal state updates are serial.
        def batch_input(stage,count,first,n):
            return TensorAccessPattern((IO_LEN,),lane174(stage,0)+first*(2*OBJ if stage==3 else OBJ),
                     [1,n,CORES,count],[0,2*OBJ if stage==3 else OBJ,8*OBJ,1])

        def layer(index,weights,io,kv,append,prods,conss,n):
            kind=KINDS[index]
            bank,base=LAYERS[index]
            parts=segments(kind)
            core_len=sum(parts)
            conv_index=KINDS[:index].count(CONV)
            att_index=index-conv_index
            def weight(k,off,length):
                prods[k].fill(weights[bank],tap=_linear(W_LEN[bank],base+k*core_len+off,length),group=g)
            def command(k,stage,pos=0):
                prods[k].fill(io,tap=_linear(IO_LEN,cmd177(stage,n,kind,pos),OBJ),group=g)

            g=TaskGroup()
            for k in range(LANES):
                command(k,1)
                weight(k,0,4*OBJ)
                src=batch_input(5,SLICE,0,n) if index else TensorAccessPattern(
                    (IO_LEN,),header174(0)+OBJ,[1,1,n,HIDDEN],[0,0,HIDDEN+OBJ,1])
                prods[k].fill(io,tap=src,group=g)
                weight(k,5*OBJ,(1538 if kind==CONV else 1058)*OBJ)
                conss[k].drain(io,tap=_linear(IO_LEN,slot(1,k),OBJ),group=g,wait=True)
            g.finish()

            for pos in range(n):
                g=TaskGroup()
                for k in range(LANES):
                    command(k,6,pos)
                    conss[k].drain(io,tap=_linear(IO_LEN,lane174(1,k)+pos*OBJ,OBJ),group=g,wait=True)
                    if kind==CONV:
                        weight(k,parts[0]-4*OBJ,4*OBJ)
                        region=conv_state(conv_index,k)-STATE_BASE
                        prods[k].fill(io,tap=_linear(IO_LEN,state174(pos)+region,STATE_LEN),group=g)
                        conss[k].drain(io,tap=_linear(IO_LEN,state174(0 if pos+1==n else pos+1)+region,STATE_LEN),group=g,wait=True)
                    else:
                        weight(k,4*OBJ,OBJ)
                        region=(att_index*CORES+k)*KV_STRIDE
                        prods[k].fill(io,tap=_linear(IO_LEN,header174(pos),OBJ),group=g)
                        prods[k].fill(kv,tap=_linear(KV_LEN,region,capacity*KV_WORDS),group=g)
                        conss[k].drain(append,tap=_linear(APPEND_LEN,region+pos*KV_WORDS,OBJ),group=g,wait=True)
                g.finish()

            off=parts[0]
            for stage in range(2,6):
                g=TaskGroup()
                size=parts[stage-1]
                gamma=8*OBJ if stage==3 else 0
                for k in range(LANES):
                    command(k,stage)
                    if gamma: weight(k,off,gamma)
                    prods[k].fill(io,tap=batch_input(stage-1,FFN_ROWS if stage==4 else SLICE,0,n),group=g)
                    weight(k,off+gamma,size-gamma)
                    dest=_linear(IO_LEN,lane174(stage,k),n*OBJ*(2 if stage==3 else 1))
                    conss[k].drain(io,tap=dest,group=g,wait=True)
                g.finish()
                off+=size

        def head(w,io,prods,conss,n):
            g=TaskGroup()
            for k in range(LANES):
                prods[k].fill(io,tap=_linear(IO_LEN,cmd177(7,n,3),OBJ),group=g)
                prods[k].fill(w,tap=_linear(W_LEN[0],TABLE_LEN+k*(HIDDEN+OBJ),HIDDEN+OBJ),group=g)
                prods[k].fill(io,tap=_linear(IO_LEN,header174(0),OBJ),group=g)
                prods[k].fill(io,tap=batch_input(5,SLICE,0,n),group=g)
                prods[k].fill(w,tap=_linear(W_LEN[0],k*HEAD_LEN,HEAD_LEN),group=g)
                conss[k].drain(io,tap=_linear(IO_LEN,slot(6,k),OBJ),group=g,wait=True)
            g.finish()
            g=TaskGroup()
            prods[0].fill(io,tap=_linear(IO_LEN,cmd177(8,n,3),OBJ),group=g)
            prods[0].fill(io,tap=_gather(6,64),group=g)
            conss[0].drain(io,tap=_linear(IO_LEN,slot(7,0),OBJ),group=g,wait=True)
            g.finish()

        def sequence(w0,w1,io,kv,append,prods,conss):
            for n in (1,2,3,4):
                for index in range(len(KINDS)):
                    layer(index,(w0,w1),io,kv,append,prods,conss,n)
                head(w0,io,prods,conss,n)
