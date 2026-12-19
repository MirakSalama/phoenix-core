
from aie.iron import ObjectFifo
FLAGS=["-Oz","-mllvm","-enable-pipeliner=false","-fno-unroll-loops"]
def _core(inp,out,mem,acc,table,ctl,dummy,run):
    for _ in range_(6):
        cmd=inp.acquire(1)
        run(cmd,mem,acc,table,ctl,2,0)
        inp.release(1)
        for i in range_(ctl[0]):
            o=inp.acquire(1)
            run(o,mem,acc,table,ctl,0,i)
            inp.release(1)
        for i in range_(ctl[1]):
            o=out.acquire(1)
            run(o,mem,acc,table,ctl,1,i)
            out.release(1)

def relay(inp,out,mem,acc,table,ctl,dummy,run,previous,combine):
    for _ in range_(6):
        cmd=inp.acquire(1)
        run(cmd,mem,acc,table,ctl,2,0)
        inp.release(1)
        for i in range_(ctl[0]):
            o=inp.acquire(1)
            run(o,mem,acc,table,ctl,0,i)
            inp.release(1)
        for i in range_(ctl[1]):
            p=previous.acquire(1)
            o=out.acquire(1)
            run(o,mem,acc,table,ctl,1,i)
            combine(o,p,ctl,i)
            out.release(1)
            previous.release(1)

LANES=6
SHIFT=1
def token_design(capacity, with_head):
    kernel_version = hashlib.sha256(KERNEL.read_bytes() + (KDIR / "x8_math.h").read_bytes()).hexdigest()[:12]
    tag = f"lfm3x8_{capacity}_{int(with_head)}_{kernel_version}"

    @iron.jit(tag=tag)
    def token(w0: In, w1: In, io: Out, kv: In, append: Out, *, tag: CompileTime[str]):
        run = ExternalFunction("x8_lfm3_do", source_file=str(KERNEL),
            arg_types=[OBJ_T, MEM_T, ACC_T, TAB_T, CTL_T, np.int32, np.int32],
            include_dirs=[aie_config.cxx_header_path(), str(KDIR)], compile_flags=FLAGS)

        relay_op=ExternalFunction("relay_do",source_file=str(KDIR/"relay.cc"),arg_types=[OBJ_T,MEM_T,ACC_T,TAB_T,CTL_T,np.int32,np.int32],include_dirs=[aie_config.cxx_header_path(),str(KDIR)],compile_flags=FLAGS)
        merge=ExternalFunction("combine",source_file=str(KDIR/"merge.cc"),arg_types=[OBJ_T,OBJ_T,CTL_T,np.int32],include_dirs=[aie_config.cxx_header_path(),str(KDIR)],compile_flags=FLAGS)
        ins=[ObjectFifo(OBJ_T,name=f"l3_in{k}",depth=2) for k in range(LANES)]
        outs=[ObjectFifo(OBJ_T,name=f"l3_out{k}",depth=2) for k in range(LANES)]
        workers=[]
        for k in range(LANES):
            col=SHIFT+k//2
            y=2+2*(k%2)
            places=[(col,y),(col,y+1)]
            if SHIFT and k<2:
                places=[(k,r) for r in range(2,6)]
            fan=ins[k].cons().forward(tile=Tile(col,1),depth=2,name=f"fan{k}")
            prev=None
            for rank in reversed(range(len(places))):
                dest=outs[k] if rank==0 else ObjectFifo(OBJ_T,name=f"link{k}_{rank}",depth=2)
                control=_control(k)
                control[11:14]=[rank,len(places)-1,len(places).bit_length()-1]
                args=[fan.cons(),dest.prod(),Buffer(MEM_T),Buffer(ACC_T),Buffer(TAB_T,initial_value=silu_table()),Buffer(CTL_T,initial_value=control),Buffer(OBJ_T),run if prev is None else relay_op]
                if prev is not None:
                    args.extend([prev.cons(),merge])
                workers.append(Worker(_core if prev is None else relay,args,tile=Tile(*places[rank]),dynamic_objfifo_lowering=True,stack_size=2048))
                prev=dest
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

        rt = Runtime(sequence, [_bf16_array(W_LEN[0]), _bf16_array(W_LEN[1]),
            _bf16_array(IO_LEN), _bf16_array(KV_LEN), _bf16_array(APPEND_LEN),
            [ins[k].prod(tile=Tile(SHIFT+k//2, 0)) for k in range(LANES)],
            [(outs[k].cons().forward(tile=Tile(1,1),depth=2,name='saved').cons(tile=Tile(1,0))
              if SHIFT and k==0 else outs[k].cons(tile=Tile(SHIFT+k//2, 0))) for k in range(LANES)]])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return token
