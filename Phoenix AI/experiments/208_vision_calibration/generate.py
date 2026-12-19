from pathlib import Path
s=Path('../207_phoenix_core/chains.py').read_text().replace('2048','65536').replace('vision207','vision208').replace("+(here/'weights.h').read_bytes()","")
s=s[:s.index('    def run(')]+"""    def run(src,dst,buf,state,fn):
        for tick in range_(64):
            a=src.acquire(1)
            b=dst.acquire(1)
            for i in range_(1024):
                buf[i]=a[i]
                b[i]=a[i]
            src.release(1)
            fn(buf,state,number)
            for i in range_(64):b[768+slot*64+i]=buf[i]
            dst.release(1)
"""+s[s.index('    return run'):]
s=s.replace('packet,np.int32','packet,packet,np.int32').replace('Buffer(packet),fn','Buffer(packet),Buffer(packet),fn').replace('12288','6144')
Path('chains.py').write_text(s)
