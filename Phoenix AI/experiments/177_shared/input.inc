// For each layer the first projection is computed for all rows together.
// Only attention / convolution takes a sequence of individual rows.
// Scratch [0,8192) holds residuals, [8192,12288) holds gamma or results,
// [12800,16896) holds packed activations or the causal tail. SCALE is
// scratch until the next projection, and RES survives the entire FFN.
[[gnu::noinline]] void input8(const bfloat16 *o,bfloat16 *m,float *s,int *ctl,int i){
  const int seg=ctl[SEG],n=ctl[WIDTH];
  // First matrix packet is a compile-time function of the operation
  // and width. The control packet carries this offset once per block.
  int part=i-ctl[BLOCKS];
  if(part>=0){
    if(seg==1){
#if !RELAY
      project(o,m,s,ctl,part,32);
#endif
    }else if((part&ctl[12])==ctl[11])
      project(o,m,s,ctl,part>>ctl[13],seg==4?120:32);
    return;
  }
  if(seg==6){
#if !RELAY
    if(i==0 && ctl[POS])copy(m+WORK+768*ctl[POS],m+WORK,768);
    if(ctl[MODE]==CONV){copy(o,m+ACT+i*OBJ,OBJ);return;}
    if(i==0){copy(o,m+HDR,OBJ);return;}
    if(i==1){
      copy(o,m+AUX,OBJ);
      ctl[PAST]=read_i32(o+256);
      prepare_attention(m,s,ctl[MODE]);
      return;
    }
    int first=(i-2)*2;
    int oldest=ctl[MODE]==SLIDING ? ctl[PAST]-(WINDOW-1) : 0;
    int skip=first<oldest?oldest-first:0;
    int left=ctl[PAST]-first;
    int count=(left<2?left:2)-skip;
    if(count>0)attend(o+skip*CACHE_WORDS,count,m+WORK,s);
#endif
    return;
  }
#if RELAY
  if(seg==8){if(!ctl[11])for(int j=0;j<n;j++)pick(o+4*j,m+WORK+2*j);return;}
  if(seg==5){
    if(!ctl[11])copy(o,m+(i<n*HOBJ?i*OBJ:WORK+(i-n*HOBJ)*OBJ),OBJ);
    return;
  }
  if(seg==7 && ctl[11])return;
#else
  if(seg>=5)return;
#endif
  int header=seg==1?4:seg==3?8:seg==7?6:0;
  if(i<header){
#if RELAY
    if(seg==7 && i>=4){
      if(i==4)ctl[BASE]=read_i32(o+504);
      else{
        ctl[BLOCKED_TOKEN]=read_i32(o+260)-1;
        for(int j=0;j<4;j++){s[2*j]=-3.4028235e38f;s[2*j+1]=0.f;}
      }
      return;
    }
#endif
    copy(o,m+WORK+i*OBJ,OBJ);
    return;
  }
  i-=header;
  const int per=seg==4?FOBJ:HOBJ;
  if(i<per*n){
    if(seg==4){
      int j=i/FOBJ;
      auto *v=m+j*3840;
      copy(o,v+(i%FOBJ)*OBJ,OBJ);
      if(i%FOBJ==FOBJ-1){
        quant(v,FFN,ctl);
        shifts(m)[j]=ctl[10];
      }
      return;
    }
    int j=i>>2;
    auto *v=m+SCALE,*raw=m+j*HIDDEN;
    copy(o,(seg==1?raw:v)+(i&3)*OBJ,OBJ);
    if((i&3)!=3)return;
    if(seg==1){
#if RELAY
      return;
#else
      rms(raw,m+WORK,v,HIDDEN);
#endif
    }else if(seg==3){
      rms(v,m+WORK,v,HIDDEN);
      add(raw,v,raw,HIDDEN);
      rms(raw,m+WORK+HIDDEN,v,HIDDEN);
#if RELAY
      copy(raw+ctl[CORE]*SLICE,m+RES+j*SLICE,SLICE);
#endif
    }
#if RELAY
    else if(seg==7)rms(v,m+WORK,v,HIDDEN);
#endif
    quant(v,HIDDEN,ctl);
    shifts(m)[j]=ctl[10];
    copy(v,m+EX+j*1024,1024);
    return;
  }
  i-=per*n;
#if RELAY
  if(seg==1)return;
  if(seg==7){
    int packet=i%1025;
    if(!packet){copy(o,m+SCALE,OBJ);return;}
    project(o,m,s+16,ctl,packet-1,32);
    if((packet&31)==0){
      int start=(packet>>5)*16-16,base=(i/1025)*512;
      for(int j=0;j<n;j++){
        for(int t=start;t<start+16;t++){
          float score=static_cast<float>(m[WORK+512*j+t]);
          if(score>s[j*2] && ctl[BASE]+base+t!=ctl[BLOCKED_TOKEN]){
            s[j*2]=score;s[j*2+1]=static_cast<float>(base+t);
          }
        }
      }
    }
    return;
  }

#endif
  copy(o,m+SCALE+i*OBJ,OBJ);
}
