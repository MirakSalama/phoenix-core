[[gnu::noinline]] void input8(const bfloat16 *o,bfloat16 *m,float *s,int32_t *ctl,int i){
  int seg=ctl[SEG];
  if(seg==0 || seg==5){consume(o,m,s,ctl,i);return;}
  if(ctl[MODE]==VOCAB){
    if(seg==2){pick(o,m+WORK);return;}
    if(!i) quant(m+ACT,HIDDEN,ctl);
    int packet=i%1025;
    if(!packet){copy(o,m+ACT+3840,OBJ);return;}
    project(o,m,s+16,ctl,packet-1,32);
    if((packet&31)==0){
      int start=(packet>>5)*16-16;
      int base=(i/1025)*512;
      for(int j=start;j<start+16;j++){
        float score=static_cast<float>(m[WORK+j]);
        if(score>s[0] && ctl[BASE]+base+j!=ctl[BLOCKED_TOKEN]){
          s[0]=score;s[1]=static_cast<float>(base+j);
        }
      }
    }
    return;
  }
  int pre=seg==1?0:seg==2?4:seg==3?12:15;
  int scales=seg==1?2:seg==3?4:1;
  if(i<pre){consume(o,m,s,ctl,i);return;}
  int p=i-pre;
  int boundary=ctl[MODE]==CONV?1538:1058;
  if(p<scales){
    if(!p) quant(m+ACT,seg==4?FFN:HIDDEN,ctl);
    copy(o,m+ACT+3840+p*OBJ,OBJ);
  }else if(seg==1 && p>=boundary){
    consume(o,m,s,ctl,p-boundary+(ctl[MODE]==CONV?CONV_ROWS:ATT_ROWS)*HOBJ);
  }else project(o,m,s,ctl,p-scales,seg==4?120:32);
}
