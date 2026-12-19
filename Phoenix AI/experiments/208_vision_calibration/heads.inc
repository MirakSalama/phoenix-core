 }else if(mode==7){
  // Eight anchors. Q20 negative-exponential and byte sigmoid tables.
  const int *ex=p+16;
  auto sig=(uint8_t*)(x+1088);
  for(int r=0;r<2;r++){
   int j=2*slot+r;
   auto logits=x+1344+144*j;
   auto box=(int16_t*)(out+88*r);
   int d[4];
   for(int i=0;i<4;i++){
    auto t=logits+16*i;
    int mx=-128;
    for(int k=0;k<16;k++)if(t[k]>mx)mx=t[k];
    int den=0,num=0;
    for(int k=0;k<16;k++){int w=ex[mx-t[k]];den+=w;num+=k*w;}
    int v=0;
    for(int k=0;k<10;k++){
     v*=2;if(num>=8*den){v++;num-=8*den;}
     num*=2;
    }
    d[i]=v;
   }
   int step=p[1];
   box[0]=p[624+j*2]+((d[2]-d[0])*step>>3);
   box[1]=p[625+j*2]+((d[3]-d[1])*step>>3);
   box[2]=(d[2]+d[0])*step>>2;
   box[3]=(d[3]+d[1])*step>>2;
   for(int k=0;k<80;k++)out[88*r+8+k]=sig[128+logits[64+k]];
  }
 }else if(mode==8){
  const int *ex=p+16;
  auto logits=x+1088;
  int mx=-128;
  for(int k=0;k<1001;k++)if(logits[k]>mx)mx=logits[k];
  int den=0;for(int k=0;k<1001;k++)den+=ex[mx-logits[k]];
  for(int k=0;k<256;k++){
   int idx=slot*256+k;
   int num=idx<1001?ex[mx-logits[idx]]:0,v=0;
   for(int j=0;j<8;j++){
    num*=2;v*=2;
    if(num>=den){num-=den;v++;}
   }
   if(2*num>=den && v<255)v++;
   out[k]=v;
  }
