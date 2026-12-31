#include <cmath>
#include <cstdint>
#include <random>
#include <algorithm>
extern "C" void aug(const uint8_t*x,long N,uint8_t*out,int seed,float s){
  #pragma omp parallel for schedule(static,256)
  for(long t=0;t<N;t++){
    std::mt19937 g((uint32_t)(seed*1000003u+t*7919u+17));g.discard(5);
    std::normal_distribution<float> nd(0,1);auto n=[&](float a){return a*nd(g);};
    float rot=n(.06f*s),sy=1+n(.05f*s),sh=n(.03f*s),ty=n(.3f),wy=n(.2f*s),py=n(4),sx=1+n(.05f*s),sh2=n(.035f*s),tx=n(.3f),wx=n(.2f*s),px=n(4),gain=1+n(.03f);
    float cs[28],ct[28];for(int i=0;i<28;i++){cs[i]=wy*sinf(.34f*(i-13.5f)+py)+ty;ct[i]=wx*sinf(.34f*(i-13.5f)+px)+tx;}
    const uint8_t*z=x+784*t;uint8_t*o=out+784*t;
    for(int i=0;i<28;i++)for(int j=0;j<28;j++){
      float a=i-13.5f,b=j-13.5f;
      float r=a*sy+b*(rot+sh)+cs[j]+13.5f,c=b*sx+a*(-rot+sh2)+ct[i]+13.5f;
      int r0=(int)floorf(r),c0=(int)floorf(c);float fr=r-r0,fc=c-c0,v=0;
      for(int p=0;p<2;p++)for(int q=0;q<2;q++){int R=r0+p,C=c0+q;if(R>=0&&R<28&&C>=0&&C<28)v+=z[R*28+C]*(p?fr:1-fr)*(q?fc:1-fc);}
      v=v*gain+.5f;o[i*28+j]=v>255?255:(uint8_t)v;
    }
  }
}
