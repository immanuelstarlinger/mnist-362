#include <immintrin.h>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>
#include <algorithm>
#include <cstdint>
// weight kinds: 0 ±1, 1 {0,1}, 2 ternary {-1,0,1}, 3 float
// out kinds: 0 group r%10, 1 tied cols off..off+9 , 2 separate output (rows n..n+9 of W, ±1 or 01), 3 mod-10 maxout tied over all columns (unused)
struct P{int n,m,wk,ok,off,act,epochs,seed,stride,V;long N,per;float lr,t0,t1,mixa,mixb,wd,lrf;int B;};
static inline float q(float w,int k){if(k>=100){int a=(k-100)/10,b=(k-100)%10;float z=roundf(w*b);return z<-a?-a:z>b?b:z;}return k==0?(w>0?1.f:-1.f):k==1?(w>0?1.f:0.f):k==2?(w>.4f?1.f:w<-.4f?-1.f:0.f):w;}
static inline float soft(float w,int k){if(k>=100){int a=(k-100)/10,b=(k-100)%10;return std::max(-(float)a,w*b);}return k==1?(w+1)*.5f:w;}
extern "C" void train(const float*const*X,const uint8_t*Y,float*W /*(n+10) x 64*/,const P*p){
  const int n=p->n,m=p->m,M=(m+15)&~15;const int tot=n+(p->ok==2?10:0);
  std::mt19937 g(p->seed);auto rnd=[&](long k){return (long)(((unsigned __int128)(((uint64_t)g()<<32)|g())*k)>>64);};
  std::vector<float> A(tot*64+16),G(tot*64+16),V1(tot*64,0),V2(tot*64,0);
  float*a=(float*)(((uintptr_t)A.data()+63)&~63),*gr=(float*)(((uintptr_t)G.data()+63)&~63);
  const int B=p->B;long steps=p->per/B,T=(long)p->epochs*steps;double b1=1,b2=1;
  for(long st=0;st<T;st++){
    float fr=(float)st/T,mix=std::min(1.f,std::max(0.f,(fr-p->mixa)/(p->mixb-p->mixa)));
    float beta=p->wd>0?expf(logf(p->wd)*std::min(1.f,std::max(0.f,(fr-p->mixa)/(p->mixb-p->mixa)))):1;float temp=p->t0+(p->t1-p->t0)*fr,lr=p->lr*(p->lrf>0?1-(1-p->lrf)*fr:(.02f+.98f*.5f*(1+cosf(3.14159f*fr))))*std::min(1.f,(st+1)/100.f);
    for(int j=0;j<tot;j++)for(int r=0;r<M;r++){float w=W[j*64+r];a[j*64+r]=r>=m?0:p->wd>0?(p->wk==1?(std::min(1.f,std::max(-1.f,w*beta))+1)*.5f:std::min(1.f,std::max(-1.f,w*beta))):(1-mix)*soft(w,p->wk)+mix*q(w,p->wk);}
    memset(gr,0,tot*64*4);
    const float*O=p->ok==1?a+p->off*64:a+n*64;
    for(int b=0;b<B;b++){
      long i=rnd(p->N);int v=rnd(p->V);const float*x=X[v]+i*p->stride;
      alignas(64) float h[64],h2[64],dh[64],s[16],gs[16];
      __m512 H[4];int K=M/16;for(int k=0;k<K;k++)H[k]=_mm512_setzero_ps();
      for(int j=0;j<n;j++){__m512 xx=_mm512_set1_ps(x[j]);for(int k=0;k<K;k++)H[k]=_mm512_fmadd_ps(xx,_mm512_load_ps(a+j*64+16*k),H[k]);}
      for(int k=0;k<K;k++)_mm512_store_ps(h+16*k,H[k]);
      if(p->act==0)for(int r=0;r<M;r++)h2[r]=h[r]*h[r];else if(p->act==1)for(int r=0;r<M;r++)h2[r]=fabsf(h[r]);else if(p->act==2)for(int r=0;r<M;r++)h2[r]=h[r]*h[r]*h[r];else for(int r=0;r<M;r++)h2[r]=std::max(h[r],0.f);
      if(p->ok==0||p->ok==4){for(int c=0;c<10;c++)s[c]=0;for(int r=0;r<m;r++)s[r%10]+=(p->ok==4&&r>=p->off)?-h2[r]:h2[r];}
      else if(p->ok==5){for(int c=0;c<10;c++)s[c]=1;for(int r=0;r<m;r++)s[r%10]*=h[r];}
      else for(int c=0;c<10;c++){float z=0;for(int r=0;r<M;r++)z+=h2[r]*O[c*64+r];s[c]=z;}
      float mx=-1e30f;for(int c=0;c<10;c++)mx=std::max(mx,s[c]);float z=0;for(int c=0;c<10;c++){gs[c]=expf((s[c]-mx)/temp);z+=gs[c];}
      int y=Y[i];for(int c=0;c<10;c++)gs[c]=(gs[c]/z-(c==y))/temp;
      if(p->ok==0||p->ok>=4){for(int r=0;r<M;r++)dh[r]=r<m?((p->ok==4&&r>=p->off)?-gs[r%10]:gs[r%10]):0;}
      else{for(int r=0;r<M;r++)dh[r]=0;for(int c=0;c<10;c++)for(int r=0;r<M;r++)dh[r]+=gs[c]*O[c*64+r];
        float*go=p->ok==1?gr+p->off*64:gr+n*64;for(int c=0;c<10;c++)for(int r=0;r<M;r++)go[c*64+r]+=gs[c]*h2[r];}
      if(p->ok==5){for(int r=0;r<m;r++){float z=1;for(int q=r%10;q<m;q+=10)if(q!=r)z*=h[q];dh[r]*=z;}}else if(p->act==0)for(int r=0;r<M;r++)dh[r]*=2*h[r];else if(p->act==1)for(int r=0;r<M;r++)dh[r]*=h[r]>0?1:-1;else if(p->act==2)for(int r=0;r<M;r++)dh[r]*=3*h[r]*h[r];else for(int r=0;r<M;r++)dh[r]*=h[r]>0;
      __m512 D[4];for(int k=0;k<K;k++)D[k]=_mm512_load_ps(dh+16*k);
      for(int j=0;j<n;j++){__m512 xx=_mm512_set1_ps(x[j]);for(int k=0;k<K;k++)_mm512_store_ps(gr+j*64+16*k,_mm512_fmadd_ps(xx,D[k],_mm512_load_ps(gr+j*64+16*k)));}
    }
    b1*=.9;b2*=.99;
    for(int j=0;j<tot;j++)for(int r=0;r<m;r++){int i=j*64+r;float g0=gr[i]/B*(p->wk==1?.5f:1.f);V1[i]=.9f*V1[i]+.1f*g0;V2[i]=.99f*V2[i]+.01f*g0*g0;
      W[i]-=lr*(V1[i]/(1-b1))/(sqrtf(V2[i]/(1-b2))+1e-7f);if(p->wk!=3)W[i]=std::min(1.f,std::max(-1.f,W[i]));}
  }
}
