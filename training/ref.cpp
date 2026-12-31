// Koordinatenabstieg/Annealing auf binaeren Gewichten, Gruppenarchitektur (Klasse = r%10)
#include <immintrin.h>
#include <random>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cstdio>
typedef std::vector<float> vf;
struct R{int n,m,wk,stride,V,epochs,seed,nv0,nv1,cycles;long N;float m0,m1,cap,end,temp,augw,scale,tpow,slack;int mode,sg,lo,hi;};
// W: m x n floats: ±1 oder 0/1. X[v]: N x stride
static const float*LOCK=0;extern "C" void setlock(const float*l){LOCK=l;}
extern "C" void refine(const float*const*X,const uint8_t*Y,float*W,const R*p,float*log){
  const int n=p->n,m=p->m;const long N=p->N;std::mt19937 g(p->seed);
  auto pick=[&](long k){return long((uint64_t(g())*(uint64_t)k)>>32);};
  std::vector<int> pi,pc;vf pu,pw;std::vector<const float*> px;std::vector<int> cols(n),ord(m);std::iota(cols.begin(),cols.end(),0);std::iota(ord.begin(),ord.end(),0);
  vf WT(n*64);vf x;std::vector<float> h,u,w,gs;std::vector<int> ix;
  const float sc=p->scale;
  for(int ep=0;ep<p->epochs;ep++){
    float fr=p->epochs>1?(float)ep/(p->epochs-1):1;float mar=p->m0+(p->m1-p->m0)*fr,cap=mar*p->cap,temp=p->temp*powf(1-fr,p->tpow);
    int nv=p->nv0+(int)((p->nv1-p->nv0)*fr+.5f);
    std::vector<int> vs{0};if(p->V>1){std::vector<int>o(p->V-1);std::iota(o.begin(),o.end(),1);std::shuffle(o.begin(),o.end(),g);for(int i=0;i<nv&&i<(int)o.size();i++)vs.push_back(o[i]);}
    std::fill(WT.begin(),WT.end(),0);for(int r=0;r<m;r++)for(int j=0;j<n;j++)WT[j*64+r]=W[r*n+j];
    pi.clear();pc.clear();pu.clear();pw.clear();px.clear();long err=0;
    const int K=(m+15)/16;
    for(int v:vs)for(long i=0;i<N;i++){
      const float*xx=X[v]+i*p->stride;__m512 H[4];for(int k=0;k<K;k++)H[k]=_mm512_setzero_ps();
      for(int j=0;j<n;j++){__m512 q=_mm512_set1_ps(xx[j]);for(int k=0;k<K;k++)H[k]=_mm512_fmadd_ps(q,_mm512_loadu_ps(&WT[j*64+16*k]),H[k]);}
      alignas(64) float hh[64];for(int k=0;k<K;k++)_mm512_store_ps(hh+16*k,_mm512_mul_ps(H[k],H[k]));
      float s[10]={};if(p->mode==0)for(int r=0;r<m;r++)s[r%10]+=hh[r];else if(p->mode==1)for(int r=0;r<m;r++)s[r%10]+=r>=p->sg?-hh[r]:hh[r];
      else{alignas(64) float h1[64];for(int k=0;k<K;k++)_mm512_store_ps(h1+16*k,H[k]);for(int c=0;c<10;c++)s[c]=1;for(int r=0;r<m;r++)s[r%10]*=h1[r];}
      int y=Y[i];float mx=-1e9;for(int c=0;c<10;c++)if(c!=y){float d=(s[c]-s[y])*sc;mx=std::max(mx,d);
        if(d>-(mar+p->slack)){pi.push_back(i);pc.push_back(c);pu.push_back(d);pw.push_back(v==0?1.f:p->augw);px.push_back(xx);}}
      if(v==0)err+=mx>=0;
    }
    if(log)log[ep]=err;
    const long P=pi.size();std::shuffle(ord.begin(),ord.end(),g);
    for(int k:ord){
      int cl=k%10;ix.clear();h.clear();u.clear();w.clear();gs.clear();
      for(long q=0;q<P;q++)if(pc[q]==cl||Y[pi[q]]==cl){ix.push_back(q);}
      long M=ix.size(),M16=(M+15)&~15L;x.resize((size_t)M16*n+16);h.assign(M16,0);u.assign(M16,0);w.assign(M16,0);gs.assign(M16,0);
      float*b=W+k*n;float*xp=x.data();
      for(long q=0;q<M;q++){int z=ix[q];const float*xx=px[z];float a=0;for(int j=0;j<n;j++){a+=xx[j]*b[j];xp[j*M16+q]=xx[j];}h[q]=a;u[q]=pu[z];w[q]=pw[z];gs[q]=(pc[z]==cl?sc:-sc);if(p->mode==1&&k>=p->sg)gs[q]=-gs[q];
        if(p->mode==2)for(int r=cl;r<m;r+=10)if(r!=k){float a=0;const float*bb=W+r*n;for(int j=0;j<n;j++)a+=xx[j]*bb[j];gs[q]*=a;}}
      const bool lin=p->mode==2;
      for(long q=M;q<M16;q++)for(int j=0;j<n;j++)xp[j*M16+q]=0;
      __m512 v0=_mm512_setzero_ps(),vm=_mm512_set1_ps(mar),vc=_mm512_set1_ps(cap),ve=_mm512_set1_ps(p->end),two=_mm512_set1_ps(2);
      auto loss=[&](__m512 z){__m512 t=_mm512_add_ps(z,vm);__m512 f=_mm512_min_ps(_mm512_max_ps(t,v0),vc);__m512 t2=_mm512_sub_ps(t,vc);__m512 e=_mm512_min_ps(_mm512_max_ps(t2,v0),vc);
        __m512 r=_mm512_sub_ps(_mm512_mul_ps(f,_mm512_fmadd_ps(two,e,f)),_mm512_mul_ps(e,e));return _mm512_fmadd_ps(ve,_mm512_max_ps(_mm512_sub_ps(t2,vc),v0),r);};
      vf lo(M16);auto relo=[&]{for(long q=0;q<M16;q+=16)_mm512_storeu_ps(&lo[q],_mm512_mul_ps(_mm512_loadu_ps(&w[q]),loss(_mm512_loadu_ps(&u[q]))));};relo();
      const int LL=p->hi-p->lo;auto delta=[&](int j)->float{if(LOCK&&LOCK[k*n+j]!=0)return 0;if(p->wk==0)return -2*b[j];if(p->wk==1)return 1-2*b[j];
          int c=(int)lrintf(b[j]),t;if(LL<=2||g()%4==0){t=p->lo+pick(LL);if(t>=c)t++;}else{t=c+(g()&1?1:-1);if(t<p->lo)t=c+1;if(t>p->hi)t=c-1;}return t-c;};
      for(int cy=0;cy<p->cycles;cy++){std::shuffle(cols.begin(),cols.end(),g);
        for(int j:cols){int j2=cy==0?-1:(int)pick(n);if(j2==j)continue;
          float d1=delta(j),d2=j2<0?0:delta(j2);const float*a1=xp+j*M16,*a2=xp+(j2<0?0:j2)*M16;
          __m512 l1=_mm512_set1_ps(d1),l2=_mm512_set1_ps(d2),tot=v0;
          for(long q=0;q<M16;q+=16){__m512 ch=_mm512_fmadd_ps(_mm512_loadu_ps(a1+q),l1,_mm512_mul_ps(_mm512_loadu_ps(a2+q),l2));
            __m512 z=lin?_mm512_fmadd_ps(_mm512_loadu_ps(&gs[q]),ch,_mm512_loadu_ps(&u[q])):_mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(&gs[q]),ch),_mm512_fmadd_ps(two,_mm512_loadu_ps(&h[q]),ch),_mm512_loadu_ps(&u[q]));
            tot=_mm512_add_ps(tot,_mm512_fmsub_ps(_mm512_loadu_ps(&w[q]),loss(z),_mm512_loadu_ps(&lo[q])));}
          float val=_mm512_reduce_add_ps(tot);
          if(val<-1e-4f||(temp>0&&val<temp*12&&expf(-val/temp)>g()*2.3283064e-10f)){
            b[j]+=d1;if(j2>=0)b[j2]+=d2;
            for(long q=0;q<M16;q++){float ch=d1*a1[q]+d2*a2[q];u[q]+=lin?gs[q]*ch:gs[q]*ch*(2*h[q]+ch);h[q]+=ch;}relo();}
        }}
      for(long q=0;q<M;q++)pu[ix[q]]=u[q];
    }
  }
}
