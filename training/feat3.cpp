// exakte Simulation der Jelly-Merkmale, Reihenfolge wie Jelly. g++ -O3 ...
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
struct O{double up,nv,mode,o0,dstep,add,div,K,sm,jnorm,pw,vb,hb,ap;};
// up: waagrechte Vervielfachung; nv: Zahl der Ansichten mit Offsets o0+k*dstep; mode 0: Ansichten getrennt ausgeben, 1: Bilder summieren, 2: Merkmale mitteln
// sm: zusaetzliche Glaettungen (+Ɲ€ wiederholt)
static void V(const double*y,int n,double*v,bool nrm){double S=0,mu=0;for(int i=0;i<n;i++){S+=y[i];mu+=y[i]*(i+1);}mu/=S;double q=0;for(int i=0;i<n;i++){v[i]=i+1-mu;q+=v[i]*v[i]*y[i];}if(nrm)q/=S;q=1/sqrt(q);for(int i=0;i<n;i++)v[i]*=q;}
extern "C" int dimf(const O*o){int K=o->K;return K*K*6*(o->mode==0?(int)o->nv:1);}
static void one0(const double*a,int W,int H,const O*o,float*f);
static void one(const double*a,int W,const O*o,float*f){
  int H=28,vb=o->vb,hb=o->hb;if(vb==0&&hb==0&&o->ap==1){one0(a,W,H,o,f);return;}
  std::vector<double> b(a,a+H*W);int w=W;
  for(int e=0;e<vb;e++){H--;for(int i=0;i<H;i++)for(int j=0;j<W;j++)b[i*W+j]+=b[(i+1)*W+j];}
  for(int e=0;e<hb;e++){w--;std::vector<double> c(H*w);for(int i=0;i<H;i++)for(int j=0;j<w;j++)c[i*w+j]=b[i*(w+1)+j]+b[i*(w+1)+j+1];b=c;}
  if(o->ap!=1)for(auto&x:b)x=x>0?pow(x,o->ap):0;
  one0(b.data(),w,H,o,f);}
static void one0(const double*a,int W,int H,const O*o,float*f){ // a: HxW
  const int K=o->K,s=(int)o->sm+1;
  std::vector<double> c(W,0.),r(H,0.),u(W),w(H);for(int i=0;i<H;i++)for(int j=0;j<W;j++){c[j]+=a[i*W+j];r[i]+=a[i*W+j];}
  V(c.data(),W,u.data(),true);V(r.data(),H,w.data(),true);
  std::vector<double> wx(K*W),wy(K*H);for(int k=0;k<K;k++){for(int j=0;j<W;j++)wx[k*W+j]=sin((u[j]+o->add)/o->div*(k+1));for(int i=0;i<H;i++)wy[k*H+i]=sin((w[i]+o->add)/o->div*(k+1));}
  // dx: (H-1) x (W-1-s), dy: (H-1-s) x (W-1)
  int hx=H-1,cx=W-1-s,hy=H-1-s,cy=W-1;std::vector<double> t(W),dx(H*W,0.),dy(H*W,0.);
  for(int i=0;i<hx;i++){for(int j=0;j<W-1;j++)t[j]=a[(i+1)*W+j+1]-a[(i+1)*W+j];int L=W-1;for(int e=0;e<s;e++){L--;for(int j=0;j<L;j++)t[j]+=t[j+1];}for(int j=0;j<L;j++)dx[i*W+j]=t[j];}
  {std::vector<double> b(H*W,0.);for(int i=0;i<H-1;i++)for(int j=0;j<W-1;j++)b[i*W+j]=a[(i+1)*W+j+1]-a[i*W+j+1];int L=H-1;for(int e=0;e<s;e++){L--;for(int i=0;i<L;i++)for(int j=0;j<W-1;j++)b[i*W+j]+=b[(i+1)*W+j];}for(int i=0;i<L;i++)for(int j=0;j<W-1;j++)dy[i*W+j]=b[i*W+j];}
  std::vector<double> T(6*K*H,0.);
  for(int i=0;i<H;i++)for(int k=0;k<K;k++){double q[6]={};const double*wk=&wx[k*W];
    for(int j=0;j<W;j++){double A=a[i*W+j],x=dx[i*W+j],y=dy[i*W+j];if(A==0&&x==0&&y==0)continue;bool X=i<hx&&j<cx,Y=i<hy&&j<cy;double p=wk[j];
      q[0]+=p*x*x;q[1]+=p*(X&&Y?x*y:X?x:Y?y:0);q[2]+=p*(X?x*A:A);q[3]+=p*y*y;q[4]+=p*(Y?y*A:A);q[5]+=p*A*A;}
    for(int c=0;c<6;c++)T[(c*K+k)*H+i]=q[c];}
  for(int ky=0;ky<K;ky++)for(int kx=0;kx<K;kx++)for(int c=0;c<6;c++){double q=0;const double*tt=&T[(c*K+kx)*H];for(int i=0;i<H;i++)q+=wy[ky*H+i]*tt[i];f[(ky*K+kx)*6+c]+=q*1e-6;}
}
extern "C" void feats3(const uint8_t*im,long N,float*out,const O*o){
  const int U=o->up,W=28*U,nv=o->nv,mode=o->mode,D=dimf(o),nf=(int)o->K*(int)o->K*6;
  #pragma omp parallel for schedule(static,128)
  for(long t=0;t<N;t++){const uint8_t*z=im+784*t;std::vector<double> x(28*W),a(28*W),b(28*W,0.);double r[28],m[28],v[28];
    for(int i=0;i<28;i++){r[i]=m[i]=0;for(int j=0;j<W;j++){double q=z[i*28+j/U];if(o->pw!=1&&q>0)q=pow(q,o->pw);x[i*W+j]=q;r[i]+=q;m[i]+=q*(j+1);}}
    V(r,28,v,false);double da=0;for(int i=0;i<28;i++)da+=v[i]*m[i];
    float*f=out+t*D;memset(f,0,D*4);
    if(mode==3){for(int i=0;i<28;i++){int q=(int)trunc(-(v[i]*da)*nv);q=~q;for(int j=0;j<28;j++){double A=0;for(int e=0;e<nv;e++){int p=(nv*j+e+q)%(28*nv);if(p<0)p+=28*nv;A+=x[i*W+p/nv];}b[i*W+j]=A;}}}
    else for(int e=0;e<nv;e++){double of=o->o0+e*o->dstep;
      for(int i=0;i<28;i++){int s=(int)floor(v[i]*da+of);s=((s%W)+W)%W;for(int j=0;j<W;j++)a[i*W+j]=x[i*W+(j+s)%W];}
      if(mode==1)for(int i=0;i<28*W;i++)b[i]+=a[i];else one(a.data(),W,o,f+(mode==0?e*nf:0));}
    if(mode==1||mode==3)one(b.data(),W,o,f);
    double n=0;for(int i=0;i<D;i++)n+=(double)f[i]*f[i];n=1/sqrt(n);for(int i=0;i<D;i++)f[i]*=n*(mode==0?sqrt((double)nv):1);
  }
}
