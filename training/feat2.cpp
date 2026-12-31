// flexible feature extractor. g++ -O3
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdint>
struct O{double wnorm,wcenter,wadd,wdiv,K, dmode,ddiv, gm, maps, wfun, wsrc, ndiv, inks, crs, gpow, apow, gfun, gc, ac, lam, lc, c0, vs, dc, ash, asi, xe, xc;};
// wnorm: 0 var^.25 1 sqrt(MAD) 2 std 3 MAD 4 none ; wcenter 1 mean,0 none(J)
// dmode: 0 none; 1 v by var^.25 & /ddiv; 2 v by std /ddiv ; 3 fixed centre 14.5 const var=ddiv; 4 centred mean, const var ddiv; 5 MAD /ddiv; 6 sqrtMAD/ddiv ;7 v/(std) but v'=.. same as 2
// maps bitmask: 1 dx2, 2 dxdy, 4 dy2, 8 ink2, 16 ink, 32 dxdy again
// wfun 0 sin, 1 power, 2 cos
static double sc(const double*v,const double*y,double s,int n,int norm){
  double q=0;for(int i=0;i<n;i++)q+=((norm==1||norm==3)?fabs(v[i]):v[i]*v[i])*y[i]/s;
  return norm==0?sqrt(sqrt(q)):norm==1?sqrt(q):norm==2?sqrt(q):norm==3?q:1;}
static double pos(const double*y,int n,double*v,int norm,int cen){
  double s=0,mu=0;for(int i=0;i<n;i++){s+=y[i];mu+=y[i]*(i+1);}mu/=s;
  for(int i=0;i<n;i++)v[i]=i+1-mu;double d=sc(v,y,s,n,norm);
  if(cen==0)for(int i=0;i<n;i++)v[i]=i+1-14.5;
  if(cen==2)for(int i=0;i<n;i++)v[i]=i+1;
  for(int i=0;i<n;i++)v[i]/=d;return d;}
static void cdf(const double*y,double*u,const O*o){double S=0,q=0;for(int i=0;i<28;i++)S+=y[i];for(int i=0;i<28;i++){q+=y[i]/S+o->lc;u[i]=(q-o->c0)*o->vs;}}
static void posT(const double*y,double*v,int mad){double s=0,mu=0;for(int i=0;i<28;i++){s+=y[i];mu+=y[i]*(i+1);}mu/=s;double q=0;for(int i=0;i<28;i++){v[i]=i+1-mu;q+=(mad?fabs(v[i]):v[i]*v[i])*y[i];}q=mad?q/sqrt(s):sqrt(q);for(int i=0;i<28;i++)v[i]*=100/q;}
extern "C" int nfeat(const O*o){if(o->xe>0)return (int)o->K*(int)o->K*10;return (int)o->K*(int)o->K*__builtin_popcount((int)o->maps);}
extern "C" void feats(const uint8_t*im,long N,float*out,const O*o){
  int K=o->K,mp=o->maps,C=o->xe>0?10:__builtin_popcount(mp),nf=K*K*C,gm=o->gm;
  #pragma omp parallel for schedule(static,256)
  for(long t=0;t<N;t++){
    const uint8_t*z=im+784*t;double a[29][29]={},r[28],c[28],v[28],tot=0,m[28];
    for(int i=0;i<28;i++){r[i]=0;m[i]=0;for(int j=0;j<28;j++){r[i]+=z[i*28+j];m[i]+=z[i*28+j]*(j+1.);}tot+=r[i];}
    int dm=o->dmode;
    if(dm){
      if(dm==10)cdf(r,v,o);else if(dm==3)for(int i=0;i<28;i++)v[i]=i+1-14.5;
      else pos(r,28,v,dm==1?0:dm==2?2:dm==5?3:dm==6?1:4,1);
      double da=0;for(int i=0;i<28;i++)da+=v[i]*(m[i]-o->dc*r[i]);
      for(int i=0;i<28;i++){int s=(int)floor(v[i]*da/o->ddiv/tot);s=((s%28)+28)%28;for(int j=0;j<28;j++)a[i][j]=z[i*28+(j+s)%28];}
      if(dm==20||dm==21){ // Projektionsprofil: Steigung mit maximaler Summe c^2 (20) bzw. ab Momentsteigung lokal (21)
        double best=-1;int bi=0;double base=0;if(dm==21){double vv[28];pos(r,28,vv,2,1);double d2=0;for(int i=0;i<28;i++)d2+=vv[i]*m[i];double mu=0;for(int i=0;i<28;i++)mu+=r[i]*(i+1);mu/=tot;double va=0;for(int i=0;i<28;i++)va+=r[i]*(i+1-mu)*(i+1-mu)/tot;base=d2/tot/sqrt(va);}
        auto sheer=[&](double sl,double A[29][29]){for(int i=0;i<28;i++){int s=(int)floor((i-13.5)*sl+.5);s=((s%28)+28)%28;for(int j=0;j<28;j++)A[i][j]=z[i*28+(j+s)%28];}};
        static thread_local double A[29][29];int R=dm==20?10:5;
        for(int k=-R;k<=R;k++){sheer(base+k*o->ddiv,A);double e=0;for(int j=0;j<28;j++){double q=0;for(int i=0;i<28;i++)q+=A[i][j];e+=q*q;}e*=1-o->dc*k*k;if(e>best){best=e;bi=k;}}
        sheer(base+bi*o->ddiv,a);}
    }else for(int i=0;i<28;i++)for(int j=0;j<28;j++)a[i][j]=z[i*28+j];
    for(int j=0;j<28;j++){c[j]=0;for(int i=0;i<28;i++)c[j]+=a[i][j];}
    if(o->apow!=1)for(int i=0;i<28;i++)for(int j=0;j<28;j++)a[i][j]=o->apow==0?(a[i][j]>0):pow(a[i][j],o->apow);double dx[28][28]={},dy[28][28]={};
    if(gm>=100){int p=(gm-100)/10,q=(gm-100)%10;double bx[28][28],by[28][28];
      // bx: blur over rows p times, over cols q times, then diff over cols
      for(int i=0;i<28;i++)for(int j=0;j<28;j++){bx[i][j]=a[i][j];by[i][j]=a[i][j];}
      auto sh=[&](double(*b)[28],int di,int dj,double sg){for(int i=0;i<28;i++)for(int j=0;j<28;j++){double z=(i+di<28&&j+dj<28)?b[i+di][j+dj]:0;b[i][j]=sg*b[i][j]+z;}};
      for(int e=0;e<p;e++){sh(bx,1,0,1);sh(by,0,1,1);}for(int e=0;e<q;e++){sh(bx,0,1,1);sh(by,1,0,1);}sh(bx,0,1,-1);sh(by,1,0,-1);
      int of=(q+1-p)/2;if(of<0)of=0;int of2=(p-q-1)/2;if(of2<0)of2=0;
      for(int i=0;i<27;i++)for(int j=0;j<27;j++){int I=i+of,J=j+of;dx[i][j]=I<28&&j+of2<28?bx[I][j+of2]:0;dy[i][j]=J<28&&i+of2<28?by[i+of2][J]:0;}}
    else if(gm==4)for(int i=0;i<27;i++)for(int j=0;j<27;j++){dx[i][j]=a[i][j+1]-a[i][j]+a[i+1][j+1]-a[i+1][j];dy[i][j]=a[i+1][j]-a[i][j]+a[i+1][j+1]-a[i][j+1];}
    else if(gm==0)for(int i=0;i<26;i++)for(int j=0;j<26;j++){dx[i][j]=a[i+1][j+2]-a[i+1][j];dy[i][j]=a[i+2][j+1]-a[i][j+1];}
    else for(int i=0;i<27;i++)for(int j=0;j<27;j++){dx[i][j]=a[i][j+1]-a[i][j];dy[i][j]=a[i+1][j]-a[i][j];}
    if(o->gfun!=0)for(int i=0;i<28;i++)for(int j=0;j<28;j++)for(double*z:{&dx[i][j],&dy[i][j]})*z=(o->gfun==1?atan(*z/o->gc):o->gfun==2?sin(*z/o->gc):o->gfun==3?(*z==0?0:*z/pow(fabs(*z),o->gc)):o->gfun==4?*z/(o->gc+fabs(*z)):*z)*(o->gfun==3?1:255);
    double cx[28],ry[28];for(int i=0;i<28;i++){cx[i]=c[i];ry[i]=r[i];}
    if(o->apow!=1&&o->apow!=0)for(int i=0;i<28;i++)for(int j=0;j<28;j++)a[i][j]=a[i][j]; if(o->wsrc==1){for(int i=0;i<28;i++){cx[i]=0;ry[i]=0;for(int j=0;j<28;j++){cx[i]+=dx[j][i]*dx[j][i];ry[i]+=dy[i][j]*dy[i][j];}}}
    double wx[8][28],wy[8][28],u[28];
    for(int ax=0;ax<2;ax++){if(o->wnorm==11)posT(ax?ry:cx,u,0);else if(o->wnorm==10)cdf(ax?ry:cx,u,o);else if(o->wnorm>=7){const double*yy=ax?ry:cx;double S=0,q=0;for(int i=0;i<28;i++)S+=yy[i];
        for(int i=0;i<28;i++){double z=o->wnorm==8?sqrt(yy[i]/S*28/28.):yy[i]/S+o->lam;q+=z;u[i]=o->wnorm==9?q-z/2:q;}if(o->wnorm==8)for(int i=0;i<28;i++)u[i]/=q;}
      else pos(ax?ry:cx,28,u,o->wnorm,o->wcenter);
      for(int k=0;k<K;k++)for(int j=0;j<28;j++){double g=(u[j]+o->wadd)/o->wdiv;double w=o->wfun==0?sin(g*(k+1)):o->wfun==2?cos(g*k):o->wfun==1?pow(g,k+1):o->wfun==3?pow(g,k):o->wfun==5?cos(g*(k+1)):o->wfun==10?(floor(g)==k?1.:0.):o->wfun==11?(g>k?1.:0.):o->wfun==12?fabs(g-k):o->wfun==14?fmax(0.,1-fabs(g-k)):o->wfun==15?exp(-(g-k)*(g-k)):o->wfun==16?atan(g-k):o->wfun==17?sin(g-k)*sin(g-k):o->wfun==18?sin(g/(k+1)):o->wfun==19?1/((g-k)*(g-k)+1):o->wfun==6?sin(g*(k+.5)):o->wfun==7?pow(sin(g),k+1):o->wfun==8?sin(g+k):sin(g*(k+1));(ax?wy:wx)[k][j]=w;}}
    if(o->ash!=0||o->asi!=0){int A=o->asi,E=o->ash;double b[28][28];for(int i=0;i<28;i++)for(int j=0;j<28;j++){int I=i+A,J=j+E;b[i][j]=I>=0&&I<28&&J>=0&&J<28?a[I][J]:0;}for(int i=0;i<28;i++)for(int j=0;j<28;j++)a[i][j]=b[i][j];}
    static thread_local double D[10][28][28];int q=0;
    if(o->xe>0){double c=o->xc;int xe=o->xe;double ex[28][28];for(int i=0;i<28;i++)for(int j=0;j<28;j++){auto G=[&](int I,int J){return I>=0&&I<28&&J>=0&&J<28?a[I][J]:0.;};
        ex[i][j]=c*(xe==1?1:xe==2?G(i+2,j+2):xe==3?G(i,j+2):xe==4?G(i+1,j+1):xe==5?G(i+1,j+3)-G(i+1,j-1):xe==6?G(i+2,j+1)+G(i,j+1)+G(i+1,j)+G(i+1,j+2)-4*G(i+1,j+1):xe==7?G(i+2,j+2)-G(i,j+2)-G(i+2,j)+G(i,j):xe==8?a[j][i]:G(i+4,j+4));}
      for(int i=0;i<28;i++)for(int j=0;j<28;j++){double L[4]={dx[i][j],dy[i][j],a[i][j],ex[i][j]};int t=0;for(int p=0;p<4;p++)for(int r=p;r<4;r++)D[t++][i][j]=L[p]*L[r];}
    }
    if(o->xe==0)for(int b=0;b<8;b++)if(mp>>b&1){for(int i=0;i<28;i++)for(int j=0;j<28;j++)D[q][i][j]=b==0?dx[i][j]*dx[i][j]:b==1||b==5?dx[i][j]*dy[i][j]:b==2?dy[i][j]*dy[i][j]:b==3?a[i][j]*a[i][j]*o->inks*o->ac*o->ac:b==6?dx[i][j]*a[i][j]*o->ac:b==7?dy[i][j]*a[i][j]*o->ac:a[i][j]*50;
      if(b==1)for(int i=0;i<28;i++)for(int j=0;j<28;j++)D[q][i][j]*=o->crs;
      if(o->gpow!=1)for(int i=0;i<28;i++)for(int j=0;j<28;j++){double z=D[q][i][j];D[q][i][j]=z>0?pow(z,o->gpow):z<0?-pow(-z,o->gpow):0;}
      q++;}
    if(gm==0&&mp==207&&o->xe==0&&o->ash==0&&o->asi==0){ // Kanaele: dx2 dxdy dy2 a2 dxa dya ; ueberstehende Elemente bleiben unmultipliziert
      double sc=o->ndiv>0?1/tot:1;
      for(int i=0;i<28;i++)for(int j=0;j<28;j++){bool X=i<27&&j<26,Y=i<26&&j<27;double x=X?(a[i+1][j+2]-a[i+1][j])*sc:0,y=Y?(a[i+2][j+1]-a[i][j+1])*sc:0,A=a[i][j]*sc;
        D[0][i][j]=x*x;D[1][i][j]=X&&Y?x*y:X?x:Y?y:0;D[2][i][j]=y*y;D[3][i][j]=A*A;D[4][i][j]=X?x*A:A;D[5][i][j]=Y?y*A:A;}}
    float*f=out+t*nf;double nn=0;static thread_local double tmp[10][8][28];
    for(int q=0;q<C;q++)for(int k=0;k<K;k++)for(int i=0;i<28;i++){double s=0;for(int j=0;j<28;j++)s+=D[q][i][j]*wx[k][j];tmp[q][k][i]=s;}
    for(int ky=0;ky<K;ky++)for(int kx=0;kx<K;kx++)for(int q=0;q<C;q++){double s=0;for(int i=0;i<28;i++)s+=wy[ky][i]*tmp[q][kx][i];f[(ky*K+kx)*C+q]=s;nn+=s*s;}
    nn=1/sqrt(nn);for(int i=0;i<nf;i++)f[i]*=nn;
  }
}
