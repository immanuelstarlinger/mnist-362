from pipe import *
import rf
from f3b import feats3
from ils import lossfn
import pickle
D2=dict(nv=9,mode=3)
def digits(b):return math.ceil((b-1)/math.log2(250))
Y9=(9-YT).astype('B')
class Data:
    def __init__(s,NV=24,cf=D2):
        s.V=[feats3(XT[:50000],**cf)]+[feats3(augment(XT[:50000],1700+i,(1.4,1.,1.8,1.4)[i%4]),**cf)for i in range(NV)]
        s.va=feats3(XT[50000:],**cf);s.av=np.vstack([feats3(augment(XT[50000:],4000+i,1.),**cf)for i in range(6)]);s.y=Y9[:50000].copy();s.yv=Y9[50000:].copy();s.ya=np.tile(s.yv,6)
    def sc(s,q):
        n=len(q);o=[]
        for F,Y in((s.va,s.yv),(s.av,s.ya)):
            z=scores(F,q,n);p=z[np.arange(len(Y)),Y].copy();z[np.arange(len(Y)),Y]=-1e9;g=p-z.max(1);o+=[(g>0).mean()*1e4,g]
        md=np.median(o[1]);soft=[float(np.mean(1/(1+np.exp(np.clip(g/md/.05,-30,30))))*1e4)for g in(o[1],o[3])]
        return o[0]+o[2]-.0*soft[0],o[0],o[2],soft[0],soft[1],acc(s.V[0],s.y,q,n)/5
def lockfor(m,drop):
    L=np.zeros((m,96),'f')
    if drop:L[m-1,95-drop:]=1
    return L
def main(m,drop,t1,t2,base,tag,NS=14,NI=4):
    D=Data();n=96;SC=.785;L=lockfor(m,drop);rf.LR.setlock(vp(L));t0=time.time();C=[];s=base
    fmt=lambda c:tuple(round(float(z),d)for z,d in zip(c[1:6],(0,1,1,1,1)))
    def one(s):
        try:
            c=max(m,20)/30;W=train(D.V,D.y,n,m,epochs=50,seed=s,lr=.04,lrf=.37,t0=2.37*c,t1=.95*c,mixa=.21,mixb=1.07,B=256,ini=.5);Q=quant(W,0).astype('f')
            if drop:Q[95-drop:,m-1]=Q[95,m-1]
            z=scores(D.V[0],Q,n);p=z[np.arange(50000),D.y].copy();z[np.arange(50000),D.y]=-1e9;md=np.median(p-z.max(1))
            q=refine(D.V,D.y,Q,scale=4.5/md,seed=s,epochs=18,cap=1.2,temp=4.,m0=1.6,m1=1.,nv0=1,nv1=5);return (*D.sc(q),s,q)
        except Exception as e:return None
    while time.time()-t0<t1:
        with ThreadPoolExecutor(2) as e:C+=[c for c in e.map(one,range(s,s+8)) if c]
        s+=8
    C.sort(key=lambda c:-c[0]);pickle.dump(C,open(f's2_{tag}_c.pkl','wb'));a=np.array([c[:6]for c in C]);print(tag,len(C),'Median VAL %.1f aug %.1f tr %.1f'%tuple(np.median(a,0)[[1,2,5]]),'beste',[fmt(c)for c in C[:4]],'%.0fs'%(time.time()-t0),flush=True)
    def two(c):
        q=refine(D.V,D.y,c[7],scale=SC,epochs=50,cap=1.2,temp=4.,cycles=3,m0=1.5,m1=1.,nv0=2,nv1=9,seed=c[6]);return (*D.sc(q),c[6],q)
    with ThreadPoolExecutor(2) as e:B=list(e.map(two,C[:NS]))
    B.sort(key=lambda c:-c[0]);print(tag,'Stufe 2',[fmt(c)for c in B[:5]],'%.0fs'%(time.time()-t0),flush=True)
    ALL=B+C[:14]
    def three(c):
        q=c[7];Lq=lossfn(D.V,D.y,q,SC,range(6));g=np.random.default_rng(c[6]);o=[];t=time.time()
        while time.time()-t<t2:
            z=refine(D.V,D.y,q,scale=SC,epochs=16,cap=1.2,temp=float(g.choice([1.,2.,4.])),cycles=3,m0=1.3,m1=1.,nv0=3,nv1=6,seed=int(g.integers(1e9)));Lz=lossfn(D.V,D.y,z,SC,range(6))
            if Lz<Lq*1.004:Lq,q=Lz,z;o.append((*D.sc(q),c[6],q))
        return o
    with ThreadPoolExecutor(2) as e:
        for o in e.map(three,B[:NI]):ALL+=o
    ALL.sort(key=lambda c:-c[0]);pickle.dump(ALL[:80],open(f's2_{tag}.pkl','wb'));print(tag,'BESTE',[fmt(c)for c in ALL[:5]],'%.0fs'%(time.time()-t0),flush=True)
if __name__=='__main__':
    m,drop,t1,t2,base=[int(z)for z in sys.argv[1:6]];print('Bytes',88+digits(95*m-drop),flush=True);main(m,drop,t1,t2,base,sys.argv[6])
