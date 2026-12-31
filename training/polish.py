from sel2 import *
D=Data();S=pickle.load(open('s2_m23.pkl','rb'));f=lambda z:'VAL %d aug %.1f tr %.1f'%(z[1],z[2],z[5])
R=[]
for i,c in enumerate(S[:40]):
    z=D.sc(c[7]);R.append((*z,c[6],c[7]))
    if i<8:print(i,'alt',f(c),'| exakte Rundung',f(z),flush=True)
L=lockfor(23,2);rf.LR.setlock(vp(L));R.sort(key=lambda c:-c[0]);print('bestes',f(R[0]))
def chain(c):
    q=c[7];Lq=lossfn(D.V,D.y,q,.785,range(6));g=np.random.default_rng(int(c[0]*10)+c[6]);o=[];t=time.time()
    while time.time()-t<200:
        z=refine(D.V,D.y,q,scale=.785,epochs=10,cap=1.2,temp=float(g.choice([1.,2.])),cycles=3,m0=1.3,m1=1.,nv0=3,nv1=6,seed=int(g.integers(1e9)));Lz=lossfn(D.V,D.y,z,.785,range(6))
        if Lz<Lq*1.004:Lq,q=Lz,z;o.append((*D.sc(q),c[6],q))
    return o
ids=[];pick=[]
for c in R:
    if c[6] not in ids:ids.append(c[6]);pick.append(c)
with ThreadPoolExecutor(2) as e:
    for o in e.map(chain,pick[:6]):R+=o
R.sort(key=lambda c:-c[0]);pickle.dump(R[:60],open('s3_m23.pkl','wb'));print('nach Feinschliff',[f(c)for c in R[:5]])
