import rf;from rf import *;import time,sys,math
from concurrent.futures import ThreadPoolExecutor
y=YT[:50000];yv=YT[50000:];ya=np.tile(yv,4)
NA=12
AU=[augment(XT,100+i,1.)for i in range(NA)]
def data(**fk): return [feats(XT,**fk)]+[feats(a,**fk)for a in AU]
def lit(bits): return math.ceil(bits/math.log2(250))
def fit(tr,Y,n,m,wk,seed,ste=60,ep=30,t=None,unit=4.5,tkw={},**rk):
    k=dict(lr=.04,lrf=.37,t0=2.37*max(m,20)/30,t1=.95*max(m,20)/30,mixa=.21,mixb=1.07,B=256,ini=.5);k.update(tkw)
    if t:k.update(t0=t[0],t1=t[1])
    W=train(tr,Y,n,m,wk=wk,epochs=ste,seed=seed,**k);Q=quant(W,wk)
    s=scores(tr[0],Q,n);p=s[np.arange(len(Y)),Y].copy();s[np.arange(len(Y)),Y]=-1e9;md=np.median(p-s.max(1))
    k=dict(epochs=ep,cap=1.2,temp=4.);k.update(rk)
    if wk>=100:k.update(lo=-((wk-100)//10),hi=(wk-100)%10)
    return Q,refine(tr,Y,Q,wk=wk,scale=unit/md,seed=seed,**k)
def ev(name,V,n,m,wk=0,code=0,seeds=2,**k):
    tr=[v[:50000]for v in V];va=V[0][50000:];av=np.vstack([v[50000:]for v in V[1:5]]);t0=time.time()
    def f(s):
        Q,q=fit(tr,y,n,m,wk,s,**k);return [acc(tr[0],y,Q,n)/5,acc(tr[0],y,q,n)/5,acc(tr[1],y,q,n)/5,acc(va,yv,q,n),acc(av,ya,q,n)/4]
    with ThreadPoolExecutor(2) as e:r=np.array(list(e.map(f,range(seeds))))
    a=r.mean(0);print(f'{name:36s} {n}x{m} wk{wk} bytes {code+lit(n*m*math.log2(1+(wk-100)//10+(wk-100)%10 if wk>=100 else 2))} | ste %.0f tr %.0f aug %.0f VAL %.0f augval %.0f | best tr %.0f %.0fs'%(*a,r[:,1].max(),time.time()-t0),flush=True)
    return r
