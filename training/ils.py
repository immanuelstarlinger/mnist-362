from pipe import *
import threading
def lossfn(tr,Y,Q,SC,ids=(0,1,2,3,4),mar=1.,cap=1.2,end=.06):
    L=0;n=len(Q)
    for i in ids:
        s=scores(tr[i],Q,n)*SC;u=s-s[np.arange(len(Y)),Y][:,None]+mar;u[np.arange(len(Y)),Y]=-9
        f=np.clip(u,0,cap);e=np.clip(u-cap,0,cap);l=f*(f+2*e)-e*e+end*np.maximum(u-2*cap,0);L+=l.sum()*(1 if i==0 else .5)
    return float(L)
def ste_kick(tr,Y,q,seed,ep,noise,amp,lr=.02):
    n,m=q.shape;g=np.random.default_rng(seed);W=np.zeros((n,64),'f');W[:,:m]=(q*amp+g.normal(size=q.shape)*noise)
    c=max(m,20)/30
    W=train(tr,Y,n,m,wk=0,epochs=ep,seed=seed,W=W.clip(-1,1),lr=lr,lrf=.4,t0=1.6*c,t1=.95*c,mixa=-1.,mixb=1.07,B=256,ini=0);return quant(W,0)
