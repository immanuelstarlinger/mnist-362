import numpy as np,ctypes as ct
from feat import feats
R='./lib/'
LA=ct.CDLL(R+'aug.so');LT=ct.CDLL(R+'tr.so')
vp=lambda a:a.ctypes.data_as(ct.c_void_p)
d=np.load('./mnist_arrays.npz')
XT,YT=np.ascontiguousarray(d['x_train']),d['y_train'].copy()
def augment(x,seed,s=1.):
    o=np.empty_like(x);LA.aug(vp(x),ct.c_long(len(x)),vp(o),seed,ct.c_float(s));return o
class P(ct.Structure):
    _fields_=[(k,ct.c_int)for k in'n m wk ok off act epochs seed stride V'.split()]+[('N',ct.c_long),('per',ct.c_long)]+[(k,ct.c_float)for k in'lr t0 t1 mixa mixb wd lrf'.split()]+[('B',ct.c_int)]
def quant(W,wk):
    if wk>=100: a,b=(wk-100)//10,(wk-100)%10;return np.clip(np.floor(abs(W*b)+.5)*np.sign(W),-a,b)
    return np.where(W>0,1,-1) if wk==0 else (W>0)*1 if wk==1 else (W>.4)*1-(W<-.4) if wk==2 else W
def train(views,Y,n,m,wk=0,ok=0,off=0,act=0,epochs=60,seed=0,lr=.01,t0=2.,t1=.6,mixa=.2,mixb=.8,W=None,per=None,wd=0,lrf=0,B=256,ini=.4):
    tot=n+(10 if ok==2 else 0)
    if W is None: W=(np.random.default_rng(seed).normal(size=(tot,64))*ini).clip(-1,1).astype('f')
    W=np.ascontiguousarray(W.astype('f'))
    arr=(ct.c_void_p*len(views))(*[v.ctypes.data for v in views])
    p=P(n,m,wk,ok,off,act,epochs,seed,views[0].shape[1],len(views),len(Y),per or len(Y),lr,t0,t1,mixa,mixb,wd,lrf,B)
    LT.train(arr,vp(Y),vp(W),ct.byref(p))
    return W[:,:m]
def scores(F,Q,n,ok=0,off=0,act=0):
    h=F[:,:n]@Q[:n].astype('f'); h=h*h if act==0 else abs(h) if act==1 else h**3 if act==2 else np.maximum(h,0)
    if ok==0:
        m=h.shape[1];s=np.zeros((len(h),10),'f')
        for r in range(m): s[:,r%10]+=h[:,r]
        return s
    O=Q[off:off+10] if ok==1 else Q[n:n+10]
    return h@O.T.astype('f')
def acc(F,Y,Q,n,**k): return (scores(F,Q,n,**k).argmax(1)==Y).sum()
def views(V,strength=1.,**fk):
    """clean + V augmentierte Sichten der 60k Bilder"""
    return [feats(XT,**fk)]+[feats(augment(XT,100+i,strength),**fk)for i in range(V)]
