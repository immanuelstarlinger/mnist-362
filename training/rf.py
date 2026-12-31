from net import *
LR=ct.CDLL(R+'ref.so')
class RP(ct.Structure):
    _fields_=[(k,ct.c_int)for k in'n m wk stride V epochs seed nv0 nv1 cycles'.split()]+[('N',ct.c_long)]+[(k,ct.c_float)for k in'm0 m1 cap end temp augw scale tpow slack'.split()]+[(k,ct.c_int)for k in('mode','sg','lo','hi')]
def refine(views,Y,Q,wk=0,epochs=60,seed=0,nv0=1,nv1=6,cycles=2,m0=1.45,m1=.95,cap=.75,end=.06,temp=1.2,augw=.5,scale=None,tpow=2.,slack=1.2,mode=0,sg=0,lo=-1,hi=1,log=None):
    """Q: n x m binaer -> n x m"""
    n,m=Q.shape;W=np.ascontiguousarray(Q.T.astype('f'))
    if scale is None: # auf mittleren Abstand normieren
        s=scores(views[0],Q,n);t=s[np.arange(len(Y)),Y].copy();s[np.arange(len(Y)),Y]=-1e9;scale=UNIT/np.median(t-s.max(1))
    arr=(ct.c_void_p*len(views))(*[v.ctypes.data for v in views]);lg=np.zeros(epochs,'f')
    p=RP(n,m,wk,views[0].shape[1],len(views),epochs,seed,nv0,nv1,cycles,len(Y),m0,m1,cap,end,temp,augw,scale,tpow,slack,mode,sg,lo,hi)
    LR.refine(arr,vp(Y),vp(W),ct.byref(p),vp(lg));
    if log is not None: log.append(lg)
    return W.T.copy()
UNIT=3.0
