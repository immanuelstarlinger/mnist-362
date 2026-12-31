import numpy as np,ctypes as ct
L=ct.CDLL('./lib/feat2.so');L.nfeat.restype=ct.c_int
vp=lambda a:a.ctypes.data_as(ct.c_void_p)
D=dict(wnorm=0,wcenter=1,wadd=7,wdiv=5,K=5,dmode=1,ddiv=5,gm=0,maps=15,wfun=0,wsrc=0,ndiv=0,inks=1,crs=1,gpow=1,apow=1,gfun=0,gc=1,ac=1,lam=0,lc=0,c0=.5,vs=3.46,dc=0,ash=0,asi=0,xe=0,xc=1)
def feats(x,**k):
    assert not set(k)-set(D),k
    o=np.array([{**D,**k}[a]for a in D],'d');x=np.ascontiguousarray(x,'B')
    f=np.empty((len(x),L.nfeat(vp(o))),'f');L.feats(vp(x),ct.c_long(len(x)),vp(f),vp(o));return f
