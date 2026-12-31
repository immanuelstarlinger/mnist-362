import numpy as np,ctypes as ct
L3=ct.CDLL('./lib/feat3.so');L3.dimf.restype=ct.c_int
D3=dict(up=1,nv=1,mode=0,o0=0.,dstep=0.,add=3,div=2,K=4,sm=0,jnorm=1,pw=1,vb=0,hb=0,ap=1)
def feats3(x,**k):
    assert not set(k)-set(D3);o=np.array([{**D3,**k}[a]for a in D3],'d');x=np.ascontiguousarray(x,'B');q=lambda a:a.ctypes.data_as(ct.c_void_p)
    f=np.empty((len(x),L3.dimf(q(o))),'f');L3.feats3(q(x),ct.c_long(len(x)),q(f),q(o));return f
