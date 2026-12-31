import math,sys
from jrun import *
from f3b import feats3
L1='÷SḋJ_J÷²ḋ½ɗ¥';L2='ḊI+Ɲ€¹Zƭ);ṖŒċP€'
PRE='x9µ§Ñ×ḋ¥Ä§$~ṙ"@s€9§ZƬµS÷S$Ñ_3H×þ4ÆS)ḋþƒÇF'
TAIL='’BḤ’s95¤²s⁵SṚM’'
D2=dict(nv=9,mode=3)
def literal(bits):
    v=int(''.join('1' if b else '0' for b in bits),2);d=[]
    while v:v,x=divmod(v-1,250);d.append(x)
    return d[::-1]
def make(Q,m,drop,seed=0,rev=True):
    TAIL=globals()['TAIL'] if rev else globals()['TAIL'].replace('Ṛ','')
    """Q 96 x m (+-1); letzte Spalte wird per Vorzeichen +1"""
    W=np.array(Q).T.astype(int);W=W*W[:,95:96];g=np.random.default_rng(seed)
    if drop:assert (W[m-1,95-drop:]==1).all()
    best=None
    for t in range(3000):
        p=np.arange(m)
        for c in range(10):
            r=[i for i in range(m) if i%10==c and not(drop and i==m-1)];p[r]=g.permutation(r)
        U=W[p];b=U[:,:95].ravel()[:95*m-drop]>0
        if not b[0]:continue
        d=literal(b)
        if 127 in d:continue
        if best is None or len(d)<best[0]:best=(len(d),enc(L1+'\n'+L2+'\n'+PRE+'æ.“')+bytes(d)+enc(TAIL),U)
        if t>300 and best:break
    return best[1:] if best else None
if __name__=='__main__':
    print('Code',len(enc(L1+'\n'+L2+'\n'+PRE+'æ.“'+TAIL)))
    x=np.load('./mnist_arrays.npz')['x_train'][:300];f=feats3(x,**D2);P=start(enc(L1+'\n'+L2+'\n'+PRE));e=[]
    for i in range(300):
        g=np.array(P[0].variadic_chain(P[1],[x[i].tolist()]),float);g/=np.linalg.norm(g);e.append(abs(g-f[i]).max())
    print('max Abweichung',max(e),'>1e-5:',sum(a>1e-5 for a in e))
