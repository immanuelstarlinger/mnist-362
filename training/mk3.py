import sys,pickle
from b3 import *
def sim(W,x,rev=True):
    f=feats3(x,**D2);h=(f@W.T.astype('f'))**2;s=np.zeros((len(x),10))
    for r in range(len(W)):s[:,9-r%10 if rev else r%10]+=h[:,r]
    return s.argmax(1)
if __name__=='__main__':
    d=np.load('./mnist_arrays.npz');x,y=d['x_train'][:300],d['y_train'][:300]
    for a in sys.argv[1:]:
        f,m,drop=a.split(',');m,drop=int(m),int(drop);S=pickle.load(open(f,'rb'));c=next(c for c in S if make(c[7],m,drop,rev=m!=20));p,W=make(c[7],m,drop,rev=m!=20);n=len(p)
        open(f'out/mnist{n}.jelly','wb').write(p);np.save(f'out/w{n}.npy',W);import time;t=time.time();q=run(p,x)
        print(m,'->',n,'Bytes | VAL %d aug %.1f tr %.1f'%(c[1],c[2],c[5]),'| Jelly==Simulation',(q==sim(W,x,m!=20)).mean(),'richtig',(q==y).mean(),'%.0f ms/Bild'%((time.time()-t)/300*2000),flush=True)
