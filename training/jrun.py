"""Jelly-Runner wie answers.py: run(bytes_or_text, images)->uint8 preds"""
import sys,os,numpy as np,warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,'./jelly_cache')
from multiprocessing import get_context
P=None
def cp():
    from jelly import interpreter as I
    return I.code_page
def enc(t):
    c=cp(); return bytes(c.index(x) for x in t.replace('\n','¶'))
def dec(b):
    c=cp(); return ''.join(c[x] for x in b).replace('¶','\n')
def start(data):
    from jelly import interpreter as I
    return I,I.parse_code("".join(I.code_page[b] for b in data).replace("\u00b6","\n"))[-1]
def init(d):
    global P; np.seterr(all='ignore'); P=start(d)
def one(im):
    I,ch=P
    try:
        v=I.variadic_chain(ch,[im.tolist()])
        while isinstance(v,list):
            if len(v)!=1:return 255
            v=v[0]
        v=int(v)
        return v if 0<=v<=9 else 255
    except BaseException as e:
        return 255
def work(a): return [one(i) for i in a]
def run(data,ims,workers=2):
    if isinstance(data,str):data=enc(data)
    with get_context('spawn').Pool(workers,init,(data,)) as p:
        r=p.map(work,np.array_split(ims,max(1,len(ims)//50)),chunksize=1)
    return np.array(sum(r,[]),'B')
def raw(data,im):
    if isinstance(data,str):data=enc(data)
    I,ch=start(data); return I.variadic_chain(ch,[im.tolist()])
