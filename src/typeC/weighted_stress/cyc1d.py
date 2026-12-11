import numpy as np, itertools, sys
sys.path.insert(0,'.')
from gs1d import gs1d
def cycD(n):
    k=np.arange(n); d=np.minimum(k,n-k); return np.minimum(np.abs(k[:,None]-k[None]), n-np.abs(k[:,None]-k[None])).astype(float)
def energy(order,D,W):
    n=len(D); A=W*D; L=np.diag(W.sum(1))-W; Lp=np.linalg.pinv(L)
    r=np.empty(n,int); r[list(order)]=np.arange(n)
    t=(A*np.sign(r[:,None]-r[None])).sum(1); x=Lp@t
    ok=all(x[order[i]]<x[order[i+1]] for i in range(n-1))
    Q=(W*D*D)[np.triu_indices(n,1)].sum()
    return Q-t@Lp@t, ok
def folded(n):
    o=[0]; l,r=-1,1
    for i in range(1,n):
        if i%2: o.append(r%n); r+=1
        else: o.insert(0,l%n); l-=1
    return o
for n in [5,6,7,8,9]:
    D=cycD(n)
    for g in np.arange(0,1.21,0.1):
        W=np.where(D>0,D**(-g) if g else 1.0,0.0) if g else (D>0).astype(float)
        with np.errstate(divide='ignore'): W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0)
        F1,tabs,Q=gs1d(D,W)
        Eu,oku=energy(list(range(n)),D,W); Ef,okf=energy(folded(n),D,W)
        print(n,f"{g:.1f}",len(tabs),f"F1={F1:.6f} unrolled={Eu:.6f}({oku}) folded={Ef:.6f}({okf})",flush=True)
