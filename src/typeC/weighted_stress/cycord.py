import numpy as np, itertools
def cycD(n):
    k=np.arange(n); a=np.abs(k[:,None]-k[None]); return np.minimum(a,n-a).astype(float)
for n in [6,7,8,9]:
    D=cycD(n)
    for g in [0.05,0.5,1,2]:
        W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0); A=W*D; L=np.diag(W.sum(1))-W; Lp=np.linalg.pinv(L)
        P=np.array(list(itertools.permutations(range(n))))
        R=np.empty_like(P); R[np.arange(len(P))[:,None],P]=np.arange(n)
        t=(A[None]*np.sign(R[:,:,None]-R[:,None,:])).sum(2); v=np.einsum('bi,ij,bj->b',t,Lp,t)
        best=np.argsort(-v)
        seen=[]; 
        for b in best[:6]:
            x=Lp@t[b]; seen.append((round(v[b],6),list(P[b]),np.round(x[P[b]],3).tolist()))
        print(n,g); [print('  ',s) for s in seen[:4]]
