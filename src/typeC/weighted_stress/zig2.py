import numpy as np, itertools, sys
from zig import cycD, word_order, solve
def zz(n): return tuple([1]+[(i%2==0)*1 for i in range(n-2)])  # 1,0,1,0,...? check
for g in [0.01,0.3,1.0,2.0]:
    for n in range(6,17):
        D=cycD(n); W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0); L=np.diag(W.sum(1))-W; Lp=np.linalg.pinv(L)
        res=[]
        for word in itertools.product([0,1],repeat=n-2):
            w=(1,)+word; F,x,ok=solve(word_order(n,w),D,W,Lp); res.append((F,''.join(map(str,w)),ok))
        res.sort(); F0=res[0][0]
        win=[s for F,s,ok in res if F<F0+1e-9*abs(F0)]
        print(g,n,"best",win[:3],"gap",f"{([F for F,s,ok in res if F>F0+1e-9*abs(F0)]+[np.nan])[0]-F0:.3e}","consistent",res[0][2],flush=True)
