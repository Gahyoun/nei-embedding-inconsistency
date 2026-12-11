"""Contrast example: 4-cycle with edge lengths (a,1,a,1), uniform weights. Enumerates all 24 orders (1D),
checks ground-state tables and uniform NEI at a=1 and a=1.01, tolerance-window NEI, and 2D uniqueness."""
import numpy as np, itertools
def D_of(a):
    L={(0,1):a,(1,2):1,(2,3):a,(0,3):1}
    D=np.zeros((4,4))
    for (i,j),v in L.items(): D[i,j]=D[j,i]=v
    D[0,2]=D[2,0]=D[1,3]=D[3,1]=a+1
    return D
iu=np.triu_indices(4,1)
def run(a):
    D=D_of(a); Q=(D[iu]**2).sum(); res=[]
    for P in itertools.permutations(range(4)):
        r=np.empty(4,int); r[list(P)]=np.arange(4)
        S=np.sign(r[:,None]-r[None,:]); t=(D*S).sum(1)
        x=t/4; ok=np.all(np.diff(t[list(P)])>1e-12)   # strict order -> genuine local min
        F=((np.abs(x[:,None]-x[None,:])[iu]-D[iu])**2).sum()
        res.append((P,ok,F,np.round(np.abs(x[:,None]-x[None,:])[iu],9)))
    return D,res
def nei(T):
    T=np.unique(np.array(T),axis=0); return len(T),(float(np.mean(T.var(0)/T.mean(0)**2)) if len(T)>1 else 0.)
for a in (1.0,1.01):
    D,res=run(a); adm=[r for r in res if r[1]]
    Fs=sorted(set(round(r[2],10) for r in adm)); print('a',a,'admissible orders',len(adm),'distinct F',Fs)
    F0=Fs[0]
    for tol in (1e-9,0.05):
        T=[r[3] for r in adm if r[2]<=F0+tol]; print('  tol',tol,'orders',sum(r[2]<=F0+tol for r in adm),'tables/NEI',nei(T))
# 2D+: check optimal rectangle unique via restarts
from scipy.optimize import minimize
for a in (1.0,1.01):
    D=D_of(a); best=[]
    rng=np.random.default_rng(0)
    for s in range(300):
        X0=rng.normal(size=(4,2)); f=lambda z:((np.linalg.norm(z.reshape(4,2)[:,None]-z.reshape(4,2)[None],axis=2)[iu]-D[iu])**2).sum()
        o=minimize(f,X0.ravel(),method='BFGS',options=dict(gtol=1e-12)); X=o.x.reshape(4,2)
        best.append((round(o.fun,8),tuple(np.round(np.linalg.norm(X[:,None]-X[None],axis=2)[iu],6))))
    m=min(b[0] for b in best); print('2D a',a,'Fmin',m,'tables',set(b[1] for b in best if b[0]<=m+1e-7))
