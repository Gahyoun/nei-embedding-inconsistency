# random restarts relaxed with L-BFGS (tight gtol), 2D K_{1,m}; record polished terminal F and gradient norm; save best
import numpy as np, json, sys, time
from scipy.optimize import minimize
m=int(sys.argv[1]); R=int(sys.argv[2]); seed=int(sys.argv[3]); n=m+1
rng=np.random.default_rng(seed)
D=2*np.ones((n,n)); D[0,:]=D[:,0]=1; np.fill_diagonal(D,0); iu=np.triu_indices(n,1)
def fg(z):
    X=z.reshape(n,2); diff=X[:,None]-X[None]; d=np.sqrt((diff**2).sum(-1)); np.fill_diagonal(d,1)
    Rr=d-D; np.fill_diagonal(Rr,0); f=(Rr[iu]**2).sum(); g=((2*Rr/d)[:,:,None]*diff).sum(1); return f,g.ravel()
out=[]; best=(np.inf,None)
for r in range(R):
    if r%2==0: X=rng.normal(size=(n,2))
    else:
        u=rng.normal(size=(m,3)); u/=np.linalg.norm(u,axis=1)[:,None]; X=np.r_[[[0,0]],np.pi/2*u[:,:2]]
    res=minimize(fg,X.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=50000,ftol=1e-16,gtol=1e-10,maxcor=30))
    gn=float(np.linalg.norm(fg(res.x)[1])); out.append([float(res.fun),gn])
    if res.fun<best[0]: best=(res.fun,res.x.reshape(n,2))
    print(r,res.fun,gn,flush=True)
np.save(f'rs2d_m{m}_s{seed}.npy',best[1]); json.dump(dict(m=m,seed=seed,F=out),open(f'rs2d_m{m}_s{seed}.json','w'))
