# large-m 2D K_{1,m}: many restarts (random normal + projected-sphere init), record all terminal F, save best config
import numpy as np, json, sys
m=int(sys.argv[1]); R=int(sys.argv[2]); seed=int(sys.argv[3])
rng=np.random.default_rng(seed)
n=m+1; D=2*np.ones((n,n)); D[0,:]=D[:,0]=1; np.fill_diagonal(D,0); iu=np.triu_indices(n,1)
def run(X,it=40000,tol=1e-15):
    f0=np.inf
    for k in range(it):
        d=np.sqrt(((X[:,None]-X[None])**2).sum(-1)); f=((d-D)[iu]**2).sum()
        if f0-f<tol*f: break
        f0=f
        with np.errstate(divide='ignore',invalid='ignore'): B=-np.where(d>0,D/d,0)
        np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1)); X=B@X/n
    return f,X
out=[]; best=(np.inf,None)
for r in range(R):
    if r%2==0: X=rng.normal(size=(n,2))
    else:
        u=rng.normal(size=(m,3)); u/=np.linalg.norm(u,axis=1)[:,None]; X=np.r_[[[0,0]],np.pi/2*u[:,:2]]+1e-3*rng.normal(size=(n,2))
    f,X=run(X); out.append(float(f))
    if f<best[0]: best=(f,X-X[0])
    print(r,f,flush=True)
np.save(f'big2d_m{m}_s{seed}.npy',best[1]); json.dump(dict(m=m,seed=seed,F=out),open(f'big2d_m{m}_s{seed}.json','w'))
