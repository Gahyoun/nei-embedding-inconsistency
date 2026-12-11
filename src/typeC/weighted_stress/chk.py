import numpy as np, networkx as nx, sys
from scipy.optimize import minimize
from gs1d import dist
def run(n,k,g,p=4,seeds=8):
    G=nx.path_graph(n); G.add_edge(0,k); D=dist(G); W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0); iu=np.triu_indices(n,1)
    def f(z):
        X=z.reshape(n,p); diff=X[:,None]-X[None]; r=np.sqrt((diff**2).sum(2)+1e-300); np.fill_diagonal(r,1)
        e=(r-D); np.fill_diagonal(e,0); F=(W*e*e).sum()/2
        gr=(2*(W*e/r)[:,:,None]*diff).sum(1); return F,gr.ravel()
    best=None
    for s in range(seeds):
        z=np.random.default_rng(s).standard_normal(n*p)*n/3
        res=minimize(f,z,jac=True,method='L-BFGS-B',options=dict(maxiter=200000,gtol=1e-13,ftol=1e-16,maxcor=50))
        if best is None or res.fun<best.fun: best=res
    X=best.x.reshape(n,p); X-=X.mean(0); sv=np.linalg.svd(X,compute_uv=False)
    r=np.sqrt(((X[:,None]-X[None])**2).sum(2)); np.fill_diagonal(r,1); Om=W*(1-D/r); np.fill_diagonal(Om,0)
    lmin=np.linalg.eigvalsh(np.diag(Om.sum(1))-Om)[0]
    return best.fun, sv, lmin, np.abs(best.jac).max()
for (n,k) in [(16,2),(12,5),(16,6),(20,8),(30,10)]:
    for g in (0,1,2):
        F,sv,lmin,gm=run(n,k,g); print(n,k,g,f"F={F:.10f} sv={np.round(sv,6)} lmin={lmin:.2e} grad={gm:.1e}",flush=True)
