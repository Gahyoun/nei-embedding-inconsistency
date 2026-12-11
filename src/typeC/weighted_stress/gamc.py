import numpy as np, networkx as nx, sys
from scipy.optimize import minimize
from gs1d import dist
n,k=int(sys.argv[1]),int(sys.argv[2]); p=3
G=nx.path_graph(n); G.add_edge(0,k); D=dist(G)
def f(z,W):
    X=z.reshape(n,p); diff=X[:,None]-X[None]; r=np.sqrt((diff**2).sum(2)); np.fill_diagonal(r,1)
    e=r-D; np.fill_diagonal(e,0); return (W*e*e).sum()/2, (2*(W*e/r)[:,:,None]*diff).sum(1).ravel()
best=None
W0=(D>0)*1.0
for s in range(8):
    res=minimize(f,np.random.default_rng(s).standard_normal(n*p)*n/3,args=(W0,),jac=True,method='L-BFGS-B',options=dict(maxiter=100000,gtol=1e-12,ftol=1e-16,maxcor=50))
    if best is None or res.fun<best.fun: best=res
z=best.x
for g in np.arange(0,1.0001,0.02):
    W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0)
    z=z+np.random.default_rng(1).standard_normal(z.size)*1e-4
    res=minimize(f,z,args=(W,),jac=True,method='L-BFGS-B',options=dict(maxiter=200000,gtol=1e-13,ftol=1e-17,maxcor=50)); z=res.x
    X=z.reshape(n,p); X=X-X.mean(0); sv=np.linalg.svd(X,compute_uv=False)
    print(f"{g:.2f} F={res.fun:.10f} sv3={sv[2]:.6f} sv2={sv[1]:.4f}",flush=True)
