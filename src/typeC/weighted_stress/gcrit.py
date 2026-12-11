import numpy as np, networkx as nx, sys
from scipy.optimize import minimize
from gs1d import dist
def setup(n,k):
    G=nx.path_graph(n); G.add_edge(0,k); return dist(G)
def f(z,D,W,n):
    X=z.reshape(n,2); diff=X[:,None]-X[None]; r=np.sqrt((diff**2).sum(2)); np.fill_diagonal(r,1)
    e=r-D; np.fill_diagonal(e,0); return (W*e*e).sum()/2,(2*(W*e/r)[:,:,None]*diff).sum(1).ravel()
def relax(z,D,g,n):
    W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0)
    res=minimize(f,z,args=(D,W,n),jac=True,method='L-BFGS-B',options=dict(maxiter=100000,gtol=1e-12,ftol=1e-16,maxcor=30))
    X=res.x.reshape(n,2); r=np.sqrt(((X[:,None]-X[None])**2).sum(2)); np.fill_diagonal(r,1)
    Om=W*(1-D/r); np.fill_diagonal(Om,0); L=np.diag(Om.sum(1))-Om
    B=np.column_stack([np.ones(n),X-X.mean(0)]); Qb,_=np.linalg.qr(B); P=np.eye(n)-Qb@Qb.T
    lam=np.linalg.eigvalsh(P@L@P); lam=np.sort(lam)  # 3 zeros from projection
    perp=[l for l in lam if True]
    # remove the 3 zero eigenvalues associated with span(1,X): take eigen of compressed
    U=np.linalg.svd(P)[0][:,:n-3]; lp=np.linalg.eigvalsh(U.T@L@U).min()
    return res.x,res.fun,lp
def gamma_c(n,k):
    D=setup(n,k); best=None
    for s in range(6):
        z,F,lp=relax(np.random.default_rng(s).standard_normal(2*n)*n/3,D,1.0,n)
        if best is None or F<best[1]: best=(z,F,lp)
    z,F,lp=best
    if lp<0: return None
    g=1.0; prev=(g,z)
    while g>0:
        g2=round(g-0.02,6); z2,F2,lp2=relax(prev[1],D,g2,n)
        if lp2<0:
            lo,hi=g2,g; zh=prev[1]
            for _ in range(30):
                mid=(lo+hi)/2; zm,Fm,lpm=relax(zh,D,mid,n)
                if lpm<0: lo=mid
                else: hi=mid; zh=zm
            return hi
        g=g2; prev=(g,z2)
    return 0.0
if __name__=="__main__":
  n=int(sys.argv[1]); out=[]
  for k in range(2,n-1):
      gc=gamma_c(n,k); out.append((k,gc))
  print(n,' '.join(f"{k}:{'-' if gc is None else round(gc,4)}" for k,gc in out),flush=True)
