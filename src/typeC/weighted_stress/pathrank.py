import numpy as np, networkx as nx, sys
from gs1d import dist
def opt(D,W,restarts=6,seed=1,iters=60000):
    n=len(D); rng=np.random.default_rng(seed); V=np.diag(W.sum(1))-W; Vp=np.linalg.pinv(V); best=None
    for _ in range(restarts):
        X=rng.standard_normal((n,n-1))*D.mean(); prev=np.inf
        for it in range(iters):
            r=np.sqrt(((X[:,None]-X[None])**2).sum(2)); np.fill_diagonal(r,1)
            B=-W*D/r; np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1)); X=Vp@B@X
            if it%100==0:
                F=(W*(np.sqrt(((X[:,None]-X[None])**2).sum(2))-D)**2).sum()/2
                if prev-F<1e-16*max(1,F): break
                prev=F
        F=(W*(np.sqrt(((X[:,None]-X[None])**2).sum(2))-D)**2).sum()/2
        if best is None or F<best[0]: best=(F,X)
    F,X=best; r=np.sqrt(((X[:,None]-X[None])**2).sum(2)); np.fill_diagonal(r,1)
    Om=W*(1-D/r); np.fill_diagonal(Om,0); L=np.diag(Om.sum(1))-Om; lmin=np.linalg.eigvalsh(L).min()
    sv=np.linalg.svd(X-X.mean(0),compute_uv=False); return F,sv[:4]/sv[0],lmin
g=float(sys.argv[1])
for n in [9,12,16,20,30]:
    row=[]
    for k in range(2,n-1):
        G=nx.path_graph(n); G.add_edge(0,k); D=dist(G)
        W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0)
        F,sv,lmin=opt(D,W); rank=int((sv>1e-5).sum())
        row.append(f"{k}:{rank}{'' if lmin>-1e-8 else '?'}")
    print(g,n,' '.join(row),flush=True)
