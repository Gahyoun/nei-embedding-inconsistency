import os; os.environ['OMP_NUM_THREADS']='1'
import sys, json, numpy as np, networkx as nx
from scipy.optimize import minimize
sys.path.insert(0,'.'); from core import Prob, dist, rmat
def path(n,k): G=nx.path_graph(n); G.add_edge(0,k); return dist(G)
def relax(P,X):
    X=P.smacof(X,iters=400,tol=1e-11); X,F=P.polish(X,maxiter=6000); return X,F,P.lam_perp(X)
def gc(n,k):
    D=path(n,k); P=Prob(D,1.0)
    X=np.column_stack([np.arange(n,dtype=float),np.random.default_rng(0).standard_normal(n)*0.5])
    X,F,lp=relax(P,X); log=[(1.0,lp)]
    if lp<0:   # go up
        g=1.0
        while lp<0 and g<4:
            g+=0.25; X,F,lp=relax(Prob(D,g),X); log.append((g,lp))
        if lp<0: return '>4',log
        lo,hi=g-0.25,g
    else:
        g=1.0
        while lp>=0 and g>0:
            g=round(g-0.05,4); X2,F,lp=relax(Prob(D,g),X); log.append((g,lp))
            if lp>=0: X=X2
        if lp>=0: return 0.0,log
        lo,hi=g,g+0.05
    Xh=X
    for _ in range(10):
        mid=(lo+hi)/2; Xm,F,lpm=relax(Prob(D,mid),Xh); log.append((mid,lpm))
        if lpm<0: lo=mid
        else: hi=mid; Xh=Xm
    return hi,log
n=int(sys.argv[1]); 
for k in [int(a) for a in sys.argv[2].split(',')]:
    g,log=gc(n,k); print(json.dumps(dict(n=n,k=k,gamma_c=g,log=log)),flush=True)
