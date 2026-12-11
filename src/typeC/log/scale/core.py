import numpy as np, networkx as nx, scipy.sparse as sp, os
from scipy.sparse.csgraph import shortest_path
from scipy.optimize import minimize
NET=os.environ.get('NEI_DATA_ROOT','data/raw')  # downloaded networks, see data/README.md
def lcc(G):
    G=G.subgraph(max(nx.connected_components(G),key=len)).copy(); return nx.convert_node_labels_to_integers(G)
def make(fam,N,seed=0):
    rng=np.random.default_rng(seed)
    if fam=='grid':
        a={64:(8,8),128:(8,16),256:(16,16),512:(16,32),1024:(32,32)}[N]; return lcc(nx.grid_2d_graph(*a))
    if fam=='ER': return lcc(nx.gnp_random_graph(N,8/(N-1),seed=seed))
    if fam=='SBM':
        b=N//4; pin=0.75*8/(b-1); pout=0.25*8/(3*b)
        return lcc(nx.stochastic_block_model([b]*4,[[pin if i==j else pout for j in range(4)] for i in range(4)],seed=seed))
    if fam=='RGG':
        r=np.sqrt(8/(np.pi*N)); return lcc(nx.random_geometric_graph(N,r,seed=seed))
    if fam=='real':
        d={'ca-netscience':'ca-netscience/ca-netscience.mtx','rt-twitter-copen':'rt-twitter-copen/rt-twitter-copen.mtx','soc-wiki-Vote':'soc-wiki-Vote/soc-wiki-Vote.mtx','inf-euroroad':'inf-euroroad/inf-euroroad.edges'}[N]
        G=nx.Graph()
        for l in open(os.path.join(NET,d)):
            if l.startswith('%'): continue
            p=l.split()
            if len(p)>=2: G.add_edge(int(p[0]),int(p[1]))
        G.remove_edges_from(nx.selfloop_edges(G))
        if d.endswith('.mtx'):  # drop header line "N N M"
            pass
        return lcc(G)
def dist(G):
    A=nx.to_scipy_sparse_array(G,format='csr'); return shortest_path(A,unweighted=True,directed=False)
def weights(D,g):
    W=np.zeros_like(D); m=D>0; W[m]=D[m]**(-g) if g else 1.0; return W
def lap(C): L=-C.copy(); np.fill_diagonal(L,0); np.fill_diagonal(L,-L.sum(1)); return L
def rmat(X):
    s=(X*X).sum(1); R2=s[:,None]+s[None]-2*X@X.T; np.maximum(R2,0,out=R2); r=np.sqrt(R2); return r
def stress(X,D,W):
    r=rmat(X); e=r-D; np.fill_diagonal(e,0); return 0.5*(W*e*e).sum()
class Prob:
    def __init__(s,D,g):
        s.D=D; s.W=weights(D,g); s.N=len(D); s.WD=s.W*D
        V=lap(s.W); J=np.ones((s.N,s.N))/s.N; s.Vp=np.linalg.inv(V+J)-J
        iu=np.triu_indices(s.N,1); s.Q=(s.W*D*D)[iu].sum()
    def smacof(s,X,iters=3000,tol=1e-10):
        prev=np.inf
        for it in range(iters):
            r=rmat(X); np.fill_diagonal(r,1); B=-s.WD/np.maximum(r,1e-12); np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1))
            X=s.Vp@(B@X)
            if it%20==0:
                F=stress(X,s.D,s.W)
                if prev-F<tol*F: break
                prev=F
        return X
    def fg(s,z,p):
        X=z.reshape(s.N,p); r=rmat(X); np.fill_diagonal(r,1); C=s.W*(1-s.D/np.maximum(r,1e-12)); np.fill_diagonal(C,0)
        e=r-s.D; np.fill_diagonal(e,0); F=0.5*(s.W*e*e).sum(); G=2*lap(C)@X; return F,G.ravel()
    def polish(s,X,maxiter=4000):
        p=X.shape[1]; res=minimize(s.fg,X.ravel(),args=(p,),jac=True,method='L-BFGS-B',options=dict(maxiter=maxiter,gtol=1e-9,ftol=1e-15,maxcor=30))
        X=res.x.reshape(s.N,p); return X-X.mean(0),res.fun
    def Lw(s,X):
        r=rmat(X); np.fill_diagonal(r,1); C=s.W*(1-s.D/r); np.fill_diagonal(C,0); return lap(C)
    def lam_perp(s,X):
        L=s.Lw(X); B=np.column_stack([np.ones(s.N),X]); Qb,_=np.linalg.qr(B); U=np.linalg.svd(np.eye(s.N)-Qb@Qb.T)[0][:,:s.N-B.shape[1]]
        return np.linalg.eigvalsh(U.T@L@U)[0]
