import numpy as np, itertools, networkx as nx, json, sys
from scipy.optimize import minimize
rng=np.random.default_rng(20261209)

def Dmat(G):
    n=G.number_of_nodes(); nodes=sorted(G.nodes()); idx={v:i for i,v in enumerate(nodes)}
    D=np.zeros((n,n))
    for s,dd in nx.shortest_path_length(G,weight='weight'):
        for t,v in dd.items(): D[idx[s],idx[t]]=v
    return D

def stress(X,D):
    d=np.sqrt(((X[:,None,:]-X[None,:,:])**2).sum(-1)); iu=np.triu_indices(len(D),1)
    return ((d-D)[iu]**2).sum()

def Lw(X,D):
    n=len(D); d=np.sqrt(((X[:,None,:]-X[None,:,:])**2).sum(-1))
    if np.min(d+np.eye(n)*9)<1e-9: return None
    W=1-D/np.where(d>0,d,1); np.fill_diagonal(W,0)
    L=np.diag(W.sum(1))-W; return np.linalg.eigvalsh(L)

def nei(tables):
    T=np.array(tables); iu=np.triu_indices(T.shape[1],1); v=T[:,iu[0],iu[1]]
    m=v.mean(0); return float(np.mean(v.var(0)/m**2)) if len(T)>1 else 0.0

def gs_1d(D):
    n=len(D); best=-1; orders=[]
    for p in itertools.permutations(range(n)):
        if p[0]>p[-1]: continue   # reflection
        r=np.empty(n,int); r[list(p)]=np.arange(n)
        t=(D*np.sign(r[:,None]-r[None,:])).sum(1)
        if not np.all(np.diff(t[list(p)])>-1e-12): continue
        val=t@t
        if val>best+1e-9: best=val; orders=[t]
        elif abs(val-best)<=1e-9: orders.append(t)
    Q=(np.triu(D,1)**2).sum(); F=Q-best/n
    Xs=[(t/n)[:,None] for t in orders]
    tabs={}
    for X in Xs:
        d=np.abs(X-X.T); tabs[tuple(np.round(d,9).ravel())]=(d,X)
    return F,[v for v in tabs.values()]

def opt(D,p,restarts):
    n=len(D); iu=np.triu_indices(n,1)
    def f(x):
        X=x.reshape(n,p); diff=X[:,None,:]-X[None,:,:]; d=np.sqrt((diff**2).sum(-1))+np.eye(n)
        r=np.where(np.eye(n)>0,0,d-D); F=(r[iu]**2).sum()
        g=(2*(r/d)[:,:,None]*diff).sum(1)
        return F,g.ravel()
    res=[]
    for _ in range(restarts):
        X=rng.normal(size=(n,p))*D.mean()
        for _ in range(400):   # SMACOF
            d=np.sqrt(((X[:,None,:]-X[None,:,:])**2).sum(-1)); B=-np.where(d>1e-12,D/np.where(d>0,d,1),0); np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1)); X=B@X/n
        o=minimize(f,X.ravel(),jac=True,method='L-BFGS-B',options={'gtol':1e-13,'ftol':1e-16,'maxiter':5000})
        res.append((o.fun,o.x.reshape(n,p)))
    Fmin=min(r[0] for r in res); gs=[X for F,X in res if F<=Fmin*(1+1e-7)+1e-10]
    tabs={}
    for X in gs:
        d=np.sqrt(((X[:,None,:]-X[None,:,:])**2).sum(-1)); tabs.setdefault(tuple(np.round(d,5).ravel()),(d,X))
    return Fmin,list(tabs.values()),len(gs)

def analyze(name,D,ps=(1,2),restarts=300):
    out=[]
    for p in ps:
        if p==1 and len(D)<=10: F,tabs=gs_1d(D); src='exact'; hits=None
        else: F,tabs,hits=opt(D,p,restarts); src='num'
        I=nei([d for d,X in tabs])
        lams=[Lw(X,D) for d,X in tabs]
        lm=[None if l is None else float(l[0]) for l in lams]
        Fp1,_,_=opt(D,p+1,max(60,restarts//4))
        out.append(dict(graph=name,n=len(D),p=p,src=src,F_p=F,F_p1=Fp1,n_tables=len(tabs),I_gs=I,
            lam_min=None if all(x is None for x in lm) else min(x for x in lm if x is not None),collision=any(x is None for x in lm)))
        print(out[-1],flush=True)
    return out

def G_(edges,w=None):
    G=nx.Graph()
    for e in edges: G.add_edge(*e,weight=1.0)
    if w:
        for e,c in w.items(): G.add_edge(*e,weight=c)
    return G
def path_sc(n,k): G=nx.path_graph(n); G.add_edge(0,k); return G
def five(c,H=1.0):
    G=nx.Graph(); G.add_edge(1,2,weight=1);G.add_edge(2,3,weight=1);G.add_edge(3,4,weight=1);G.add_edge(1,4,weight=c)
    for v in (1,2,3,4): G.add_edge(0,v,weight=H)
    return G
def wheel(k,H=1.0):
    G=nx.cycle_graph(k); nx.set_edge_attributes(G,1.0,'weight')
    for v in range(k): G.add_edge('h',v,weight=H)
    G=nx.relabel_nodes(G,{v:(i) for i,v in enumerate(G.nodes())}); return G

cases=[
 ('P6',nx.path_graph(6)),('K5',nx.complete_graph(5)),('C5',nx.cycle_graph(5)),('C6',nx.cycle_graph(6)),
 ('P7+(0,2)',path_sc(7,2)),('P7+(0,4)',path_sc(7,4)),('K1,5',nx.star_graph(5)),('K3,3',nx.complete_bipartite_graph(3,3)),
 ('K2,2,2',nx.complete_multipartite_graph(2,2,2)),('Q3',nx.hypercube_graph(3)),('grid3x3',nx.grid_2d_graph(3,3)),
 ('W5 (H=1)',wheel(5,1.0)),('5v c=1.95',five(1.95)),('5v c=1.85',five(1.85)),
]
allr=[]
for nm,G in cases:
    for e in G.edges():
        G.edges[e].setdefault('weight',1.0)
    allr+=analyze(nm,Dmat(G))
D=np.array([[0,1,1.5],[1,0,1],[1.5,1,0]],float); allr+=analyze('triangle 1,1,3/2',D)
json.dump(allr,open('lw.json','w'),indent=1)
