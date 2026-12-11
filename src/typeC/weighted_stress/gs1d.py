import numpy as np, networkx as nx, itertools, sys, json
def graphs():
    G={}
    def path_sc(n,k):
        g=nx.path_graph(n); g.add_edge(0,k); return g
    G['P8+(0,4)']=path_sc(8,4); G['P7+(0,2)']=path_sc(7,2)
    G['3x3 grid']=nx.convert_node_labels_to_integers(nx.grid_2d_graph(3,3))
    for n in (6,8,9): G[f'C{n}']=nx.cycle_graph(n)
    G['K2,2,2,2']=nx.complete_multipartite_graph(2,2,2,2)
    G['W7']=nx.wheel_graph(7)
    G['K3,3']=nx.complete_bipartite_graph(3,3)
    G['Petersen']=nx.petersen_graph()
    G['K2,5']=nx.complete_bipartite_graph(2,5)
    G['K4,4']=nx.complete_bipartite_graph(4,4)
    G['K1,5']=nx.star_graph(5); G['K1,7']=nx.star_graph(7)
    G['K8']=nx.complete_graph(8); G['K6']=nx.complete_graph(6)
    return G
def dist(g):
    n=g.number_of_nodes(); D=np.zeros((n,n))
    for i,dd in nx.all_pairs_shortest_path_length(g):
        for j,v in dd.items(): D[i,j]=v
    return D
def gs1d(D,W,tol=1e-9,chunk=200000):
    n=len(D); A=W*D
    L=np.diag(W.sum(1))-W; Lp=np.linalg.pinv(L)
    Q=(W*D*D)[np.triu_indices(n,1)].sum()
    best=-1; keep=[]
    perms=itertools.permutations(range(n))
    while True:
        P=np.array(list(itertools.islice(perms,chunk)))
        if len(P)==0: break
        R=np.empty_like(P); R[np.arange(len(P))[:,None],P]=np.arange(n)  # rank of vertex
        S=np.sign(R[:,:,None]-R[:,None,:])
        t=(A[None]*S).sum(2)
        val=np.einsum('bi,ij,bj->b',t,Lp,t)
        m=val.max()
        if m>best+tol:
            best=m; keep=[t[val>m-tol*max(1,abs(m))]]
        elif m>best-tol*max(1,abs(best)):
            keep.append(t[val>best-tol*max(1,abs(best))])
    T=np.vstack(keep); X=T@Lp  # Lp symmetric
    # dedupe distance tables
    tabs={}
    for x in X:
        r=np.abs(x[:,None]-x[None,:]); key=tuple(np.round(r[np.triu_indices(n,1)],7))
        tabs[key]=r
    return Q-best, list(tabs.values()), Q
def smacof_inf(D,W,restarts=12,iters=20000,seed=0):
    n=len(D); rng=np.random.default_rng(seed)
    V=np.diag(W.sum(1))-W; Vp=np.linalg.pinv(V)
    best=None
    for _ in range(restarts):
        X=rng.standard_normal((n,n-1))*D.mean()
        prev=np.inf
        for it in range(iters):
            r=np.sqrt(((X[:,None]-X[None])**2).sum(2)); np.fill_diagonal(r,1)
            B=-W*D/r; np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1))
            X=Vp@B@X
            if it%50==0:
                r=np.sqrt(((X[:,None]-X[None])**2).sum(2))
                F=(W*(r-D)**2)[np.triu_indices(n,1)].sum()
                if prev-F<1e-15*max(1,F): break
                prev=F
        r=np.sqrt(((X[:,None]-X[None])**2).sum(2))
        F=(W*(r-D)**2)[np.triu_indices(n,1)].sum()
        if best is None or F<best[0]: best=(F,X.copy())
    F,X=best; r=np.sqrt(((X[:,None]-X[None])**2).sum(2)); np.fill_diagonal(r,1)
    Om=W*(1-D/r); np.fill_diagonal(Om,0); Lw=np.diag(Om.sum(1))-Om
    ev=np.linalg.eigvalsh(Lw); Xc=X-X.mean(0); sv=np.linalg.svd(Xc,compute_uv=False)
    rank=int((sv>1e-6*sv[0]).sum())
    return F, ev.min(), rank
def analyze(name,g,gam):
    D=dist(g); n=len(D); W=np.where(D>0,D**(-gam) if gam else 1.0,0.0); np.fill_diagonal(W,0)
    F1,tabs,Q=gs1d(D,W)
    Rs=np.array(tabs); iu=np.triu_indices(n,1)
    r=Rs[:,iu[0],iu[1]]; mu=r.mean(0); var=r.var(0); k2=var/mu**2
    Igs=k2.mean()
    wd=(W*D)[iu]
    rhs=(wd*mu*np.sqrt(1+k2)).sum()/(wd*mu).sum()
    Finf,lmin,rank=smacof_inf(D,W)
    eta=np.sqrt((Q-Finf)/(Q-F1))
    return dict(graph=name,N=n,gamma=gam,ntab=len(tabs),F1=F1,Finf=Finf,Q=Q,Igs=Igs,eta=eta,rhs=rhs,
                capture=(rhs-1)/(eta-1) if eta>1+1e-12 else float('nan'),lmin_Lw=lmin,rank=rank)
if __name__=='__main__':
    gam=float(sys.argv[1]); only=sys.argv[2:] 
    out=[]
    for name,g in graphs().items():
        if only and name not in only: continue
        res=analyze(name,g,gam); out.append(res)
        print(json.dumps(res),flush=True)
