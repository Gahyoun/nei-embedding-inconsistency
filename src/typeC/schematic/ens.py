import numpy as np, networkx as nx, json, sys
from scipy.optimize import minimize
rng=np.random.default_rng(20261209)
def Dmat(G):
    nodes=sorted(G.nodes(),key=str); idx={v:i for i,v in enumerate(nodes)}; n=len(nodes); D=np.zeros((n,n))
    for s,dd in nx.shortest_path_length(G,weight='weight'):
        for t,v in dd.items(): D[idx[s],idx[t]]=v
    return D
def F_g(x,D,p):
    n=len(D); X=x.reshape(n,p); diff=X[:,None,:]-X[None,:,:]; d=np.sqrt((diff**2).sum(-1))+np.eye(n)
    r=(d-D)*(1-np.eye(n)); return (r**2).sum()/2,(2*(r/d)[:,:,None]*diff).sum(1).ravel()
def run(D,p):
    n=len(D); X=rng.normal(size=(n,p))
    for _ in range(300):
        d=np.sqrt(((X[:,None,:]-X[None,:,:])**2).sum(-1)); B=-np.where(d>1e-12,D/np.where(d>0,d,1),0); np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1)); X=B@X/n
    o=minimize(F_g,X.ravel(),args=(D,p),jac=True,method='L-BFGS-B',options={'gtol':1e-12,'ftol':1e-18,'maxiter':20000})
    X=o.x.reshape(n,p); d=np.sqrt(((X[:,None,:]-X[None,:,:])**2).sum(-1)); return o.fun,d
def nei(T,wts=None):
    T=np.array(T); iu=np.triu_indices(T.shape[1],1); v=T[:,iu[0],iu[1]]
    w=np.ones(len(v))/len(v) if wts is None else np.array(wts)/np.sum(wts)
    m=(w[:,None]*v).sum(0); var=(w[:,None]*(v-m)**2).sum(0); return float(np.mean(var/m**2))
def Finf(D):
    n=len(D); best=np.inf
    for _ in range(20):
        f,d=run(D,n-1); best=min(best,f)
    return best
def ratio(D,T,wts=None):
    T=np.array(T); iu=np.triu_indices(len(D),1); v=T[:,iu[0],iu[1]]; dd=D[iu]
    w=np.ones(len(v))/len(v) if wts is None else np.array(wts)/np.sum(wts)
    mu=(w[:,None]*v).sum(0); m2=(w[:,None]*v**2).sum(0); k2=m2/mu**2-1
    Fs=((v-dd)**2).sum(1); Fbar=(w*Fs).sum(); Q=(dd**2).sum()
    rhs=(dd*mu*np.sqrt(1+k2)).sum()/(dd*mu).sum(); scale=(dd*v).sum(1)/(v**2).sum(1)
    return Q,Fbar,rhs,float(np.max(np.abs(scale-1)))
cases={'K5':nx.complete_graph(5),'C6':nx.cycle_graph(6),'K1,5':nx.star_graph(5),'K3,3':nx.complete_bipartite_graph(3,3),
 'K2,2,2':nx.complete_multipartite_graph(2,2,2),'Q3':nx.hypercube_graph(3),'grid3x3':nx.grid_2d_graph(3,3),'P7+(0,4)':nx.path_graph(7)}
cases['P7+(0,4)'].add_edge(0,4)
R=int(sys.argv[1]) if len(sys.argv)>1 else 1000
out=[]
for nm,G in cases.items():
    nx.set_edge_attributes(G,1.0,'weight'); D=Dmat(G); Fi=Finf(D)
    for p in (1,2):
        res=[run(D,p) for _ in range(R)]; Fs=np.array([r[0] for r in res]); Fmin=Fs.min()
        gsi=[i for i in range(R) if Fs[i]<=Fmin*(1+1e-7)+1e-10]
        tabs={}; 
        for i in gsi: tabs.setdefault(tuple(np.round(res[i][1],5).ravel()),[]).append(i)
        T=[res[v[0]][1] for v in tabs.values()]; cnt=[len(v) for v in tabs.values()]
        I_u=nei(T); I_b=nei(T,cnt); I_r=nei([r[1] for r in res])
        row=dict(graph=nm,p=p,R=R,F_p=float(Fmin),hit_gs=len(gsi)/R,n_tables=len(T),I_uniform=I_u,I_basin=I_b,I_restart=I_r,
                 basin_cv=float(np.std(cnt)/np.mean(cnt)) if len(cnt)>1 else 0.0,F_inf=float(Fi))
        if len(T)>1:
            Q,Fbar,rhs,sc=ratio(D,T); eta=np.sqrt((Q-Fi)/(Q-Fbar))
            row.update(eta=float(eta),rhs=float(rhs),capture=float((rhs-1)/(eta-1)),scale_resid=sc,
                       gap_ratio=float((Fmin-Fi)/(Q-Fmin)))
        out.append(row); print(row,flush=True)
json.dump(out,open('ens.json','w'),indent=1)
