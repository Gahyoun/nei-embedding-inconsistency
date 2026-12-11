import numpy as np, json, sys
from scipy.special import gammaln
rng=np.random.default_rng(1)
def target(m):
    n=m+1; D=2*np.ones((n,n)); D[0,:]=D[:,0]=1; np.fill_diagonal(D,0); return D
def stress(X,D):
    d=np.sqrt(((X[:,None]-X[None])**2).sum(-1)); iu=np.triu_indices(len(D),1); return ((d-D)[iu]**2).sum(), d
def smacof(D,p,it=6000,tol=1e-13):
    n=len(D); X=rng.normal(size=(n,p)); X-=X.mean(0); f0=np.inf
    for k in range(it):
        f,d=stress(X,D)
        with np.errstate(divide='ignore',invalid='ignore'): B=-np.where(d>0,D/d,0)
        np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1)); X=B@X/n
        if f0-f<tol*f: break
        f0=f
    return stress(X,D)[0],X
def Ilim(p):
    if p==1: return .5
    if p==2: return 12/np.pi**2-1
    c=np.exp((p-1)*np.log(2)+2*gammaln(p/2)-0.5*np.log(np.pi)-gammaln(p-0.5)); return 2/c**2-1
out=[]
for p in [2,3,4]:
    for m in [25,50,100,200,400]:
        D=target(m); Q=(D[np.triu_indices(m+1,1)]**2).sum()
        best=None
        for r in range(6 if m<=200 else 3):
            f,X=smacof(D,p)
            if best is None or f<best[0]: best=(f,X)
        f,X=best; L=X[1:]-X[0]; dl=np.sqrt(((L[:,None]-L[None])**2).sum(-1))[np.triu_indices(m,1)]
        I=dl.var()/dl.mean()**2; Il=Ilim(p)
        rec=dict(p=p,m=m,FQ=f/Q,FQlim=Il/(1+Il),I_leaf=I,Ilim=Il,center_off=float(np.linalg.norm(X[0]-X[1:].mean(0))),
                 R_leaf_mean=float(np.linalg.norm(L,axis=1).mean()))
        out.append(rec); print(json.dumps({k:(round(v,6) if isinstance(v,float) else v) for k,v in rec.items()}),flush=True)
json.dump(out,open('starinf/smacof_star.json','w'),indent=1)
