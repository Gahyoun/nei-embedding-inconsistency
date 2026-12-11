# 2D K_{1,m}: best of R restarts; ring structure of leaf radii vs projected-sphere CDF; L_omega transverse spectrum; restart terminal spread
import numpy as np, json
rng=np.random.default_rng(7)
def target(m):
    n=m+1; D=2*np.ones((n,n)); D[0,:]=D[:,0]=1; np.fill_diagonal(D,0); return D
def dist(X): return np.sqrt(((X[:,None]-X[None])**2).sum(-1))
def smacof(D,p,it=20000,tol=1e-14):
    n=len(D); X=rng.normal(size=(n,p)); f0=np.inf
    for k in range(it):
        d=dist(X); iu=np.triu_indices(n,1); f=((d-D)[iu]**2).sum()
        with np.errstate(divide='ignore',invalid='ignore'): B=-np.where(d>0,D/d,0)
        np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1)); X=B@X/n
        if f0-f<tol*f: break
        f0=f
    d=dist(X); return ((d-D)[np.triu_indices(n,1)]**2).sum(),X
def rings(r,gap):
    o=np.sort(r); cut=np.where(np.diff(o)>gap)[0]; groups=np.split(o,cut+1); return [(round(float(g.mean()),4),len(g)) for g in groups]
out=[]
for m in [25,50,100,200,400]:
    D=target(m); R=24 if m<=100 else (10 if m==200 else 5)
    res=[smacof(D,2) for _ in range(R)]; Fs=np.array([f for f,_ in res]); i=Fs.argmin(); F,X=res[i]
    X=X-X[0]; r=np.linalg.norm(X[1:],axis=1)
    rg=rings(r,0.04)
    # projected-sphere prediction of ring occupation: CDF 1-sqrt(1-(r/a)^2), a=pi/2
    a=np.pi/2; edges=[0]+[ (rg[k][0]+rg[k+1][0])/2 for k in range(len(rg)-1)]+[10]
    cdf=lambda x: 1-np.sqrt(np.clip(1-(min(x,a)/a)**2,0,1))
    pred=[round(m*(cdf(edges[k+1])-cdf(edges[k])),1) for k in range(len(rg))]
    # L_omega transverse spectrum
    d=dist(X); n=m+1
    with np.errstate(divide='ignore',invalid='ignore'): W=np.where(d>0,1-D/d,0)
    L=-W; np.fill_diagonal(L,0); np.fill_diagonal(L,-L.sum(1))
    Bv=np.c_[np.ones(n),X]; Qb,_=np.linalg.qr(Bv); P=np.eye(n)-Qb@Qb.T
    ev=np.linalg.eigvalsh(P@L@P); ev=np.sort(ev); ev=ev[np.abs(ev)>1e-9] if True else ev
    neg=int((ev<-1e-8).sum())
    distinct=int((Fs<F*(1+1e-8)).sum())
    rec=dict(m=m,F=float(F),restarts=R,hits_best=distinct,F_spread=float((Fs.max()-F)/F),rings=rg,ring_pred=pred,n_neg_transverse=neg,
             lam_min=float(ev.min()),rmax=float(r.max()),inner_r=float(r.min()))
    out.append(rec); print(json.dumps(rec),flush=True)
json.dump(out,open('rings2d.json','w'),indent=1)
