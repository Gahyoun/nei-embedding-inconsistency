import numpy as np, sys, json
a=np.pi/2; cdf=lambda r: 1-np.sqrt(np.clip(1-(np.minimum(r,a)/a)**2,0,1))
for f in sys.argv[1:]:
    X=np.load(f); X=X-X[0]; m=len(X)-1; n=m+1
    D=2*np.ones((n,n)); D[0,:]=D[:,0]=1; np.fill_diagonal(D,0)
    d=np.sqrt(((X[:,None]-X[None])**2).sum(-1)); F=((d-D)[np.triu_indices(n,1)]**2).sum()
    r=np.sort(np.linalg.norm(X[1:],axis=1)); gaps=np.diff(r); out=[]
    for thr in (0.02,0.04):
        cut=np.where(gaps>thr)[0]; mids=(r[cut]+r[cut+1])/2; out.append((len(cut), float(np.abs((cut+1)/m-cdf(mids)).max()) if len(cut) else None))
    with np.errstate(divide='ignore',invalid='ignore'): W=np.where(d>0,1-D/d,0)
    L=-W; np.fill_diagonal(L,0); np.fill_diagonal(L,-L.sum(1)); Q,_=np.linalg.qr(np.c_[np.ones(n),X]); P=np.eye(n)-Q@Q.T
    ev=np.linalg.eigvalsh(P@L@P); neg=int((ev<-1e-8).sum())
    emp=np.arange(1,m+1)/m; c=cdf(r); KS=float(np.max(np.maximum(np.abs(emp-c),np.abs(emp-1/m-c))))
    print(json.dumps(dict(f=f,m=m,F=F,rings02=out[0],rings04=out[1],KS=KS,neg=neg,of=m-2,centroid_off=float(np.linalg.norm(X[1:].mean(0))))))
