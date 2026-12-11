import numpy as np, json, sys, time
from scipy.optimize import minimize, brentq
rng=np.random.default_rng(11)
def Dm(n,k,c):
    i=np.arange(n); I,J=np.meshgrid(i,i,indexing='ij')
    return np.minimum(np.abs(I-J),np.minimum(I+c+np.abs(k-J),np.abs(I-k)+c+J))
def F_g(x,D,p):
    n=len(D); X=x.reshape(n,p); df=X[:,None]-X[None]; d=np.sqrt((df**2).sum(-1))+np.eye(n)
    r=(d-D)*(1-np.eye(n)); return (r**2).sum()/2,(2*(r/d)[:,:,None]*df).sum(1).ravel()
def hess(X,D):
    n,p=X.shape; df=X[:,None]-X[None]; d=np.sqrt((df**2).sum(-1))+np.eye(n); u=df/d[:,:,None]
    r=(d-D)*(1-np.eye(n)); uu=u[:,:,:,None]*u[:,:,None,:]
    Bk=2*(uu+(r/d)[:,:,None,None]*(np.eye(p)-uu)); Bk[np.arange(n),np.arange(n)]=0
    H=-Bk.transpose(0,2,1,3).reshape(n*p,n*p)
    diag=Bk.sum(1)
    for i in range(n): H[i*p:(i+1)*p,i*p:(i+1)*p]=diag[i]
    return H
def polish(X,D,newton=6):
    n,p=X.shape
    o=minimize(F_g,X.ravel(),args=(D,p),jac=True,method='L-BFGS-B',options={'gtol':1e-13,'ftol':1e-22,'maxiter':100000}); x=o.x
    for _ in range(newton):
        g=F_g(x,D,p)[1]; H=hess(x.reshape(n,p),D); w,V=np.linalg.eigh(H)
        if w.min()<-1e-9: break
        keep=w>1e-9; step=V[:,keep]@((V[:,keep].T@g)/w[keep]); x=x-step
        if np.abs(step).max()<1e-14: break
    return x.reshape(n,p),F_g(x,D,p)[0]
def smacof(X,D,it=300):
    n=len(D)
    for _ in range(it):
        d=np.sqrt(((X[:,None]-X[None])**2).sum(-1)); B=-np.where(d>1e-12,D/np.where(d>0,d,1),0); np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1)); X=B@X/n
    return X
def gs2(D,R=30,seeds=()):
    n=len(D); best=(np.inf,None)
    for X in [rng.normal(size=(n,2))*D.mean() for _ in range(R)]+list(seeds):
        X=smacof(X,D); o=minimize(F_g,X.ravel(),args=(D,2),jac=True,method='L-BFGS-B',options={'gtol':1e-10,'maxiter':20000})
        if o.fun<best[0]-1e-10: best=(o.fun,o.x.reshape(n,2))
    return polish(best[1],D)
def soft(X,D):
    n=len(D); d=np.sqrt(((X[:,None]-X[None])**2).sum(-1)); W=1-D/np.where(d>0,d,1); np.fill_diagonal(W,0)
    L=np.diag(W.sum(1))-W; P=np.column_stack([np.ones(n),X-X.mean(0)]); Q,_=np.linalg.qr(P)
    C=np.eye(n)-Q@Q.T; w,V=np.linalg.eigh(C@L@C)
    k=[i for i in range(n) if np.linalg.norm(Q.T@V[:,i])<1e-6]; return w[k[0]],V[:,k[0]]
def tilt(X,k):
    Y=X[:k+1]-X[:k+1].mean(0); nu=np.linalg.svd(Y)[2][-1]
    T=X[k:]-X[k:].mean(0); t=np.linalg.svd(T)[2][0]; return np.degrees(np.arcsin(min(1,abs(t@nu))))
def oop(X): Y=X-X.mean(0); return np.linalg.svd(Y,compute_uv=False)[-1]/np.sqrt(len(X))
def rho_c(n): return 0.2846097-1.32867/n+29.3430/n**2
n=int(sys.argv[1]); k=int(np.floor((n-1-rho_c(n))/(1+rho_c(n)))); t0=time.time()
X1,F1=gs2(Dm(n,k,1.0),R=30); lam1,_=soft(X1,Dm(n,k,1.0))
Xb,Fb=gs2(Dm(n,k+1,1.0),R=30); lamb,_=soft(Xb,Dm(n,k+1,1.0))
print(n,k,'lam(c=1)',lam1,'lam(k+1)',lamb,flush=True)
cache={1.0:X1}
def lam_at(c):
    near=min(cache,key=lambda a:abs(a-c)); X,F=gs2(Dm(n,k,c),R=4,seeds=[cache[near]]); cache[c]=X; return soft(X,Dm(n,k,c))[0]
cs=[1.0]; ls=[lam1]; c=1.0
while ls[-1]<0: c+=0.05; cs.append(c); ls.append(lam_at(c))
cc=brentq(lam_at,cs[-2],cs[-1],xtol=1e-13)
Xc,Fc=gs2(Dm(n,k,cc),R=40,seeds=[cache[min(cache,key=lambda a:abs(a-cc))]])
print('c_c',cc,'lam at c_c (fresh restarts)',soft(Xc,Dm(n,k,cc))[0],flush=True)
rows=[]
for dl in [3e-2,1e-2,3e-3,1e-3,3e-4,1e-4]:
    c=cc-dl; D=Dm(n,k,c); X2,F2=gs2(D,R=10,seeds=[Xc]); lam,v=soft(X2,D)
    best=(np.inf,None)
    for a in (0.5,1,2):
        X3,F3=polish(np.column_stack([X2,a*np.sqrt(dl)*v*np.sqrt(n)]),D)
        if F3<best[0]: best=(F3,X3)
    F3,X3=best
    rows.append(dict(delta=dl,c=c,lam=float(lam),F2=float(F2),F3=float(F3),dF=float(F2-F3),alpha=float(tilt(X3,k)),m=float(oop(X3))))
    print(rows[-1],flush=True)
stab=[]
for dl in [1e-3,1e-2]:
    c=cc+dl; D=Dm(n,k,c); X2,F2=gs2(D,R=10,seeds=[Xc]); _,v=soft(X2,D)
    X3,F3=polish(np.column_stack([X2,0.1*v*np.sqrt(n)]),D); stab.append(dict(delta=-dl,F2=float(F2),F3=float(F3),diff=float(F2-F3),m=float(oop(X3))))
    print('stable',stab[-1],flush=True)
d=np.log([r['delta'] for r in rows])
fit=lambda y:float(np.polyfit(d,np.log(y),1)[0])
res=dict(n=n,k=k,L=n-1-k,rho=(n-1-k)/(k+1),lam_c1=float(lam1),lam_kp1=float(lamb),c_c=cc,rows=rows,stable=stab,
         slope_alpha=fit([r['alpha'] for r in rows]),slope_m=fit([r['m'] for r in rows]),slope_dF=fit([r['dF'] for r in rows]),
         slope_dF_alpha=float(np.polyfit(np.log([r['alpha'] for r in rows]),np.log([r['dF'] for r in rows]),1)[0]),
         B_inv=[r['lam']**2/(4*r['dF']) for r in rows],sec=time.time()-t0)
print({k_:res[k_] for k_ in ['n','k','c_c','slope_alpha','slope_m','slope_dF','slope_dF_alpha','sec']},flush=True)
json.dump(res,open(f'pc_{n}.json','w'),indent=1)
