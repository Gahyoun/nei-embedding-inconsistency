# basin hopping for 2D K_{1,m}: perturb (move k leaves to random positions drawn from mu_2, or jitter), relax with L-BFGS (analytic grad), accept if lower
import numpy as np, json, sys, glob, time
from scipy.optimize import minimize
m=int(sys.argv[1]); H=int(sys.argv[2]); seed=int(sys.argv[3]); n=m+1; start=sys.argv[4] if len(sys.argv)>4 else 'big'
rng=np.random.default_rng(seed)
D=2*np.ones((n,n)); D[0,:]=D[:,0]=1; np.fill_diagonal(D,0); iu=np.triu_indices(n,1)
def fg(z):
    X=z.reshape(n,2); diff=X[:,None]-X[None]; d=np.sqrt((diff**2).sum(-1)); np.fill_diagonal(d,1)
    R=d-D; np.fill_diagonal(R,0); f=(R[iu]**2).sum()
    G=(2*R/d)[:,:,None]*diff; g=G.sum(1)
    return f, g.ravel()
def relax(X):
    r=minimize(fg,X.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=20000,ftol=1e-16,gtol=1e-11,maxcor=30))
    return r.fun, r.x.reshape(n,2)
best=None
if start=='big':
    for g in glob.glob(f'big2d_m{m}_s*.npy'):
        fb=min(json.load(open(g.replace('.npy','.json')))['F'])
        if best is None or fb<best[0]: best=(fb,np.load(g))
elif start=='random':
    best=(np.inf,rng.normal(size=(n,2)))
else:
    best=(np.inf,np.load(start))
f0,X0=relax(best[1]); print('start',best[0],'relaxed',f0,flush=True)
cur=(f0,X0); rec=[]; t0=time.time(); seen=[f0]
for h in range(H):
    X=cur[1].copy(); mode=rng.integers(3)
    if mode==0:   # move k leaves to fresh positions from mu_2
        k=rng.integers(1,6); idx=rng.choice(np.arange(1,n),k,replace=False)
        u=rng.normal(size=(k,3)); u/=np.linalg.norm(u,axis=1)[:,None]; X[idx]=X[0]+np.pi/2*u[:,:2]
    elif mode==1: # rotate one ring-like shell by a random angle
        r=np.linalg.norm(X[1:]-X[0],axis=1); r0=rng.choice(r); sel=1+np.where(np.abs(r-r0)<0.03)[0]
        th=rng.uniform(0,2*np.pi); c,s=np.cos(th),np.sin(th); Y=X[sel]-X[0]; X[sel]=X[0]+Y@np.array([[c,-s],[s,c]])
    else:         # global jitter
        X[1:]+=rng.normal(scale=0.05,size=(m,2))
    f,Xn=relax(X); seen.append(f)
    if f<cur[0]*(1-1e-13): cur=(f,Xn); print(h,'improved',f,'mode',mode,flush=True)
    if h%10==0: print(h,'cur',cur[0],'last',f,'t',round(time.time()-t0),flush=True)
np.save(f'hop2d_m{m}_s{seed}.npy',cur[1]); json.dump(dict(m=m,start=best[0],relaxed=f0,final=cur[0],hops=H,seen=seen),open(f'hop2d_m{m}_s{seed}.json','w'))
print('final',cur[0])
