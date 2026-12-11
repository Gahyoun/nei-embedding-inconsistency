# (i) beta_p - I/(1+I) = (3/2)ED - 2E|X| and ED/E|X| (4/3 for p<=3, c_p for p>=3)
# (ii) center position: V(c) = E(|X-c|-1)^2 is minimised at c=0 for mu_p (needed for the lower bound)
import numpy as np
from scipy.special import gammaln
rng=np.random.default_rng(3)
def cp(p): return np.exp((p-1)*np.log(2)+2*gammaln(p/2)-0.5*np.log(np.pi)-gammaln(p-0.5))
def sample(p,N):
    if p<=2:
        u=rng.normal(size=(N,3)); u/=np.linalg.norm(u,axis=1)[:,None]; a=2 if p==1 else np.pi/2; return a*u[:,:p]
    u=rng.normal(size=(N,p)); u/=np.linalg.norm(u,axis=1)[:,None]; return cp(p)*u
for p in [1,2,3,4,5,8]:
    X=sample(p,400000); Y=sample(p,400000)
    ED=np.linalg.norm(X-Y,axis=1).mean(); EX=np.linalg.norm(X,axis=1).mean()
    I=(np.linalg.norm(X-Y,axis=1)**2).mean()/ED**2-1; beta=((np.linalg.norm(X,axis=1)-1)**2).mean()
    worst=np.inf
    for rad in np.linspace(0.02,3,40):
        c=np.zeros(p); c[0]=rad
        V=((np.linalg.norm(X-c,axis=1)-1)**2).mean(); worst=min(worst,V-beta)
    print(f'p={p} ED/E|X|={ED/EX:.4f}  beta-I/(1+I)={beta-I/(1+I):+.4f} (3/2)ED-2E|X|={1.5*ED-2*EX:+.4f}  min_c V(c)-V(0)={worst:+.4f}')
