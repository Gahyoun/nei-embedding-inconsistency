# maximize E|X-Y| s.t. E|X|^2=1 over rotation-invariant measures in R^2 (rings), Frank-Wolfe on the concave QP
import numpy as np
from scipy.special import ellipe
R=np.linspace(0,2.2,881)[1:]
def ringdist(r,s):  # mean distance between uniform points on circles r,s
    # E|r e^{i0}-s e^{it}| = (2/pi)(r+s) E(4rs/(r+s)^2)
    m=4*r*s/(r+s)**2
    return 2/np.pi*(r+s)*ellipe(np.clip(m,0,1))
K=ringdist(R[:,None],R[None,:])
# parametrize: maximize w'Kw subject to sum w=1, sum w r^2 = 1 -> use scale-free ratio: maximize (w'Kw)^2/(w'r2) ... instead minimize rho=E D^2/(E D)^2 = 2 sum w r^2/(w'Kw)^2
r2=R**2
w=np.ones_like(R)/len(R)
for it in range(20000):
    ED=w@K@w; M2=w@r2
    # gradient of log rho = log(2 M2) - 2 log ED
    g=r2/M2-2*2*(K@w)/ED
    j=np.argmin(g); d=-w; d[j]+=1
    # line search
    best=None
    for t in np.geomspace(1e-6,0.5,40):
        v=w+t*d; val=np.log(2*(v@r2))-2*np.log(v@K@v)
        if best is None or val<best[0]: best=(val,t)
    w=w+best[1]*d
ED=w@K@w; M2=w@r2; rho=2*M2/ED**2
print('rho',rho,'I',rho-1,'ED at M2=1',ED/np.sqrt(M2))
s=np.sqrt(1/M2); # scale to E r^2 =1
np.save('starinf/w2d.npy',np.c_[R*s,w])
# compare: projected sphere ED=pi/3*sqrt(3/2) ; uniform circle 4/pi
print('proj sphere ED',np.pi/3*np.sqrt(1.5),'I',12/np.pi**2-1,' circle',4/np.pi,'I',np.pi**2/8-1)
c=np.cumsum(w); 
for q in [0.1,0.25,0.5,0.75,0.9,0.99]: print(q, (R*s)[np.searchsorted(c,q)])
