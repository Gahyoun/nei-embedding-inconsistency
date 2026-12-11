# lower-bound ingredients: (i) Gaussian diagonal identity for any m-point set, (ii) decay of |mu_hat|^2 for mu_1, mu_2, sphere
import numpy as np
from scipy.special import jv, gammaln
rng=np.random.default_rng(0)
# (i) int |mu_m^|^2 exp(-|xi|^2/R^2) dxi = pi^{p/2} R^p / m^2 sum_ij exp(-R^2|xi-xj|^2/4) >= pi^{p/2} R^p/m
for p in (2,3):
    X=rng.normal(size=(50,p)); R=3.0; m=len(X)
    exact=np.pi**(p/2)*R**p/m**2*np.exp(-R**2*((X[:,None]-X[None])**2).sum(-1)/4).sum()
    xi=rng.normal(scale=R/np.sqrt(2),size=(400000,p)); # MC: weight exp(-|xi|^2/R^2) = (pi R^2)^{p/2} * N(0,R^2/2)
    mc=(np.pi*R**2)**(p/2)*np.mean(np.abs(np.exp(1j*xi@X.T).mean(1))**2)
    print(f'p={p} diag identity exact {exact:.4f} MC {mc:.4f} bound {np.pi**(p/2)*R**p/m:.4f}')
# (ii) int |mu*^|^2 exp(-|xi|^2/R^2): growth in R  (p=2 projected sphere a=pi/2 -> log R ; p=3 sphere -> R ; p=4 sphere -> R)
def mu_hat(p,r):
    if p==1: return np.sinc(2*r/np.pi)  # uniform [-2,2]: sin(2r)/(2r)
    if p==2: a=np.pi/2; return np.sinc(a*r/np.pi)
    a=np.exp((p-1)*np.log(2)+2*gammaln(p/2)-0.5*np.log(np.pi)-gammaln(p-0.5)); nu=(p-2)/2
    return np.exp(gammaln(p/2))*(2/(a*r))**nu*jv(nu,a*r)
from scipy.integrate import quad
for p in (1,2,3,4):
    S=2*np.pi**(p/2)/np.exp(gammaln(p/2))
    vals=[S*quad(lambda r: mu_hat(p,r)**2*np.exp(-r*r/R**2)*r**(p-1),0,8*R,limit=2000)[0] for R in (10,40,160)]
    print(f'p={p}', np.round(vals,3), 'ratios', np.round(vals[1]/vals[0],2), np.round(vals[2]/vals[1],2))
