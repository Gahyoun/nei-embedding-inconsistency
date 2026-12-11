# p>=3: uniform sphere radius a=c_p (optimal scale a = E D_unit... ) ; check potential Phi(r) >= Phi(a) for all r
import numpy as np
from scipy.special import gammaln
from scipy.integrate import quad
def cp(p): return np.exp((p-1)*np.log(2)+2*gammaln(p/2)-0.5*np.log(np.pi)-gammaln(p-0.5))
def Edist(r,a,p):  # E|x-Y|, |x|=r, Y unif on sphere radius a in R^p
    f=lambda t: np.sqrt(r*r+a*a-2*r*a*np.cos(t))*np.sin(t)**(p-2)
    g=lambda t: np.sin(t)**(p-2)
    return quad(f,0,np.pi,limit=200)[0]/quad(g,0,np.pi)[0]
for p in [3,4,5,6,8,10,20]:
    c=cp(p); I=2/c**2-1
    a=c  # target 2: J(a)=2a^2-4ac+4 -> a*=c
    rs=np.r_[np.linspace(0,0.999,60),np.linspace(1.001,3,60)]*a
    Phi=np.array([r*r+a*a-4*Edist(r,a,p)+4 for r in rs]); P0=a*a+a*a-4*Edist(a,a,p)+4
    print(p,'c_p=%.6f I_p=%.6f 4pI=%.4f F/Q->%.6f  min(Phi-Phi_supp)=%.2e'%(c,I,4*p*I,I/(1+I),(Phi-P0).min()))
