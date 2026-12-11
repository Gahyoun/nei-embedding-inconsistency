# check: H(rho)=E|x-Y| (unit sphere S^{p-1}, |x|=rho<1) = 2F1(-1/2,(1-p)/2;p/2;rho^2); f(1)=c_p; f'(1)=f(1)/4; f''<0 on [0,1]; Kelvin inequality
import numpy as np
from scipy.special import hyp2f1, gammaln
from scipy.integrate import quad
def H_quad(r,p):
    f=lambda t: np.sqrt(1+r*r-2*r*np.cos(t))*np.sin(t)**(p-2); g=lambda t: np.sin(t)**(p-2)
    return quad(f,0,np.pi,limit=200)[0]/quad(g,0,np.pi)[0]
def cp(p): return np.exp((p-1)*np.log(2)+2*gammaln(p/2)-0.5*np.log(np.pi)-gammaln(p-0.5))
x=np.linspace(0,1,201)
for p in [3,4,5,6,7,10,20,50]:
    e=max(abs(hyp2f1(-.5,(1-p)/2,p/2,r*r)-H_quad(r,p)) for r in [0,.3,.7,.95])
    f1=hyp2f1(-.5,(1-p)/2,p/2,1.0); fp1=(-.5)*((1-p)/2)/(p/2)*hyp2f1(.5,(3-p)/2,p/2+1,1.0)
    pref=(-.5)*(.5)*((1-p)/2)*((3-p)/2)/((p/2)*(p/2+1))
    g=hyp2f1(1.5,(5-p)/2,p/2+2,x)
    gap=f1*(3+x)/4-hyp2f1(-.5,(1-p)/2,p/2,x)
    print(f"p={p:2d} quad-err {e:.1e}  f(1)={f1:.6f} c_p={cp(p):.6f}  f'(1)/f(1)={fp1/f1:.6f}  prefactor {pref:+.4f}  min 2F1(3/2,..)={g.min():.4f}  min tangent gap={gap.min():.2e}")
