import json,numpy as np
from scipy.special import gammaln
def Il(p):
    if p==2: return 12/np.pi**2-1
    c=np.exp((p-1)*np.log(2)+2*gammaln(p/2)-0.5*np.log(np.pi)-gammaln(p-0.5)); return 2/c**2-1
def beta(p):
    if p==2: return 1-np.pi**2/12
    c=np.exp((p-1)*np.log(2)+2*gammaln(p/2)-0.5*np.log(np.pi)-gammaln(p-0.5)); return (c-1)**2
d=json.load(open('smacof_star.json'))
for p in (2,3,4):
    I=Il(p); J=4*I/(1+I); rows=[x for x in d if x['p']==p]
    m=np.array([x['m'] for x in rows],float); F=np.array([x['FQ'] for x in rows])*(2*m*m-m)
    r=(F-m*m/2*J)/m
    print(f'p={p} predicted b=beta-2={beta(p)-2:+.4f}  residual (F-m^2J/2)/m:',np.round(r,4))
    A=np.c_[np.ones_like(m),m**-.5]; co=np.linalg.lstsq(A,r,rcond=None)[0]; print('   fit b + c m^-1/2: b=%.4f c=%.3f'%tuple(co))
    A=np.c_[np.ones_like(m),1/m]; co=np.linalg.lstsq(A,r,rcond=None)[0]; print('   fit b + c/m     : b=%.4f c=%.3f'%tuple(co))
print('--- free exponent fits r = b + c m^-k')
from scipy.optimize import curve_fit
for p,k0 in ((2,.5),(3,.5),(4,1/3)):
    I=Il(p); J=4*I/(1+I); rows=[x for x in d if x['p']==p]
    m=np.array([x['m'] for x in rows],float); F=np.array([x['FQ'] for x in rows])*(2*m*m-m); r=(F-m*m/2*J)/m
    A=np.c_[np.ones_like(m),m**-k0]; co=np.linalg.lstsq(A,r,rcond=None)[0]
    po,pc=curve_fit(lambda m,b,c,k: b+c*m**-k, m, r, p0=[-1.8,2,.5])
    print(f'p={p} fixed k={k0:.3f}: b={co[0]:.4f} (pred {beta(p)-2:.4f}) | free: b={po[0]:.4f} k={po[2]:.3f}')
