import numpy as np
from gcrit import setup, relax
bad=[]
for n in [12,16,20,24,30,40]:
    for k in range(2,n-1):
        D=setup(n,k); best=None
        for s in range(4):
            z,F,lp=relax(np.random.default_rng(s).standard_normal(2*n)*n/3,D,2.0,n)
            if best is None or F<best[1]: best=(z,F,lp)
        if best[2]<-1e-9: bad.append((n,k,best[2]))
    print(n,'done',flush=True)
print('gamma=2 planar not certified:',bad)
