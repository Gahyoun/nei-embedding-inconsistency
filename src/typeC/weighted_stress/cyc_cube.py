import numpy as np
from math import comb
def cycle(n,g):
    k=np.arange(1,n); d=np.minimum(k,n-k).astype(float); s=np.sin(np.pi*k/n); w=d**(-g)
    R=(w*d*s).sum()/(2*(w*s*s).sum())
    om=w*(1-d/(2*R*s))
    q=np.arange(0,n//2+1)
    Lam=np.array([(om*(1-np.cos(2*np.pi*qq*k/n))).sum() for qq in q])
    return R,Lam
print("cycle: min_{q>=2} Lambda_q (sign of out-of-plane/inplane-transverse curvature)")
for g in [0,0.5,1,1.5,2,2.5,3,4]:
    out=[]
    for n in [4,5,6,7,8,10,16,32,64,128,512,2048]:
        R,L=cycle(n,g)
        out.append((n,round(L[1],12), L[2:].min() if n>=4 else None))
    print(g,[ (n,f"{m:.3g}") for n,_,m in out], "Lam1max",max(abs(o[1]) for o in out))
def cube(D,g):
    h=np.arange(1,D+1).astype(float); b=np.array([comb(D,int(x)) for x in h],float); w=h**(-g)
    a=(b*w*h**1.5).sum()/(b*w*h).sum()
    om=w*(1-np.sqrt(h)/a)
    # Krawtchouk K_h(s)
    def K(hh,s): return sum((-1)**j*comb(s,j)*comb(D-s,hh-j) for j in range(0,hh+1))
    lam=[ sum(om[i]*(b[i]-K(int(h[i]),s)) for i in range(D)) for s in range(0,D+1)]
    return a,np.array(lam)
print("hypercube: Walsh eigenvalues lam_s (s=0..D); lam_1 should be 0")
for g in [0,1,2,3]:
    for D in [2,3,4,5,6,8,10,14,20]:
        a,l=cube(D,g)
        print(g,D,f"a={a:.5f}",np.round(l,6))
