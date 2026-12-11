import numpy as np
def lam(n,g):
    k=np.arange(1,n); d=np.minimum(k,n-k).astype(float); s=np.sin(np.pi*k/n); w=d**(-g)
    R=(w*d*s).sum()/(2*(w*s*s).sum()); om=w*(1-d/(2*R*s))
    q=np.arange(0,n//2+1)[:,None]
    return (om*(1-np.cos(2*np.pi*q*k/n))).sum(1), om
bad=[]
for g in np.linspace(0,6,61):
    for n in range(3,1200):
        L,om=lam(n,g)
        if n>=4 and L[2:].min()<=1e-14*abs(L).max(): bad.append((g,n,L[2:].min()))
        dif=np.diff(L[1:])
        if (dif< -1e-12).any() and len(bad)<0: pass
print("violations:",bad[:10], len(bad))
# monotone in q?
nm=0
for g in [0,1,2,3]:
    for n in [8,9,30,31,200,201]:
        L,om=lam(n,g); print(g,n,"monotone q>=1:",bool((np.diff(L[1:])>-1e-12).all()), "sign pattern of omega_k (k<=n/2):", ''.join('+' if x>0 else '-' for x in om[:n//2]))
