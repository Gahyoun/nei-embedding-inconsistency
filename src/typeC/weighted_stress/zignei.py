import numpy as np
from scipy.integrate import quad
from zig import cycD, word_order
def zigx(n,g):
    D=cycD(n); W=np.where(D>0,np.where(D>0,D,1)**(-g),0.0) if g>0 else (D>0)*1.0
    L=np.diag(W.sum(1))-W; A=W*D
    o=word_order(n,tuple([1]+[(i%2==0)*1 for i in range(n-2)][::1]))
    # ensure alternating: 1,0,1,0...
    o=word_order(n,tuple((i+1)%2 for i in range(n-1)))
    r=np.empty(n,int); r[o]=np.arange(n); t=(A*np.sign(r[:,None]-r[None])).sum(1)
    x=np.linalg.lstsq(L,t,rcond=None)[0]; assert np.all(np.diff(x[o])>0)
    return x
def nei_rot(x):
    n=len(x); tot=0; cnt=0
    for h in range(1,n//2+1):
        r=np.abs(x-np.roll(x,-h)); m=r.mean(); k2=r.var()/m**2
        mult = n if (2*h!=n) else n//2
        tot+=mult*k2; cnt+=mult
    return tot/cnt
for g in [0.0,1.0,2.0]:
    print("gamma",g,[ (n,round(nei_rot(zigx(n,g)),6)) for n in [8,16,32,64,128,256,512,1024]],flush=True)
# continuum gamma->0+ limit
def xi(k): return -(0.25-k*k) if k<=0.5 else 0.25-(1-k)**2
def X(u): u=u%1.0; return xi(2*min(u,1-u))
def mom(h,p): return quad(lambda u: abs(X(u+h)-X(u))**p,0,1,points=[0.25,0.5,0.75,(0.25-h)%1,(0.5-h)%1,(0.75-h)%1,(1-h)%1],limit=200)[0]
I=2*quad(lambda h: mom(h,2)/mom(h,1)**2-1,0,0.5,limit=200)[0]
print("continuum zigzag (gamma->0+) NEI limit:",I)
