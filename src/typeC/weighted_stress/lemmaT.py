import numpy as np, sys
N0,N1=int(sys.argv[1]),int(sys.argv[2]); worst=(1,None); eq=0
for n in range(N0,N1):
    H=n//2; d=np.arange(1,H+1); m=np.where(2*d==n,1.0,2.0); x=np.pi*d/n
    P1=np.cumsum(m*np.sin(x)**2)
    for q in range(2,H+1):
        Pq=np.cumsum(m*np.sin(q*x)**2); rho=np.sin(q*x)**2/np.sin(x)**2
        sufmax=np.maximum.accumulate(rho[::-1])[::-1]
        gap=(Pq[:-1]-sufmax[1:]*P1[:-1])/P1[:-1]
        if len(gap):
            g=gap.min()
            if g<worst[0]: worst=(g,(n,q,int(gap.argmin())+1))
            if g<1e-9: eq+=1
print(N0,N1,"min relative gap",worst,"near-equality cases",eq)
