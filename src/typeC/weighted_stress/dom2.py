import numpy as np
# multiplicity m_d = 2 except d=n/2 (=1). sigma_q(d)=sin^2(pi q d/n)
def test(n):
    H=n//2; d=np.arange(1,H+1); m=np.where(2*d==n,1.0,2.0); x=np.pi*d/n
    worstA=np.inf; worstB=np.inf
    s1=m*np.sin(x)**2; P1=np.cumsum(s1)
    for q in range(2,H+1):
        sq=m*np.sin(q*x)**2; Pq=np.cumsum(sq); rho=np.sin(q*x)**2/np.sin(x)**2
        pre=Pq/P1                                  # prefix mean of rho
        sufmax=np.maximum.accumulate(rho[::-1])[::-1]  # max_{j>=a+1}
        A=pre[:-1]-sufmax[1:]                       # pointwise sufficient condition
        worstA=min(worstA,A.min())
        B=pre[:-1]*np.sin(x[1:])**2-1/1  # crude 1/sin^2 bound -> pre*sin^2(x_{a+1})>=1
        worstB=min(worstB,B.min())
    return worstA,worstB
for n in list(range(5,40))+[64,101,256,513,1024]:
    a,b=test(n); 
    if a<1e-12 or n>40: print(n,f"pointwise={a:.3e} crude={b:.3e}")
