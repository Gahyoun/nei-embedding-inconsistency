import numpy as np
# tail dominance: with P1 ~ u*sin^2(x), Pq ~ u*sin^2(qx) on k=1..n-1 (symmetric), need Pq stochastically <= P1 in d=min(k,n-k)
def check(n,u_of_d):
    k=np.arange(1,n); d=np.minimum(k,n-k); u=u_of_d(d.astype(float)) if True else 0; x=np.pi*k/n
    worst=np.inf
    for q in range(2,n//2+1):
        p1=u*np.sin(x)**2; pq=u*np.sin(q*x)**2; p1/=p1.sum(); pq/=pq.sum()
        # aggregate by d
        D=np.arange(1,n//2+1); a1=np.array([p1[d==j].sum() for j in D]); aq=np.array([pq[d==j].sum() for j in D])
        tail1=np.cumsum(a1[::-1])[::-1]; tailq=np.cumsum(aq[::-1])[::-1]
        worst=min(worst,(tail1-tailq)[1:].min() if len(D)>1 else np.inf)
    return worst
for g in [0,0.5,1,2,3,5]:
    print(g,[ (n,f"{check(n,lambda d:d**(-g)):.2e}") for n in [5,6,7,8,11,16,31,64,101]])
rng=np.random.default_rng(0); bad=0
for trial in range(3000):
    n=rng.integers(5,60); m=n//2
    inc=np.sort(rng.exponential(size=m))[::-1]; inc=np.cumsum(rng.exponential(size=m)[::-1])[::-1]  # decreasing positive
    if check(n,lambda d: inc[d.astype(int)-1])< -1e-12: bad+=1
print("random nonincreasing u violations:",bad)
