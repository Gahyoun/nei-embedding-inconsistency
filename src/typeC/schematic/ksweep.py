import sys, json, time
N=int(sys.argv[1]); sys.argv=['x','30']
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'pc.py')).read().split("n=int(sys.argv[1])")[0])
n=N; kmax=int(np.floor((n-1-rho_c(n))/(1+rho_c(n)))); rows=[]; prev=None; t0=time.time()
for k in range(5,kmax+3):
    D=Dm(n,k,1.0); X2,F2=gs2(D,R=8,seeds=[prev] if prev is not None else []); prev=X2; lam,v=soft(X2,D)
    row=dict(k=k,L=n-1-k,rho=(n-1-k)/(k+1),lam=float(lam),F2=float(F2))
    if lam<-1e-9:
        best=(np.inf,None)
        for a in (0.3,1,3):
            X3,F3=polish(np.column_stack([X2,a*v*np.sqrt(n)*np.sqrt(-lam)]),D,newton=4)
            if F3<best[0]: best=(F3,X3)
        F3,X3=best; row.update(F3=float(F3),dF=float(F2-F3),alpha=float(tilt(X3,k)),m=float(oop(X3)))
    rows.append(row); print(row,flush=True)
json.dump(dict(n=n,kmax_fit=kmax,rows=rows,sec=time.time()-t0),open(f'ks_{n}.json','w'),indent=1)
