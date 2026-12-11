import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from core import *
def job(fam,N,g,seed=0):
    t0=time.time(); G=make(fam,N,seed); D=dist(G); P=Prob(D,g); n=P.N
    R=12 if n<=300 else 8
    S1=np.zeros((n,n)); S2=np.zeros((n,n)); Fs=[]; best=None
    for a in range(R):
        X=np.random.default_rng(100+a).uniform(size=(n,2))*np.sqrt(n)
        X=P.smacof(X,iters=1500,tol=1e-9); X,F=P.polish(X,maxiter=2500)
        r=rmat(X); S1+=r; S2+=r*r; Fs.append(F)
        if best is None or F<best[0]: best=(F,X)
    iu=np.triu_indices(n,1); mu=S1[iu]/R; var=np.maximum(S2[iu]/R-mu**2,0); k2=var/mu**2
    nei=float(k2.mean()); wd=(P.W*D)[iu]
    rhs=float((wd*mu*np.sqrt(1+k2)).sum()/(wd*mu).sum()); Fm=float(np.mean(Fs))
    Fcert=P.Q-(P.Q-Fm)*rhs**2; cert=max(0.0,(Fm-Fcert)/Fm)
    lp=float(P.lam_perp(best[1]))
    out=dict(fam=fam,N=n,M=G.number_of_edges(),gamma=g,diam=int(D.max()),Q=float(P.Q),R=R,F2=Fs,F2best=float(best[0]),
             F2mean=Fm,nei=nei,rhs=rhs,cert_reduction=cert,lam_perp=lp,lam_perp_rel=lp/float(np.abs(np.diag(P.Lw(best[1]))).max()))
    for Pdim in ((n-1) if n<=130 else 64,):
        X=np.column_stack([best[1],np.random.default_rng(7).standard_normal((n,Pdim-2))*1e-2*np.sqrt(n)])
        X=P.smacof(X,iters=3000,tol=1e-10); X,FP=P.polish(X,maxiter=4000)
        sv=np.linalg.svd(X,compute_uv=False); L=P.Lw(X); ev=np.linalg.eigvalsh(L)
        out.update(P_dim=Pdim,F_P=float(FP),rank_eff=int((sv>1e-3*sv[0]).sum()),sv=[float(v) for v in sv[:40]],
                   lmin_P=float(ev[0]),lmin_P_rel=float(ev[0]/np.abs(ev).max()),actual_reduction=float((Fm-FP)/Fm))
        eta=float(np.sqrt((P.Q-FP)/(P.Q-Fm))); out.update(eta=eta,capture=float((rhs-1)/(eta-1)) if eta>1+1e-12 else None)
    out['sec']=round(time.time()-t0,1); return out
if __name__=='__main__':
    tasks=[l.split() for l in open(sys.argv[1])]
    wid,nw=int(sys.argv[2]),int(sys.argv[3]); outf=sys.argv[4]
    for i,(fam,N,g) in enumerate(tasks):
        if i%nw!=wid: continue
        N=int(N) if N.isdigit() else N
        try: res=job(fam,N,float(g))
        except Exception as e: res=dict(fam=fam,N=str(N),gamma=g,error=repr(e))
        with open(outf,'a') as f: f.write(json.dumps(res)+'\n')
        print(fam,N,g,res.get('sec'),flush=True)
