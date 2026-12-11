import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from core import *
F2={}
for l in open('res2.jsonl'):
    r=json.loads(l); F2[(r['fam'],int(r['N']),float(r['gamma']))]=r
def job(fam,N,g):
    t0=time.time(); G=make(fam,N,0); D=dist(G); P=Prob(D,g); n=P.N
    ref=F2[(fam,n,g)]; Finf=ref['F_P']; R=12
    iu=np.triu_indices(n,1); wd=(P.W*D)[iu]; out=[]
    for d in range(1,6):
        S1=np.zeros((n,n)); S2=np.zeros((n,n)); Fs=[]
        for a in range(R):
            X=np.random.default_rng(1000*d+a).uniform(size=(n,d))*np.sqrt(n)
            X=P.smacof(X,iters=1500,tol=1e-9); X,F=P.polish(X,maxiter=2500)
            r=rmat(X); S1+=r; S2+=r*r; Fs.append(F)
        mu=S1[iu]/R; var=np.maximum(S2[iu]/R-mu**2,0); k2=var/np.maximum(mu,1e-300)**2
        nei=float(k2.mean()); rhs=float((wd*mu*np.sqrt(1+k2)).sum()/(wd*mu).sum()); Fm=float(np.mean(Fs))
        Fcert=P.Q-(P.Q-Fm)*rhs**2; cert=float(max(0.0,(Fm-Fcert)/Fm))
        eta=float(np.sqrt((P.Q-Finf)/(P.Q-Fm))); act=(Fm-Finf)/Fm
        out.append(dict(fam=fam,N=n,gamma=g,d=d,Fmean=Fm,Fmin=float(min(Fs)),Finf=Finf,rank_inf=ref['rank_eff'],nei=nei,rhs=rhs,eta=eta,
                        cert=cert,actual=act,capture=(rhs-1)/(eta-1) if eta>1+1e-12 else None,cert_gap=float((Fm-Fcert)/(Fm-Finf)) if Fm>Finf else None))
    for o in out: o['sec']=round(time.time()-t0,1)
    return out
if __name__=='__main__':
    tasks=[l.split() for l in open(sys.argv[1])]; wid,nw=int(sys.argv[2]),int(sys.argv[3])
    for i,(fam,N,g) in enumerate(tasks):
        if i%nw!=wid: continue
        res=job(fam,int(N),float(g))
        with open(sys.argv[4],'a') as f:
            for o in res: f.write(json.dumps(o)+'\n')
        print(fam,N,g,res[0]['sec'],flush=True)
