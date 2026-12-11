import numpy as np, json, sys
from scipy.optimize import minimize
rng=np.random.default_rng(7)

def five(c,H=1.0):
    # vertices: 0 hub, 1-2-3-4 path, 1-4 cost c
    import itertools
    n=5; W=np.full((n,n),np.inf); np.fill_diagonal(W,0)
    for a,b,w in [(1,2,1),(2,3,1),(3,4,1),(1,4,c)]+[(0,v,H) for v in (1,2,3,4)]: W[a,b]=W[b,a]=w
    for k in range(n): W=np.minimum(W,W[:,[k]]+W[[k],:])
    return W
def wheel(k,H):
    n=k+1; D=np.zeros((n,n))
    for i in range(k):
        for j in range(k):
            s=abs(i-j); D[i,j]=min(s,k-s,2*H) if i!=j else 0
        D[i,k]=D[k,i]=H
    return D

def F_g(x,D,p):
    n=len(D); X=x.reshape(n,p); diff=X[:,None,:]-X[None,:,:]; d=np.sqrt((diff**2).sum(-1))+np.eye(n)
    r=(d-D)*(1-np.eye(n)); F=(r**2).sum()/2; g=(2*(r/d)[:,:,None]*diff).sum(1)
    return F,g.ravel()
def polish(X,D):
    n,p=X.shape; x=X.ravel()
    for _ in range(3):
        o=minimize(F_g,x,args=(D,p),jac=True,method='L-BFGS-B',options={'gtol':1e-15,'ftol':1e-20,'maxiter':20000}); x=o.x
        # Newton steps with FD Hessian
        for _ in range(8):
            g=F_g(x,D,p)[1]; h=1e-6; Hs=np.zeros((len(x),len(x)))
            for i in range(len(x)):
                e=np.zeros(len(x)); e[i]=h; Hs[:,i]=(F_g(x+e,D,p)[1]-F_g(x-e,D,p)[1])/(2*h)
            Hs=(Hs+Hs.T)/2; w,V=np.linalg.eigh(Hs); keep=w>1e-7
            if (w<-1e-7).any(): break
            step=V[:,keep]@((V[:,keep].T@g)/w[keep]); x=x-step
            if np.abs(step).max()<1e-14: break
    return x.reshape(n,p), F_g(x,D,p)[0]
def gs(D,p,R=80,seeds=()):
    n=len(D); best=(np.inf,None)
    starts=[rng.normal(size=(n,p))*D.mean() for _ in range(R)]+list(seeds)
    for X in starts:
        for _ in range(300):
            d=np.sqrt(((X[:,None,:]-X[None,:,:])**2).sum(-1)); B=-np.where(d>1e-12,D/np.where(d>0,d,1),0); np.fill_diagonal(B,0); np.fill_diagonal(B,-B.sum(1)); X=B@X/n
        o=minimize(F_g,X.ravel(),args=(D,p),jac=True,method='L-BFGS-B',options={'gtol':1e-12,'maxiter':5000})
        if o.fun<best[0]-1e-12: best=(o.fun,o.x.reshape(n,p))
    X,F=polish(best[1],D); return X,F
def Lw(X,D):
    n=len(D); d=np.sqrt(((X[:,None,:]-X[None,:,:])**2).sum(-1)); W=1-D/np.where(d>0,d,1); np.fill_diagonal(W,0)
    L=np.diag(W.sum(1))-W; return np.linalg.eigh(L)
def oop(X):  # out-of-plane rms (3rd principal axis)
    Y=X-X.mean(0); s=np.linalg.svd(Y,compute_uv=False); return s[-1]/np.sqrt(len(X))

def scan(name,Dfun,mu_c,sign,deltas,stable=(1e-2,1e-3)):
    out={'name':name,'mu_c':mu_c,'rows':[]}
    X2c,F2c=gs(Dfun(mu_c),2,R=60); w,V=Lw(X2c,Dfun(mu_c))
    # soft modes: eigenvalues not belonging to span(1,X)
    P=np.column_stack([np.ones(len(X2c)),X2c-X2c.mean(0)]); Q,_=np.linalg.qr(P)
    Lc=V@np.diag(w)@V.T; C=np.eye(len(X2c))-Q@Q.T; wc,Vc=np.linalg.eigh(C@Lc@C)
    # drop the 3 gauge zeros (from Q) : pick eigvecs orthogonal to Q
    cand=[(wc[i],Vc[:,i]) for i in range(len(wc)) if np.linalg.norm(Q.T@Vc[:,i])<1e-6]
    cand.sort(key=lambda t:t[0]); out['soft_eigs_at_c']=[float(c[0]) for c in cand[:3]]
    for dl in deltas:
        mu=mu_c-sign*dl; D=Dfun(mu)
        X2,F2=gs(D,2,R=40,seeds=[X2c]); wl,Vl=Lw(X2,D)
        P=np.column_stack([np.ones(len(X2)),X2-X2.mean(0)]); Q,_=np.linalg.qr(P)
        L=Vl@np.diag(wl)@Vl.T; C=np.eye(len(X2))-Q@Q.T; ww,VV=np.linalg.eigh(C@L@C)
        k=[i for i in range(len(ww)) if np.linalg.norm(Q.T@VV[:,i])<1e-6]; lam=ww[k[0]]; v=VV[:,k[0]]
        seeds=[np.column_stack([X2,a*v]) for a in (0.3*np.sqrt(dl),np.sqrt(dl),3*np.sqrt(dl))]
        X3,F3=gs(D,3,R=20,seeds=seeds)
        out['rows'].append(dict(delta=dl,mu=mu,lam=float(lam),F2=F2,F3=F3,dF=F2-F3,m=float(oop(X3)),hub_h=None))
        print(name,out['rows'][-1],flush=True)
    for dl in stable:
        mu=mu_c+sign*dl; D=Dfun(mu); X2,F2=gs(D,2,R=40,seeds=[X2c]); X3,F3=gs(D,3,R=150)
        out.setdefault('stable',[]).append(dict(delta=dl,F2=F2,F3=F3,diff=F2-F3)); print(name,'stable',out['stable'][-1],flush=True)
    r=out['rows']; d=np.log([x['delta'] for x in r])
    out['slope_m']=float(np.polyfit(d,np.log([x['m'] for x in r]),1)[0])
    out['slope_dF']=float(np.polyfit(d,np.log([x['dF'] for x in r]),1)[0])
    out['slope_lam']=float(np.polyfit(d,np.log([-x['lam'] for x in r]),1)[0])
    out['B_inv']=[x['lam']**2/(4*x['dF']) for x in r]
    # direct quartic at mu_c: F_eff(s) with z = s*v + w, w orth to (1,v); X in-plane free
    D=Dfun(mu_c); n=len(D); v=cand[0][1]; v=v/np.linalg.norm(v)
    Bq=np.column_stack([np.ones(n)/np.sqrt(n),v]); Qf,_=np.linalg.qr(Bq,mode='complete'); Wb=Qf[:,2:]
    def Feff(s,x0):
        def f(y):
            X=y[:2*n].reshape(n,2); z=s*v+Wb@y[2*n:]; Z=np.column_stack([X,z])
            F,g=F_g(Z.ravel(),D,3); g=g.reshape(n,3); return F,np.concatenate([g[:,:2].ravel(),Wb.T@g[:,2]])
        o=minimize(f,x0,jac=True,method='L-BFGS-B',options={'gtol':1e-15,'ftol':1e-22,'maxiter':50000}); return o.fun,o.x
    x0=np.concatenate([X2c.ravel(),np.zeros(n-2)]); ss=np.array([0.02,0.03,0.04,0.06,0.08]); fe=[]
    for s in ss: Fv,x0=Feff(s,x0); fe.append(Fv-F2c)
    fe=np.array(fe); A=np.vstack([ss**2,ss**4,ss**6]).T; coef=np.linalg.lstsq(A,fe,rcond=None)[0]
    out['direct']=dict(s=ss.tolist(),dF=fe.tolist(),a2=float(coef[0]),B=float(coef[1]),c6=float(coef[2]))
    print(name,{k:out[k] for k in ['soft_eigs_at_c','slope_m','slope_dF','slope_lam','direct']},'B_inv',out['B_inv'],flush=True)
    return out

dl=[3e-2,1e-2,3e-3,1e-3,3e-4,1e-4]
R=[]
R.append(scan('5v H=1, c->c*',lambda c:five(c),1.873842993048079,+1,dl))
R.append(scan('W5, H->Hc',lambda H:wheel(5,H),0.98310431,-1,dl))
R.append(scan('W6, H->Hc',lambda H:wheel(6,H),1.1160254,-1,dl))
R.append(scan('W6, H->1 (rim m=2)',lambda H:wheel(6,H),1.0,+1,dl))
json.dump(R,open('landau.json','w'),indent=1,default=float)
