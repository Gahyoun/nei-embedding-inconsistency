from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import root
from scipy.spatial.distance import pdist


def rotation(x):
    return (-x[:,::-1]*[1.,-1.]).ravel()


def rigid_free(x):
    n=len(x)
    T=np.c_[np.tile([1.,0.],n),np.tile([0.,1.],n),rotation(x)]
    return np.linalg.qr(T,mode='complete')[0][:,3:]


def matrix(n,i,j,blocks):
    H=np.zeros((n,n,2,2))
    H[i,j]=H[j,i]=-blocks
    idx=np.arange(n)
    H[idx,idx]=-H.sum(axis=1)
    return H.transpose(0,2,1,3).reshape((2*n,2*n))


class StressSlice:
    def __init__(self,x,d,active,indices,wref):
        self.x=x
        self.n=len(x)
        self.Z=rigid_free(x)
        self.k=self.Z.shape[1]
        self.d=d
        self.i,self.j=indices
        self.active=active.astype(float)
        self.wref=wref

    def reduced(self,y,w,v=None):
        Z,n,i,j=self.Z,self.n,self.i,self.j
        x=self.x+(Z@y).reshape(n,2)
        d=self.d+(w-self.wref)*self.active
        dx=x[i]-x[j]
        r=np.maximum(np.linalg.norm(dx,axis=1),1e-10)
        u=dx/r[:,None]
        P=np.eye(2)-u[:,:,None]*u[:,None,:]
        force=2*(r-d)[:,None]*u
        g=np.zeros_like(x)
        np.add.at(g,i,force)
        np.add.at(g,j,-force)
        H=Z.T@matrix(n,i,j,2*(np.eye(2)-(d/r)[:,None,None]*P))@Z
        if v is None:
            return Z.T@g.ravel(),H,x
        vel=(Z@v).reshape(n,2)
        q=vel[i]-vel[j]
        along=np.sum(u*q,axis=1)
        lateral=q-along[:,None]*u
        dH=(2*d/r**2)[:,None,None]*(along[:,None,None]*P+lateral[:,:,None]*u[:,None,:]+u[:,:,None]*lateral[:,None,:])
        D3=Z.T@matrix(n,i,j,dH)@Z
        Hw=Z.T@matrix(n,i,j,(-2*self.active/r)[:,None,None]*P)@Z
        gw=np.zeros_like(x)
        dw=-2*self.active[:,None]*u
        np.add.at(gw,i,dw)
        np.add.at(gw,j,-dw)
        return Z.T@g.ravel(),H,D3,Z.T@gw.ravel(),Hw@v,x


def solve_fold(x,Dpairs,effect,wref,bounds,indices):
    active=effect>wref
    d=Dpairs-np.maximum(effect-wref,0.)
    S=StressSlice(x,d,active,indices,wref)
    k=S.k
    z=np.zeros(k)
    _,H,_=S.reduced(z,wref)
    values,v=eigh(H,subset_by_index=(0,1))
    if values[0]<-1e-5 or values[1]<1e-6:
        return None
    guess=np.r_[z,v[:,0],wref]

    def augmented(r):
        y,q,w=r[:k],r[k:2*k],r[-1]
        g,H,D3,gw,hw,_=S.reduced(y,w,q)
        J=np.zeros((2*k+1,2*k+1))
        J[:k,:k]=H
        J[:k,-1]=gw
        J[k:2*k,:k]=D3
        J[k:2*k,k:2*k]=H
        J[k:2*k,-1]=hw
        J[-1,k:2*k]=2*q
        return np.r_[g,H@q,q@q-1.],J

    attempt=root(augmented,guess,jac=True,tol=1e-10,options={'maxfev':100})
    y,q,w=attempt.x[:k],attempt.x[k:2*k],float(attempt.x[-1])
    error=np.max(np.abs(augmented(attempt.x)[0]))
    kinks=np.unique(np.r_[bounds,effect[(effect>bounds[0])&(effect<bounds[1])]])
    margin=np.min(np.abs(kinks-w))
    if (error>1e-7 or not bounds[0]<w<bounds[1] or margin<1e-6
        or not np.array_equal(effect>w,active)):
        return None
    g,H,D3,gw,_,X=S.reduced(y,w,q)
    eig=np.linalg.eigvalsh(H)
    a,b=float(gw@q),float(q@D3@q)
    strain=np.linalg.norm(pdist(X)-pdist(x))/np.linalg.norm(Dpairs)
    if eig[1]<1e-5 or abs(eig[0])>1e-6 or abs(a)<1e-5 or abs(b)<1e-5 or strain>.1 or np.min(pdist(X))<1e-6:
        return None
    # At a simple fold, y=±sqrt(-2a Δw/b) q gives both branches.
    direction=int(-np.sign(a*b))
    step=min(1e-4,margin/5)
    confirmations=[]
    for mag in (step,step/3):
        cost=w+direction*mag
        signs=[]
        for sign in (np.sign(b),-np.sign(b)):
            z0=y+sign*np.sqrt(-2*a*(cost-w)/b)*q
            def stationarity(z):
                g,H,_=S.reduced(z,cost)
                return g,H
            r=root(stationarity,z0,jac=True,tol=1e-10,options={'maxfev':80})
            g,H,_=S.reduced(r.x,cost)
            e=np.linalg.eigvalsh(H)
            if np.max(np.abs(g))>1e-7 or e[0]*sign*b<=1e-7 or e[1]<1e-5:
                return None
            signs.append(float(e[0]))
        confirmations.append(dict(w=cost,stable=signs[0],saddle=signs[1]))
    mode=(S.Z@q).reshape(len(X),2)
    sd=Dpairs-np.maximum(effect-w,0.)
    return dict(w=w,curvature=eig[:3].tolist(),eta=float(np.linalg.norm(Dpairs-sd)/np.linalg.norm(Dpairs)),
                stress=float(np.sum((pdist(X)-sd)**2)),residual=float(error),a=a,b=b,active=int(active.sum()),
                distance_to_kink=float(margin),stable_side=direction,from_w=float(wref),from_eigenvalues=values.tolist(),
                branch_verification=confirmations,from_distance=float(strain),positions=X.tolist(),mode=mode.tolist())
