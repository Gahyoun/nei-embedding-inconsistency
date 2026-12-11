import json,sys
import numpy as np
from scipy.linalg import cholesky, cho_solve, eigh
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from pre_compute import shortcut, case as small_case

class Stress:
    def __init__(self,d):
        self.d=d.copy()
        self.n=len(d)
        self.r=np.empty_like(d)
        self.w=np.empty_like(d)
        np.fill_diagonal(self.d,1.)
    def data(self,x):
        cdist(x,x,out=self.r)
        np.fill_diagonal(self.r,1)
        np.divide(self.d,self.r,out=self.w)
    def eval(self,v):
        x=v.reshape(self.n,-1)
        self.data(x)
        residual=self.r-self.d
        B=self.w@x-self.w.sum(axis=1)[:,None]*x
        grad=2*(self.n*(x-x.mean(axis=0))+B)
        return .5*np.dot(residual.ravel(),residual.ravel()),grad.ravel()
    def minimize(self,x,mm=32):
        n,p=x.shape
        x=x-x.mean(axis=0)
        for i in range(mm):
            self.data(x)
            x=(self.w.sum(axis=1)[:,None]*x-self.w@x)/n
        res=minimize(self.eval,x.ravel(),jac=True,method='L-BFGS-B',
                     options={'ftol':1e-15,'gtol':1e-8,'maxiter':1600,'maxcor':14})
        x=res.x.reshape(n,p)
        x-=x.mean(axis=0)
        return x
    def modes(self,x):
        self.data(x)
        n,p=x.shape
        L=self.w.copy()
        L.flat[::n+1]+=n-self.w.sum(axis=1)
        L-=1
        Q=np.linalg.qr(np.c_[np.ones(n),x],mode='reduced')[0]
        L+=2*n*(Q@Q.T)
        val,V=eigh(L,subset_by_index=[0,1],check_finite=False,overwrite_a=True,driver='evr')
        return val,V
    def Hessian(self,x):
        self.data(x)
        n,p=x.shape
        A=2*self.d/self.r**3
        H=np.empty((n*p,n*p),order='F')
        for k in range(p):
            for j in range(k,p):
                block=A*(x[:,k,None]-x[:,k])*(x[:,j,None]-x[:,j])
                if k==j:
                    block+=2*(1-self.w)
                block.flat[::n+1]=0
                h=-block
                h.flat[::n+1]=block.sum(axis=1)
                H[k*n:(k+1)*n,j*n:(j+1)*n]=h
                if j!=k:
                    H[j*n:(j+1)*n,k*n:(k+1)*n]=h
        rigid=[np.ones_like(x)*np.eye(p)[j] for j in range(p)]
        for k in range(p):
            for j in range(k+1,p):
                z=np.zeros_like(x)
                z[:,k]=x[:,j]
                z[:,j]=-x[:,k]
                rigid.append(z)
        Q=np.linalg.qr(np.stack([q.T.ravel() for q in rigid],axis=1),mode='reduced')[0]
        for a in Q.T:
            for j in range(p):
                H[j*n:(j+1)*n,:]+=n*np.outer(a[j*n:(j+1)*n],a)
        return cholesky(H,lower=True,check_finite=False,overwrite_a=True)
    def polish(self,x,steps):
        for _ in range(steps):
            f,g=self.eval(x.ravel())
            if np.max(abs(g))<2e-10:
                break
            try:
                H=self.Hessian(x)
            except np.linalg.LinAlgError:
                break
            delta=cho_solve((H,True),-g.reshape(x.shape).T.ravel(),check_finite=False).reshape(x.shape[1],self.n).T
            v=x+delta*min(1,1/max(.1,np.linalg.norm(delta)))
            if self.eval(v.ravel())[0]>f+max(1e-9,f*5e-16):
                break
            x=v-v.mean(axis=0)
        return x
    def normal(self,x,v):
        self.data(x)
        dt=(v[:,None]-v)**2
        D=self.d*dt/self.r**3
        B=np.sum(D*dt)/8
        g=(D.sum(axis=1)[:,None]*x-D@x).T.ravel()
        H=self.Hessian(x)
        B-=.5*np.dot(g,cho_solve((H,True),g,check_finite=False))
        return B

def plane(n,k,S,x_initial=None):
    c=k+1
    q=2*np.pi*np.arange(k,-1,-1)/c
    x0=np.vstack([2*c/np.pi**2*np.c_[np.cos(q)-1,np.sin(q)],
                  np.c_[np.arange(1,n-c+1),np.zeros(n-c)]])
    if x_initial is not None:
        x0=x_initial
    x=S.polish(S.minimize(x0),2)
    return x

def tilt(y,k):
    ring=y[:k+1]-y[:k+1].mean(axis=0)
    tail=y[k+1:]-y[k+1:].mean(axis=0)
    _,_,t=np.linalg.svd(tail,full_matrices=False)
    _,_,r=np.linalg.svd(ring,full_matrices=False)
    return np.degrees(np.arcsin(np.clip(abs(r[-1]@t[0]),0,1)))

def large_case(n,k,run_lift,starts=0):
    S=Stress(shortcut(n,k))
    x=plane(n,k,S)
    F2,g2=S.eval(x.ravel())
    vals, V=S.modes(x)
    lam,lam2=map(float,vals)
    v=V[:,0]
    record=dict(n=n,k=k,rho=(n-k-1)/(k+1),F2=F2,lambda2=lam,
                next_lambda=lam2,grad2=float(np.max(abs(g2))))
    if not run_lift or lam>=-1e-8:
        return record
    B=S.normal(x,v)
    assert B>0
    t=np.sqrt(-lam/(2*B))
    Cs=[]
    for seed in [1.,1.8][:starts+1]:
        y=S.minimize(np.c_[x,seed*t*v])
        Cs.append((S.eval(y.ravel())[0],y))
    y=S.polish(min(Cs,key=lambda a:a[0])[1],3)
    F3,g=S.eval(y.ravel())
    cert,_=S.modes(y)
    s=np.linalg.svd(y-y.mean(axis=0),compute_uv=False)
    D2=cdist(x,x)
    D3=cdist(y,y)
    gap_terms=(D2-D3)*(D2+D3-2*S.d)
    m=k+1
    values=np.array([np.sum(gap_terms[:m,:m])/2,np.sum(gap_terms[:m,m:]),np.sum(gap_terms[m:,m:])/2])
    record.update(B=float(B),F3=F3,gap=float(sum(values)),rank3_sigma2=float(s[2]**2),rank3_cert=float(cert[0]),
                  gap_pred=float(lam**2/(4*B)),amp2_pred=float(t*t),angle=float(tilt(y,k)),
                  grad3=float(np.max(abs(g))),pairs=values.tolist())
    return record

def run(n,interior=False):
    logs={}
    def r(k,lift=False,starts=0):
        if k not in logs or (lift and 'F3' not in logs[k] and logs[k]['lambda2']<-1e-8):
            logs[k]=large_case(n,k,lift,starts)
            print(n,k,logs[k]['lambda2'],file=sys.stderr,flush=True)
        return logs[k]
    if n<=200:
        center=int(n/(1+.285-1.4/n+32/n**2))-1
    else:
        center=int(n/(1+.285-1.4/n))-1
    lo=max(5,center-2)
    hi=center+3
    while r(lo)['lambda2']>=0:
        lo-=4
    while r(hi)['lambda2']<=0:
        hi+=4
    while hi-lo>1:
        mid=(lo+hi)//2
        if r(mid)['lambda2']<0:
            lo=mid
        else:
            hi=mid
    for k in {lo,lo-1,lo-2,lo-4,lo-8,hi}:
        r(k,k<=lo,1 if k==lo else 0)
    extra=[]
    if interior:
        for rho in (.4,.7,1,1.5,2.5,4):
            k=round(n/(1+rho))-1
            extra.append(r(k,True,1))
    return dict(n=n,lo=lo,hi=hi,data=list(logs.values()),interior=extra)

if __name__=='__main__':
    interior='--interior' in sys.argv
    for n in map(int,[a for a in sys.argv[1:] if not a.startswith('--')]):
        print(json.dumps(run(n,interior)),flush=True)
