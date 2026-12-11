import json,sys
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
from pre_compute import transverse,optimize

def cube(d,h):
    vertices=((np.arange(2**d)[:,None]>>np.arange(d))&1).astype(float)
    D=cdist(vertices,vertices,'cityblock')
    if h>1:
        b=(1<<h)-1
        D=np.minimum(D,np.minimum(D[:,[0]]+1+D[[b],:],D[:,[b]]+1+D[[0],:]))
    return vertices,D

def census(D,p,M,rng):
    n=len(D)
    x=rng.uniform(0,1,(M,n,p))
    np.fill_diagonal(D,0)
    def distances(x):
        xsq=(x*x).sum(axis=-1)
        dist=xsq[:,:,None]+xsq[:,None,:]-2*(x@x.transpose(0,2,1))
        np.maximum(dist,0,out=dist)
        ix=np.arange(n)
        dist[:,ix,ix]=1
        return np.sqrt(dist,out=dist)
    clock=np.full(M,500)
    old_f=np.full(M,np.inf)
    sel=np.arange(M)
    for i in range(500):
        if not len(sel):
            break
        a=x[sel]
        r=distances(a)
        W=D/r
        b=(W.sum(axis=2)[:,:,None]*a-W@a)/n
        rr=distances(b)
        new_f=np.square(rr-D).sum(axis=(1,2))
        den=np.square(rr).sum(axis=(1,2))-n
        x[sel]=b
        stopped=(old_f[sel]-new_f)/den<1e-10
        clock[sel[stopped]]=i+1
        old_f[sel]=new_f
        sel=sel[~stopped]
    ix=np.arange(n)
    iu=np.triu_indices(n,1)
    rr=np.empty((M,len(iu[0])))
    ff=np.empty(M)
    ok=[]
    def obj(a):
        Y=a.reshape(n,p)
        r=cdist(Y,Y)
        r[ix,ix]=1
        W=D/r
        g=2*(n*(Y-Y.mean(axis=0))+W@Y-W.sum(axis=1)[:,None]*Y)
        return .5*(np.sum((r-D)**2)-n),g.ravel()
    coords=[]
    for i,start in enumerate(x):
        fit=minimize(obj,start.ravel(),jac=True,method='L-BFGS-B',
                     options={'ftol':2e-15,'gtol':1e-10,'maxiter':1800})
        Y=fit.x.reshape(n,p)
        coords.append(Y)
        ok.append(float(np.max(np.abs(obj(fit.x)[1]))))
        rr[i]=cdist(Y,Y)[iu]
        ff[i]=np.sum((rr[i]-D[iu])**2)
    order=np.argsort(ff)
    ref=np.sqrt(np.mean(D[iu]**2))
    def groups(threshold):
        centers=[]
        label=np.empty(M,dtype=int)
        for ix in order:
            d=rr[ix]
            if centers:
                near=np.sqrt(np.mean((np.array(centers)-d)**2,axis=1))/ref
                j=int(np.argmin(near))
                if near[j]<=threshold:
                    label[ix]=j
                    continue
            label[ix]=len(centers)
            centers.append(d)
        return len(centers), int((label==0).sum()), int(len(np.unique(label[ff<=ff.min()+1e-7])))
    first=order[0]
    F,Y=optimize(D,coords[first],True)
    lam,_,_,s=transverse(Y,D)
    nei=float(np.mean(np.var(rr,axis=0)/np.mean(rr,axis=0)**2))
    _,p_min=np.unique(np.round(ff,7),return_counts=True)
    return dict(M=M,nei=nei,energy_lowest=float(ff[first]),F=float(F),
                lambda_cert=float(lam),rank_numeric=int(np.sum(s>1e-6)),
                groups=groups(1e-5),groups_loose=groups(1e-4),
                hits_raw=int((ff<=ff.min()+1e-7).sum()),
                gradient_median=float(np.median(ok)),gradient_max=float(max(ok)),
                smacof_max=int((clock==500).sum()),shortest_range=[float(D[iu].min()),float(D[iu].max())])

def exact(d):
    from math import comb
    N=2**d
    a=sum(comb(d,h)*h**1.5 for h in range(1,d+1))
    b=d*2**(d-1)
    return a/b, N/2*(sum(comb(d,h)*h*h for h in range(1,d+1))-a*a/b)

if __name__=='__main__':
    d=int(sys.argv[1])
    M=int(sys.argv[2])
    for p in map(int,sys.argv[3:]):
        for h in [0,*range(2,d+1)]:
            v,D=cube(d,h)
            result=census(D,p,M,np.random.default_rng(20261130+10000*d+100*p+h))
            result.update(d=d,p=p,h=h,n=len(D))
            if h==0:
                a,F=exact(d)
                result.update(exact_scale=a,F_infty_exact=F)
                if p>=d:
                    assert abs(result['F']-F)<1e-6
            print(json.dumps(result),flush=True)
