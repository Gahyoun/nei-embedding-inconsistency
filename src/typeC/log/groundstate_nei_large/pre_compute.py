import json,sys
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path

def shortcut(n,k):
    i=np.arange(n)
    d=np.abs(i[:,None]-i)
    m=k+1
    d[:m,:m]=np.minimum(d[:m,:m],m-d[:m,:m])
    d[:m,m:]=np.minimum(k-i[:m],i[:m]+1)[:,None]+i[m:]-k
    d[m:,:m]=d[:m,m:].T
    return d.astype(float)

def pairs(x,d):
    v=x[:,None]-x[None,:]
    r=np.sqrt(np.einsum('ijk,ijk->ij',v,v))
    np.fill_diagonal(r,1)
    w=1-d/r
    np.fill_diagonal(w,0)
    return v,r,w

def objective(a,d):
    v,r,w=pairs(a.reshape(len(d),-1),d)
    return np.sum(np.triu(r-d,1)**2),(2*np.einsum('ij,ijk->ik',w,v)).ravel()

def hessian(x,d):
    n,p=x.shape
    v,r,w=pairs(x,d)
    a=2*(w[:,:,None,None]*np.eye(p)+(d/r**3)[:,:,None,None]*v[:,:,:,None]*v[:,:,None,:])
    H=-a.copy()
    idx=np.arange(n)
    H[idx,idx]=a.sum(axis=1)
    return H.transpose(0,2,1,3).reshape(n*p,n*p)

def optimize(d,x,polish=False):
    n,p=x.shape
    x=x-x.mean(axis=0)
    for _ in range(65):
        v,r,_=pairs(x,d)
        x=np.einsum('ij,ijk->ik',d/r,v)/n
    r=minimize(objective,x.ravel(),args=(d,),jac=True,method='L-BFGS-B',
               options={'maxiter':1800,'ftol':2e-15,'gtol':2e-10,'maxcor':16})
    x=r.x.reshape(n,p)
    x=x-x.mean(axis=0)
    if polish:
        for _ in range(5):
            f,g=objective(x.ravel(),d)
            if np.max(abs(g))<5e-11:
                break
            vals, modes=eigh(hessian(x,d),check_finite=False)
            use=vals>1e-9
            step=-(modes[:,use]@((modes[:,use].T@g)/vals[use])).reshape(n,p)
            x+=step*min(1,.2/max(np.linalg.norm(step),1e-12))
            x-=x.mean(axis=0)
    return objective(x.ravel(),d)[0],x

def transverse(x,d):
    n=len(x)
    _,_,w=pairs(x,d)
    S=np.diag(w.sum(axis=1))-w
    u,s,_=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
    u=u[:,s>max(1e-8,1e-7*s[0])]
    Q=np.linalg.qr(np.c_[np.ones(n)/np.sqrt(n),u],mode='complete')[0][:,u.shape[1]+1:]
    if not Q.shape[1]:
        return float('inf'),None,float('inf'),s
    vals,v=eigh(Q.T@S@Q,subset_by_index=[0,min(1,Q.shape[1]-1)],check_finite=False)
    return vals[0],Q@v[:,0],vals[1] if len(vals)>1 else float('inf'),s

def quartic(x,d,v):
    diff,r,_=pairs(x,d)
    a=(v[:,None]-v)**2
    D=d/r**3
    bare=np.sum(D*a*a)/8
    g=np.einsum('ij,ijk->ik',D*a,diff).ravel()
    vals,modes=eigh(hessian(x,d),check_finite=False)
    use=vals>1e-8
    z=modes[:,use].T@g
    return bare-.5*np.sum(z*z/vals[use]),bare,float(vals[use][0]),float(vals[0])

def planar(n,k,d,starts):
    c=k+1
    theta=2*np.pi*np.arange(c-1,-1,-1)/c
    base=np.vstack([2*c/np.pi**2*np.c_[np.cos(theta)-1,np.sin(theta)],
                    np.c_[np.arange(1,n-c+1),np.zeros(n-c)]])
    rng=np.random.default_rng(17*n+k)
    candidates=[optimize(d,base)]
    for j in range(starts):
        x0=base+rng.normal(scale=max(1,n/18),size=base.shape) if j%2 else rng.normal(size=base.shape)*n/5
        candidates.append(optimize(d,x0))
    return optimize(d,min(candidates,key=lambda item:item[0])[1],True)

def case(n,k,starts,lift=True):
    d=shortcut(n,k)
    F2,x=planar(n,k,d,starts)
    lam,v,l2,_=transverse(x,d)
    row={'n':n,'k':k,'rho':(n-k-1)/(k+1),'F2':F2,'lambda':float(lam),'next_lambda':float(l2)}
    if not lift:
        return row
    B,bare,h,hmin=quartic(x,d,v)
    row.update(B=float(B),bare=float(bare),planar_curvature=h,planar_min_eig=hmin)
    if lam>=-1e-8:
        row.update(F3=F2,gap=0,rank3_sigma2=0,rank3_cert=float(lam))
        return row
    amp=np.sqrt(-lam/(2*B)) if B>0 else np.linalg.norm(x)/10
    candidates=[optimize(d,np.c_[x,a*amp*v]) for a in [.55,1,1.8]]
    y=min(candidates,key=lambda item:item[0])[1]
    F3,y=optimize(d,y,True)
    cert,_,_,s=transverse(y,d)
    row.update(F3=F3,gap=F2-F3,rank3_sigma2=float(s[2]**2),rank3_cert=float(cert),
               gap_pred=float(lam**2/(4*B)) if B>0 else None,
               amp2_pred=float(-lam/(2*B)) if B>0 else None,
               gradient=float(np.max(abs(objective(y.ravel(),d)[1]))))
    return row

def upper(n):
    lo=max(5,int(.58*n))
    hi=min(n-3,int(.91*n))
    assert case(n,lo,0,False)['lambda']<0<case(n,hi,0,False)['lambda'],n
    while hi-lo>1:
        mid=(lo+hi)//2
        if case(n,mid,0,False)['lambda']<0:
            lo=mid
        else:
            hi=mid
    selected=sorted({max(5,lo-j) for j in (0,1,2,3,4,6,8,12)}|{hi,hi+1})
    return {'n':n,'lo':lo,'hi':hi,'data':[case(n,k,3,k<=lo) for k in selected]}

def controls():
    rng=np.random.default_rng(8122026)
    N=6
    groups=np.arange(N)//3
    iu=np.triu_indices(N,1)
    for model,a,b in [('ER',.36,.36),('ER',.65,.65),('ER',.92,.92),
                      ('SBM',.83,.15),('SBM',.63,.48),('SBM',.20,.85)]:
        for j in range(3):
            while True:
                A=np.zeros((N,N))
                chance=np.where(groups[iu[0]]==groups[iu[1]],a,b)
                A[iu]=rng.random(len(chance))<chance
                A+=A.T
                D=shortest_path(A,directed=False,unweighted=True)
                if np.isfinite(D).all():
                    break
            obs=[]
            for p in range(2,N):
                trials=[optimize(D,rng.normal(size=(N,p))) for _ in range(18)]
                if obs:
                    prev=obs[-1][1]
                    cert,v,_,_=transverse(prev,D)
                    if cert < -1e-8:
                        trials.append(optimize(D,np.c_[prev,.3*v]))
                F,x=optimize(D,min(trials,key=lambda item:item[0])[1],True)
                obs.append((F,x))
            vals=[]
            for F,x in obs:
                cert,_,_,s=transverse(x,D)
                vals.append([F,float(cert) if np.isfinite(cert) else None,int(np.count_nonzero(s>1e-6))])
            print(json.dumps({'model':model,'a':a,'b':b,'sample':j+1,
                              'edges':[[int(i),int(k)] for i,k in zip(*iu) if A[i,k]],
                              'data':vals}),flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='upper':
        for n in map(int,sys.argv[2:]):
            print(json.dumps(upper(n)),flush=True)
    elif mode=='lower':
        for n in map(int,sys.argv[2:]):
            for k in (3,4,5,6,7):
                if k<n-1:
                    print(json.dumps(case(n,k,2)),flush=True)
    else:
        controls()
