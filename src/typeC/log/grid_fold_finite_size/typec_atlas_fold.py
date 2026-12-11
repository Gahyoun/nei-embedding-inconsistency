import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import root

from typec_atlas_scan import pair_effect,solution
from typec_braess import add_distance,fit,graph_for,metric


def terms(x,delta,relative_basis,indices):
    i,j=indices
    r=x[i]-x[j]
    length=np.linalg.norm(r,axis=1)
    u=r/length[:,None]
    J = np.einsum('qa,qab->qb',u,relative_basis)
    W = np.einsum('qa,qab->qb',u[:,::-1]*[1.,-1.],relative_basis)
    gradient=2*J.T@(length-delta)
    H=2*(J.T@J+W.T@((1-delta/length)[:,None]*W))
    return gradient,H,J,W,length


def run(catalog,zoom):
    index,g = next((i,g) for i,g in enumerate(catalog['graphs'])
                   if g['family']=='regular' and g['cohort']=='square-3x5')
    result=next(x for x in zoom if x['family']=='regular')
    u,v=result['u'],result['v']
    D=metric(graph_for(g))
    n=len(D)
    ij=np.triu_indices(n,1)
    d=D[ij]
    base=add_distance(D,u,v,2.04)
    starts=np.random.default_rng(43218+index).random((result['repeats'],n,2))
    _,(X,F,_,_,groups,_)=solution(base,starts)
    counts=np.bincount(groups)
    group=max((g for g in set(groups) if g),key=lambda g:counts[g])
    ix=np.flatnonzero(groups==group)
    x=X[ix[np.argmin(F[ix])]]
    x,f,_=fit(add_distance(D,u,v,2.06),x,warm=True)
    rigid=np.c_[np.tile([1.,0.],n),np.tile([0.,1.],n),(-x[:,::-1]*[1.,-1.]).ravel()]
    Z=np.linalg.qr(rigid,mode='complete')[0][:,3:]
    k=Z.shape[1]
    relative=Z.reshape(n,2,k)
    relative=relative[ij[0]]-relative[ij[1]]
    effect=pair_effect(D,u,v)[ij]
    def evaluate(state):
        y,v,w=state[:k],state[k:2*k],state[-1]
        position=x+(Z@y).reshape(n,2)
        delta=d-np.maximum(effect-w,0.)
        return terms(position,delta,relative,ij)
    guess=np.r_[np.zeros(k),np.zeros(k),2.06]
    _,H,*_=evaluate(guess)
    guess[k:2*k]=eigh(H,subset_by_index=(0,0))[1][:,0]
    def equations(state):
        gradient,H,*_=evaluate(state)
        q=state[k:2*k]
        return np.r_[gradient,H@q,q@q-1.]
    ans=root(equations,guess,tol=1e-11)
    error=np.max(np.abs(equations(ans.x)))
    if not ans.success or error>1e-8:
        raise RuntimeError(ans.message)
    y,q,w=ans.x[:k],ans.x[k:2*k],ans.x[-1]
    delta=d-np.maximum(effect-w,0.)
    gradient,H,J,W,r=evaluate(ans.x)
    eig=np.linalg.eigvalsh(H)
    a=-2*((J@q)@(effect>w))
    b=6*np.sum(delta*(J@q)*(W@q)**2/r**2)
    assert 2.06<w<2.065 and abs(eig[0])<1e-7 and eig[1]>.1 and abs(a)>.01 and abs(b)>.01
    # The fold normal form predicts that the two nearby roots lie on the w<critical side.
    assert a*b>0
    xcritical=x+(Z@y).reshape(n,2)
    stable,unstable=[],[]
    for h in (1e-4,5e-5,2.5e-5):
        w0=w-h
        d0=d-np.maximum(effect-w0,0.)
        for sign,target in [(np.sign(b),stable),(-np.sign(b),unstable)]:
            init=y+sign*np.sqrt(2*a/b*h)*q
            fun=lambda state: terms(x+(Z@state).reshape(n,2),d0,relative,ij)[:2]
            point=root(fun,init,jac=True,tol=1e-11)
            grad,curvature=fun(point.x)
            values=np.linalg.eigvalsh(curvature)
            assert np.max(np.abs(grad))<1e-8 and sign*b*values[0]>0 and values[1]>.1
            target.append(dict(w=w0,leading_curvature=float(values[0]),
                               candidate_coordinate=float(q@(point.x-y)),gradient=float(np.max(np.abs(grad)))))
    return dict(w=float(w),eta=float(np.linalg.norm(d-delta)/np.linalg.norm(d)),link=(u,v),
                active_pairs=int(np.sum(effect>w)),curvature=eig[:3].tolist(),residual=float(error),
                coefficients=dict(load=float(a),cubic=float(b)),stable=stable,saddle=unstable,
                critical_positions=xcritical.tolist(),gauge_reference=x.tolist(),
                null_mode=(Z@q).reshape(n,2).tolist(),origin_stress=f,
                critical_stress=float(np.sum((r-delta)**2)))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('catalog',type=Path)
    ap.add_argument('zoom',type=Path)
    ap.add_argument('output',type=Path)
    p=ap.parse_args()
    data=run(json.loads(p.catalog.read_text(encoding='utf-8')),json.loads(p.zoom.read_text(encoding='utf-8')))
    p.output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(data['w'],data['eta'], data['curvature'],data['coefficients'])
