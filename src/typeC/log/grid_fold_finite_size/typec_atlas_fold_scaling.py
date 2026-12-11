from __future__ import annotations

import argparse
from math import fsum
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.spatial.distance import pdist

from typec_atlas_fold import terms
from typec_atlas_scan import solution
from typec_braess import add_distance,fit,graph_for,metric


def ambient_gradient(x,D,indices):
    delta=x[indices[0]]-x[indices[1]]
    r=np.linalg.norm(delta,axis=1)
    z=2*(1-D/np.maximum(r,1e-14))[:,None]*delta
    g=np.zeros_like(x)
    np.add.at(g,indices[0],z)
    np.add.at(g,indices[1],-z)
    return g


def transverse_mode(x,D,indices):
    n=len(x)
    r=pdist(x)
    weight=1-D/r
    M=np.zeros((n,n))
    M[indices]=M[indices[::-1]]=-weight
    np.fill_diagonal(M,-M.sum(axis=1))
    Z=np.linalg.qr(np.c_[np.ones(n),x],mode='complete')[0][:,3:]
    w,V=np.linalg.eigh(Z.T@M@Z)
    return float(w[0]),Z@V[:,0]


def basin_from_saddle(x,unstable,eps,D,indices,references):
    results=[]
    for direction in (-1,1):
        start=x+direction*eps*unstable
        def vector_field(_,z):
            return -ambient_gradient(z.reshape(x.shape),D,indices).ravel()
        def stop(t,z):
            return np.max(np.abs(vector_field(t,z)))-1e-8
        stop.terminal=True
        stop.direction=-1
        run=solve_ivp(vector_field,(0,200),start.ravel(),events=stop,rtol=5e-9,atol=1e-10)
        terminal=run.y[:,-1].reshape(x.shape)
        distance=pdist(terminal)
        checks={name:float(np.sqrt(np.mean((distance-pdist(ref))**2))) for name,ref in references.items()}
        endpoint=min(checks,key=checks.get)
        results.append(dict(side=direction,nearest=endpoint,rms=checks,stop_time=float(run.t[-1]),
                            gradient=float(np.max(np.abs(vector_field(0,terminal.ravel())))),
                            energy=float(np.sum((distance-D)**2))))
    return results


def run(catalog,fold):
    graph=next(g for g in catalog['graphs'] if g['family']=='regular' and g['cohort']=='square-3x5')
    D=metric(graph_for(graph))
    ij=np.triu_indices(len(D),1)
    u,v=fold['link']
    wcrit=fold['w']
    X=np.array(fold['gauge_reference'])
    Xc=np.array(fold['critical_positions'])
    n=len(X)
    rigid=np.c_[np.tile([1.,0.],n),np.tile([0.,1.],n),(-X[:,::-1]*[1.,-1.]).ravel()]
    Z=np.linalg.qr(rigid,mode='complete')[0][:,3:]
    Q=Z.reshape(n,2,-1)
    relative=Q[ij[0]]-Q[ij[1]]
    y=Z.T@(Xc-X).ravel()
    q=Z.T@np.array(fold['null_mode']).ravel()
    a,b=fold['coefficients']['load'],fold['coefficients']['cubic']
    prefactor_curv=np.sqrt(2*abs(a*b))
    prefactor_barrier=4/3*abs(a)*np.sqrt(2*abs(a/b))
    rows=[]
    mechanism=None
    for h in sorted({*np.geomspace(1e-7,1e-2,25),.002},reverse=True):
        w=wcrit-h
        d=add_distance(D,u,v,w)[ij]
        def equations(z):
            return terms(X+(Z@z).reshape(n,2),d,relative,ij)[:2]
        positions, spectra, eigenvectors=[],[],[]
        for sign in (np.sign(b),-np.sign(b)):
            guess=y+sign*np.sqrt(2*a/b*h)*q
            result=root(equations,guess,jac=True,tol=1e-11)
            grad,H=equations(result.x)
            assert np.max(np.abs(grad))<1e-8
            vals,vecs=np.linalg.eigh(H)
            positions.append(X+(Z@result.x).reshape(n,2))
            spectra.append(vals)
            eigenvectors.append((Z@vecs[:,0]).reshape(n,2))
        assert spectra[0][0]>0 and spectra[1][0]<0 and min(x[1] for x in spectra)>1.
        low,high=map(pdist,positions)
        energy_difference=fsum((high-low)*(high+low-2*d))
        assert energy_difference>0
        tm,mode=transverse_mode(positions[0],d,ij)
        rows.append(dict(h=float(h),w=w,barrier=energy_difference,minimum_curvature=float(spectra[0][0]),
                         saddle_curvature=float(spectra[1][0]),curvature_asymptotic=float(prefactor_curv*np.sqrt(h)),
                         barrier_asymptotic=float(prefactor_barrier*h**1.5),minimum_transverse=tm))
        if h==.002:
            dnew=add_distance(D,u,v,w)
            starts=np.random.default_rng(82210).random((64,n,3))
            s2,fit2=solution(dnew,starts[:,:,:2])
            old=fit2[0][fit2[1].argmin()]
            refs={'old minimum':old,'new minimum':positions[0]}
            dest=basin_from_saddle(positions[1],eigenvectors[1],.01*np.linalg.norm(positions[0]-positions[1]),d,ij,refs)
            z=.02*mode
            lift=np.c_[positions[0],z]
            final,f3,_=fit(dnew,lift,warm=True)
            native,args3=solution(dnew,starts)
            radius=pdist(args3[0][args3[1].argmin()])
            energy_new=float(np.sum((low-d)**2))
            energy_saddle=float(np.sum((high-d)**2))
            mechanism=dict(h=h,w=w,old_F=s2['F'],new_F=energy_new,saddle_F=energy_saddle,
                           old_to_saddle=energy_saddle-s2['F'],new_to_saddle=energy_difference,
                           downhill_connections=dest,minimum_transverse=tm,lifted_F=float(np.sum((pdist(lift)-d)**2)),
                           relaxed_3d_F=f3,native_3d_F=native['F'],relaxed_3d_pair_rms=float(np.sqrt(np.mean((pdist(final)-radius)**2))),
                           native_3d_nei=native['nei'])
    fitted={k:float(np.polyfit(np.log([r['h'] for r in rows if 1e-6<=r['h']<=1e-4]),
                               np.log([r[k] for r in rows if 1e-6<=r['h']<=1e-4]),1)[0])
            for k in ('minimum_curvature','barrier')}
    return dict(wcrit=wcrit,coefficients=fold['coefficients'],prefactors=dict(curvature=prefactor_curv,barrier=prefactor_barrier),
                fitted=fitted,points=rows,connections_and_lift=mechanism)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('catalog',type=Path)
    parser.add_argument('fold',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    data=run(json.loads(args.catalog.read_text(encoding='utf-8')),json.loads(args.fold.read_text(encoding='utf-8')))
    args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(data['fitted'],data['connections_and_lift'])
