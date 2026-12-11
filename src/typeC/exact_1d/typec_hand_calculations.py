"""Analytical controls and artwork for the Type C hand calculations."""
from __future__ import annotations

import argparse
from itertools import combinations, permutations
import json
from pathlib import Path

from mpmath import iv
import numpy as np


def star_certificate():
    pi = iv.pi
    s = [iv.sin(k*pi/5) for k in (1,2)]
    c = [iv.cos(k*pi/5) for k in (1,2)]
    R=(1+4*sum(s))/6
    wh=1-1/R
    w=[1-1/(R*v) for v in s]
    blocks=[]
    for q in (1,2):
        A,B,C=iv.mpf(1),wh,iv.mpf(0)
        for k,(sk,ck,wk) in enumerate(zip(s,c,w),1):
            theta=2*pi*q*k/5
            a,b=2*(1-iv.cos(theta)),2*(1+iv.cos(theta))
            A+=wk*ck**2*a+sk**2*b
            B+=wk*sk**2*b+ck**2*a
            C+=2*(1+wk)*ck*sk*iv.sin(theta)
        det=A*B-C**2
        assert A>0 and det>0
        blocks.append([float(A.a),float(det.a)])
    transverse=2*(w[0]-w[1])*(iv.cos(2*pi/5)-iv.cos(4*pi/5))
    assert transverse<0
    distances=[]
    for label_at_vertex in permutations(range(5)):
        sites=np.argsort(label_at_vertex)
        distances.append(tuple(int(min((sites[i]-sites[j])%5,(sites[j]-sites[i])%5))
                               for i,j in combinations(range(5),2)))
    d=np.array(sorted(set(distances)))
    assert d.shape==(12,10)
    np.testing.assert_array_equal(np.sum(d==1,axis=0),np.full(10,6))
    radius=float(R.mid)
    exact_nei=2/3*(9-4*np.sqrt(5))
    return dict(R=radius,F=45-30*radius**2,mode_block_lower_bounds=blocks,
                transverse_stress=float(transverse.mid),label_count=len(d),uniform_orbit_nei=exact_nei)


def hessian(X,D):
    n,p=X.shape
    H=np.zeros((n*p,n*p))
    for i,j in combinations(range(n),2):
        dx=X[i]-X[j]
        r=np.linalg.norm(dx)
        v=dx/r
        M=2*((1-D[i,j]/r)*np.eye(p)+D[i,j]/r*np.outer(v,v))
        a,b=slice(i*p,(i+1)*p),slice(j*p,(j+1)*p)
        H[a,a]+=M
        H[b,b]+=M
        H[a,b]-=M
        H[b,a]-=M
    return H


def check_star(certificate):
    r = certificate['R']
    t=np.pi/2-2*np.pi*np.arange(5)/5
    X=np.r_[[[0.,0.]],r*np.c_[np.cos(t),np.sin(t)]]
    D=np.full((6,6),2.)
    D[0,1:]=D[1:,0]=1
    np.fill_diagonal(D,0)
    d=np.linalg.norm(X[:,None]-X,axis=-1)
    np.testing.assert_allclose(np.sum((d-D)**2)/2,certificate['F'])
    S=np.array([0,1,3,2,4,5])
    assert d[1,2]<d[1,3]
    H=hessian(X,D)
    Q=np.ravel(np.c_[2*S,2*S+1])
    np.testing.assert_allclose(hessian(X[S],D),H[np.ix_(Q,Q)],atol=1e-13)
    e=np.linalg.eigvalsh(H)
    np.testing.assert_allclose(e[:3],0,atol=1e-12)
    assert e[3]>0
    certificate['planar_hessian_positive']=e[3:].tolist()


def figure(path):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(3.75,1.95),layout='constrained')
    t=np.pi/2-2*np.pi*np.arange(5)/5
    x,y=np.cos(t),np.sin(t)
    for ax,labels in zip(axes,([1,2,3,4,5],[1,3,2,4,5])):
        for a,b in zip(x,y):
            ax.plot([0,a],[0,b],c='#586681',lw=1.25,alpha=.65)
        ax.scatter(x,y,c='#355cc2',s=23,linewidths=0,alpha=.65,zorder=3)
        ax.scatter([0],[0],c='#26314b',s=27,linewidths=0,alpha=.65,zorder=3)
        for a,b,k in zip(x,y,labels):
            ax.text(1.25*a,1.25*b,str(k),ha='center',va='center',fontsize=10,color='#222b41')
        ax.set_xlim(-1.45,1.45)
        ax.set_ylim(-1.25,1.45)
        ax.set_aspect('equal')
        ax.set_axis_off()
    fig.savefig(path,dpi=240)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    a=p.parse_args()
    cert=star_certificate()
    check_star(cert)
    figure(a.image)
    print(json.dumps(cert,indent=2))
