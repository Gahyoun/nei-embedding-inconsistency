from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist


def along_norm(width,length):
    difference=np.abs(np.arange(width)[:,None]-np.arange(width))
    step=np.arange(1,length)
    pairwise=np.sum((step[:,None,None]+difference)**2*(length-step)[:,None,None])
    same_column=length*np.sum(np.triu(difference**2,k=1))
    return pairwise+same_column


def extended_edge_metric(width,length,row,w):
    """Exact Euclidean norm ratio for all unordered vertex pairs."""
    vertical=np.abs(np.arange(width)-row)
    penalty=vertical[:,None]+vertical-np.abs(np.arange(width)[:,None]-np.arange(width))
    k=np.arange(1,length)
    savings=np.maximum(2*k[:,None,None]-(length-1)-w-penalty,0.)
    return float(np.sqrt(np.sum((length-k)[:,None,None]*savings**2)/along_norm(width,length)))


def internal_edge_metric(width,length,row,tail1,tail2,w):
    i,j=np.triu_indices(length,1)
    vertical=np.abs(np.arange(width)-row)
    penalty=vertical[:,None]+vertical-np.abs(np.arange(width)[:,None]-np.arange(width))
    exposed=j-i-np.abs(i-tail1)-np.abs(j-tail2)-w
    savings=np.maximum(exposed[:,None,None]-penalty,0.)
    return float(np.sqrt(np.sum(savings**2)/along_norm(width,length)))


def common_fingerprint(x,length):
    old=np.asarray(x).reshape(3,length,2)
    anchor=np.linspace(0,length-1,9)
    frame=np.stack([np.stack([np.interp(anchor,np.arange(length),r[:,j]) for j in range(2)],axis=-1) for r in old])
    return frame


def shape_distance(a,b,allow_row_flip):
    norm=lambda x: pdist(x.reshape(-1,2))/np.sqrt(np.mean(pdist(x.reshape(-1,2))**2))
    va=norm(a)
    symmetry=[b,b[:,::-1]]+([b[::-1],b[::-1,::-1]] if allow_row_flip else [])
    return float(min(np.sqrt(np.mean((va-norm(y))**2)) for y in symmetry))


def collapse_rows(paths):
    by_case={}
    for f in paths:
        for line in f.read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            label=(r['width'],r['length'],r['placement'])
            row=by_case.setdefault(label,dict(width=r['width'],length=r['length'],
                                              placement=r['placement'],ell=r['ell'],n=r['n'],folds=[],searches=[]))
            row['searches'].append(dict(file=f.name,attempts=r['attempts'],restarts=r['restarts']))
            for item in r['folds']:
                duplicate=next((x for x in row['folds'] if abs(x['w']-item['w'])<1e-5
                                and abs(x['stress']-item['stress'])<1e-3),None)
                if duplicate is None:
                    row['folds'].append(item)
    for row in by_case.values():
        row['folds'].sort(key=lambda x:-x['w'])
        for f in row['folds']:
            w=f['w']
            n,L,where=row['width'],row['length'],row['placement']
            if where in ('mid-ends','edge-ends'):
                exact=extended_edge_metric(n,L,n//2 if where=='mid-ends' else 0,w)
            elif where=='interior-span4':
                exact=internal_edge_metric(n,L,n//2,L//2-2,L//2+2,w)
            else:
                exact=f['eta']
            np.testing.assert_allclose(f['eta'],exact,rtol=1e-10,atol=1e-14)
    return sorted(by_case.values(),key=lambda p:(p['placement'],p['width'],p['length']))


def slopes(size,rho):
    inverse=1/size
    a,b=np.polyfit(inverse,rho,1)
    residual=rho-(a*inverse+b)
    return dict(n=len(size),ell_min=float(min(size)),ell_max=float(max(size)),
                rho_infty=float(b),correction=float(a),rmse=float(np.sqrt(np.mean(residual**2))),
                max_abs=float(np.max(np.abs(residual))))


def fit_envelope(rows):
    out={}
    for place in ('mid-ends','edge-ends'):
        selection=[r for r in rows if r['width']==3 and r['placement']==place and r['folds']]
        if len(selection)<5:
            continue
        sizes=np.array([r['ell'] for r in selection])
        rho=np.array([r['folds'][0]['w']/r['ell'] for r in selection])
        fits=[slopes(sizes[sizes>=t],rho[sizes>=t]) for t in (4,8,12,16,20) if np.sum(sizes>=t)>=4]
        trend=slopes(sizes[1:-1],rho[1:-1]) if len(sizes)>6 else slopes(sizes[:-2],rho[:-2])
        fit=least_squares(lambda q: q[0]+q[1]*sizes**(-q[2])-rho,x0=[fits[0]['rho_infty'],fits[0]['correction'],1.],
                          bounds=([0,-20,.05],[1,20,4]))
        holdout=[]
        if len(sizes)>5:
            held=slopes(sizes[:-2],rho[:-2])
            for n,y in zip(sizes[-2:],rho[-2:]):
                holdout.append(dict(ell=float(n),measured=float(y),
                                    predicted=held['rho_infty']+held['correction']/n))
        shape_steps=[]
        for a,b in zip(selection,selection[1:]):
            x=common_fingerprint(a['folds'][0]['positions'],a['length'])
            y=common_fingerprint(b['folds'][0]['positions'],b['length'])
            shape_steps.append(dict(a=a['length'],b=b['length'],distance=shape_distance(x,y,place=='mid-ends')))
        out[place]=dict(fixed_power=fits,free_power=dict(rho_infty=float(fit.x[0]),c=float(fit.x[1]),
                        omega=float(fit.x[2]),rmse=float(np.sqrt(np.mean(fit.fun**2)))),
                        inner=trend,heldout=holdout,shape_steps=shape_steps)
    return out


def exact_scaling():
    eta_inf=(1-.65)**2/2
    local_constant=np.sqrt((7*(4-2.5)**2+2*max(4-2.5-2,0)**2)/3)
    exact=[]
    for length in (9,17,33,65,129,257,513):
        exact.append(dict(length=length,mid=extended_edge_metric(3,length,1,.65*(length-1)),
                          edge=extended_edge_metric(3,length,0,.65*(length-1)),
                          local_scaled=length*internal_edge_metric(3,length,1,length//2-2,length//2+2,2.5)))
    return dict(w_ratio=.65,end_to_end_limit=eta_inf,local_w=2.5,local_limit=local_constant,points=exact)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('sources',type=Path,nargs='+')
    p=parser.parse_args()
    rows=collapse_rows(p.sources)
    out=dict(cases=rows,envelope=fit_envelope(rows),metric_scaling=exact_scaling())
    p.output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
