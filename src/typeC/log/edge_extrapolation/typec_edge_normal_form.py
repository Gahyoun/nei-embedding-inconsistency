"""Verify the local saddle-node energy and curvature scaling on a saved fold."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve
from scipy.spatial.distance import pdist

from typec_wide_strip import Gauge, Grid


def branch(grid, gauge, mode, amplitude, cost):
    y = gauge.base + amplitude*mode
    for _ in range(16):
        g, H = grid.parts(y, cost)
        r = gauge.reduced(g)
        if np.max(np.abs(r)) < 1e-8:
            break
        y -= gauge.lifted(solve(gauge.reduced(H), r, assume_a='sym', check_finite=False))
    else:
        raise RuntimeError('Stationarity did not converge')
    eig = eigh(Gauge(y).reduced(H), eigvals_only=True, subset_by_index=(0,1), check_finite=False)
    return pdist(y.T), eig, float((y-gauge.base).ravel()@mode.ravel()), float(np.max(np.abs(r)))


def verify_fold(row):
    W,L = row['width'],row['length']
    f = row['folds'][0]
    grid=Grid(W,L,'edge')
    gauge=Gauge(np.asarray(f['positions']).T)
    mode=np.asarray(f['mode']).T
    a,b,w = f['a'],f['b'],f['w']
    assert a*b>0 and f['stable_side']==-1
    obs=[]
    for gap in (.0001,.00003,.00001,.000003):
        assert gap<min(abs(grid.s-w)), (gap,w)
        t=np.sqrt(2*a*gap/b)
        minimum,saddle=[branch(grid,gauge,mode,sign*np.sign(b)*t,w-gap) for sign in (1,-1)]
        assert minimum[1][0]>0>saddle[1][0] and saddle[1][1]>0, (W,L,gap,minimum[1],saddle[1])
        d=grid.targets(w-gap)
        B=(saddle[0]-minimum[0])@(saddle[0]+minimum[0]-2*d)
        assert B>0
        obs.append(dict(dw=gap,curvature=float(minimum[1][0]),barrier=float(B),
                        mode_distance=abs(saddle[2]-minimum[2]),residual=max(minimum[3],saddle[3])))
    x=np.log([r['dw'] for r in obs][-4:])
    return dict(width=W,length=L,w=w,a=a,b=b,points=obs,
                slopes={k:float(np.polyfit(x,np.log([r[k] for r in obs][-4:]),1)[0])
                        for k in ('curvature','barrier','mode_distance')},
                factors=dict(curvature=float(np.sqrt(2*abs(a*b))),
                             barrier=float(4*np.sqrt(2)*abs(a)**1.5/(3*np.sqrt(abs(b)))),
                             mode_distance=float(2*np.sqrt(abs(2*a/b)))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('baseline',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    rows=json.loads(args.baseline.read_text(encoding='utf-8'))['cases']
    result=[verify_fold(r) for r in rows if r['placement']=='edge' and r['length']==129 and r['width'] in (4,5,6)]
    assert len(result)==3
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    for r in result:
        print(r['width'],r['length'],r['slopes'],flush=True)
