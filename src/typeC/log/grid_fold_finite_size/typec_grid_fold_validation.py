from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
from scipy.optimize import root
from scipy.spatial.distance import pdist

from typec_atlas_fold_scaling import transverse_mode
from typec_atlas_refine import bootstrap
from typec_atlas_scan import pair_effect,solution
from typec_braess import add_distance
from typec_grid_fold_sweep import setup
from typec_grid_fss_fold import StressSlice


TARGETS={(3,5,'mid-ends'),(3,9,'mid-ends'),(3,13,'mid-ends'),
         (3,21,'mid-ends'),(3,33,'mid-ends'),(3,9,'edge-ends'),
         (3,29,'edge-ends'),(3,13,'interior-span4'),(5,5,'mid-ends')}


def shape_variants(x,width,length,position):
    field=x.reshape(width,length,2)
    candidates=[field,field[:,::-1]]
    if position in ('mid-ends','interior-span4'):
        candidates.extend([field[::-1],field[::-1,::-1]])
    return [pdist(x.reshape(-1,2)) for x in candidates]


def validate(case,restarts):
    width,length,position=case['width'],case['length'],case['placement']
    D,edge,_=setup(width,length,position)
    ij=np.triu_indices(len(D),1)
    d=D[ij]
    eff=pair_effect(D,*edge)[ij]
    fold=case['folds'][0]
    w=fold['w']
    eps=min(.015*case['ell'],.35*fold['distance_to_kink'])
    x=np.asarray(fold['positions'])
    mode=np.asarray(fold['mode'])
    S=StressSlice(x,d-np.maximum(eff-w,0.),eff>w,ij,w)
    v=S.Z.T@mode.ravel()
    a,b=fold['a'],fold['b']
    ca,cb=w+eps,w-eps
    xnew=None
    state=np.sign(b)*np.sqrt(2*a/b*(eps/64))*v
    for amplitude in np.geomspace(eps/64,eps,9):
        cost=w-amplitude
        def evaluate(y):
            g,H,_=S.reduced(y,cost)
            return g,H
        answer=root(evaluate,state,jac=True,tol=1e-10)
        g,H,trial=S.reduced(answer.x,cost)
        if np.max(np.abs(g))>1e-7 or np.linalg.eigvalsh(H)[0]<1e-7:
            xnew=None
            break
        state,xnew=answer.x,trial
    rng=np.random.default_rng(73192+1000*width+100*length+sum(map(ord,position)))
    starts=rng.random((restarts,len(D),2))
    before,arr0=solution(add_distance(D,*edge,ca),starts)
    target=add_distance(D,*edge,cb)
    after,arr1=solution(target,starts)
    ci,pci=bootstrap(arr0[3],arr1[3],arr0[5],arr1[5],rng)
    new_hits,perp,gap=None,None,None
    if xnew is not None:
        rs=shape_variants(xnew,width,length,position)
        distances=np.min([np.sqrt(np.mean((arr1[3]-r)**2,axis=1)) for r in rs],axis=0)
        new_hits=int(np.sum(distances<1e-3*np.sqrt(np.mean(target[ij]**2))))
        perp=transverse_mode(xnew,target[ij],ij)[0]
        gap=float(np.sum((rs[0]-target[ij])**2)-after['F'])
    return dict(width=width,length=length,placement=position,wc=w,w_before=ca,w_after=cb,
                fixed_active_set=bool(np.array_equal(eff>ca,eff>cb)),restarts=restarts,
                before=before,after=after,paired_ci=ci,best_ci=pci,fold_basin_hits=new_hits,
                transverse=perp,fold_min_gap=gap)


def main(source,output,restarts,workers):
    cases=json.loads(source.read_text(encoding='utf-8'))['cases']
    cases=[r for r in cases if r['folds'] and (r['width'],r['length'],r['placement']) in TARGETS]
    with ProcessPoolExecutor(max_workers=workers) as pool,output.open('w',encoding='utf-8') as f:
        jobs=[pool.submit(validate,r,restarts) for r in cases]
        for job in as_completed(jobs):
            result=job.result()
            assert result['fixed_active_set']
            f.write(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n')
            f.flush()
            print(result['width'],result['length'],result['placement'],result['paired_ci'],result['fold_basin_hits'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--restarts',type=int,default=192)
    p.add_argument('--workers',type=int,default=7)
    params=p.parse_args()
    main(params.source,params.output,params.restarts,params.workers)
