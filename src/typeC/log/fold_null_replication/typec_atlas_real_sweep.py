from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from typec_atlas_refine import bootstrap
from typec_atlas_scan import cost_for_eta,pair_effect,solution
from typec_braess import add_distance,graph_for,metric


INTERMEDIATE=(.135,.15,.165,.18)


def step(D,link,eta,starts,before,best,seed):
    i,j=np.triu_indices(len(D),1)
    d=D[i,j]
    u,v=link['u'],link['v']
    effect=pair_effect(D,u,v)[i,j]
    if link['eta_max']<eta:
        return dict(eta=eta,status='unreachable')
    w=cost_for_eta(effect,np.linalg.norm(d),eta,link['hop'],link['eta_max'])
    D1=add_distance(D,u,v,w)
    stats,current=solution(D1,starts)
    ci,pci=bootstrap(before,current[3],best,current[5],np.random.default_rng(seed))
    s=(D-D1)[i,j]
    np.testing.assert_allclose(np.linalg.norm(s)/np.linalg.norm(d),eta,atol=3e-12,rtol=0)
    return dict(eta=eta,status='measured',w=w,after=stats,ci=ci,best_hit_ci=pci,
                affected=int(np.sum(s>1e-10)),path_gain=float(s.sum()/d.sum()))


def run(obs,workers):
    D=metric(graph_for(obs['graph']))
    starts=np.random.default_rng(951136).random((obs['restarts'],len(D),2))
    base,raw=solution(D,starts)
    np.testing.assert_allclose(base['nei'],obs['before']['nei'],atol=1e-12,rtol=0)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[(j,pool.submit(step,D,case['link'],eta,starts,raw[3],raw[5],97011+10*j+i))
              for j,case in enumerate(obs['links']) for i,eta in enumerate(INTERMEDIATE)]
        for j,job in jobs:
            obs['links'][j]['strengths'].append(job.result())
    for case in obs['links']:
        case['strengths'].sort(key=lambda p:p['eta'])
    return obs


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('replicates',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--workers',type=int,default=7)
    args=ap.parse_args()
    source=[json.loads(line) for line in args.replicates.read_text(encoding='utf-8').splitlines()]
    observed=next(row for row in source if row['graph']['family']=='real')
    result=run(observed,args.workers)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
