from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from typec_atlas_refine import bootstrap,representatives,trace
from typec_atlas_scan import pair_effect,solution
from typec_braess import add_distance,fit,graph_for,metric


def fit_at(D,e,w,starts):
    changed=add_distance(D,*e,w)
    s=(D-changed)[np.triu_indices(len(D),1)]
    result,(_,_,_,R,_,best)=solution(changed,starts)
    return dict(w=w,eta=float(np.linalg.norm(s)/np.linalg.norm(D[np.triu_indices(len(D),1)])),
                affected=int(np.sum(s>1e-10)),**result),R,best


def verify_crossing(D,record):
    event=record['rank_events'][0]
    w=event['w']
    u,v=record['u'],record['v']
    starts=np.random.default_rng(34088+record['index']).random((record['restarts'],len(D),3))[:,:,:2]
    curve=record['p2']
    seeds=[]
    for i,label in [(0,event['before_branch']),(-1,event['after_branch'])]:
        _,fits=solution(add_distance(D,u,v,curve[i]['w']),starts)
        path=curve if i==0 else curve[::-1]
        states=trace(D,u,v,path,representatives(fits)[label])
        seeds.append(min(states,key=lambda r:abs(r['w']-w))['X'])
    iu=np.triu_indices(len(D),1)
    effect=pair_effect(D,u,v)[iu]
    active=effect>w
    def at(cost):
        E=add_distance(D,u,v,cost)
        return [fit(E,x,warm=True) for x in seeds]
    (a,fa,_),(b,fb,_)=at(w)
    assert abs(fa-fb)<1e-6
    predicted=-2*np.sum((pdist(a)-pdist(b))[active])
    gaps=[aa[1]-bb[1] for aa,bb in [at(w-.0001),at(w+.0001)]]
    finite=(gaps[1]-gaps[0])/.0002
    return dict(w=w,eta=event['eta'],active=int(active.sum()),slope=float(predicted),finite=float(finite),
                nearest_kink=float(np.min(np.abs(np.unique(effect[effect>1])-w))))


def run(catalog,source,output,repeats,workers):
    graph=json.loads(catalog.read_text(encoding='utf-8'))['graphs']
    records=[json.loads(x) for x in source.read_text(encoding='utf-8').splitlines()]
    out=[]
    select=[r for r in records if (r['cohort']=='square-3x5' and r['p2'][0]['eta']<.2) or r['family']=='RGG-MST']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for g in select:
            regular=g['family']=='regular'
            D=metric(graph_for(graph[g['index']]))
            w=np.array([2.18,2.14,2.10,2.07,2.04,2.02,2.,1.98,1.96,1.93,1.90,1.86,1.81] if regular else
                       [18.35,18.,17.9015297678,17.6,17.3,17.,16.94,16.7,16.5,16.25,16.,15.82,15.64,15.45])
            starts=np.random.default_rng(43218+g['index']).random((repeats,len(D),2))
            rows={}
            tasks={pool.submit(fit_at,D,(g['u'],g['v']),c,starts):i for i,c in enumerate(w)}
            for job in as_completed(tasks):
                rows[tasks[job]]=job.result()
            base,R0,b0=rows[0]
            curve=[]
            rng=np.random.default_rng(7010+g['index'])
            for j in range(len(rows)):
                r,R,b=rows[j]
                r['delta_from_first_ci']=bootstrap(R0,R,b0,b,rng)[0]
                if j>0:
                    previous=rows[j-1]
                    r['step_ci']=bootstrap(previous[1],R,previous[2],b,rng)[0]
                curve.append(r)
            crossing=verify_crossing(D,g) if g['rank_events'] else None
            out.append(dict(cohort=g['cohort'],family=g['family'],n=g['n'],m=g['m'],u=g['u'],v=g['v'],
                            repeats=repeats,points=curve,crossing=crossing,kink_costs=g['kink_costs']))
            print(g['cohort'],g['family'],crossing,flush=True)
    output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('catalog',type=Path)
    ap.add_argument('refined',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--restarts',type=int,default=128)
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    run(a.catalog,a.refined,a.output,a.restarts,a.workers)
