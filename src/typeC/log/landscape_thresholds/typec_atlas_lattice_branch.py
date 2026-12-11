import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from typec_atlas_refine import trace
from typec_atlas_scan import solution
from typec_braess import add_distance,graph_for,metric


def compare(catalog,zoom):
    index,g = next((j,g) for j,g in enumerate(catalog['graphs'])
                   if g['family']=='regular' and g['cohort']=='square-3x5')
    result = next(x for x in zoom if x['family']=='regular')
    a,b = [next(p for p in result['points'] if p['w']==w) for w in (2.07,2.04)]
    u,v = result['u'],result['v']
    D = metric(graph_for(g))
    pairs=np.triu_indices(len(D),1)
    scale=np.linalg.norm(D[pairs])
    starts=np.random.default_rng(43218+index).random((result['repeats'],len(D),2))
    arrays=[solution(add_distance(D,u,v,p['w']),starts)[1] for p in (a,b)]
    costs = [dict(w=float(w),eta=float(np.linalg.norm((D-add_distance(D,u,v,w))[pairs])/scale))
             for w in np.linspace(b['w'],a['w'],7)]
    before,after=arrays
    X,F,_,R,groups,_=after
    old_dist=before[3]
    labels=np.argsort(-np.bincount(groups),kind='stable')
    branch=[]
    for group in labels:
        member=np.flatnonzero(groups==group)
        if len(member)<2:
            continue
        rep=member[np.argmin(F[member])]
        path=trace(D,u,v,costs,X[rep])
        earlier=pdist(path[-1]['X'])
        old_target=add_distance(D,u,v,a['w'])
        cutoff=1e-3*np.sqrt(np.mean(old_target[pairs]**2))
        same=np.sqrt(np.mean((old_dist-earlier)**2,axis=1))<cutoff
        branch.append(dict(after_group=int(group),before_hits=int(same.sum()),after_hits=len(member),
                           before_gap=path[-1]['F']-float(before[1].min()),after_gap=path[0]['F']-float(F.min()),
                           path=[{k:v for k,v in p.items() if k!='X'} for p in path]))
    return dict(w_before=a['w'],w_after=b['w'],restarts=len(R),branches=branch)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('catalog',type=Path)
    ap.add_argument('zoom',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    data=compare(json.loads(args.catalog.read_text(encoding='utf-8')),json.loads(args.zoom.read_text(encoding='utf-8')))
    args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
