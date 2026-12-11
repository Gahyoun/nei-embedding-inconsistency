from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial.distance import pdist

from typec_atlas_scan import pair_effect
from typec_braess import add_distance, clusters, ensemble, fit, metric
from typec_grid_fss_fold import solve_fold


def cases():
    for length in (5, 7, 9, 11, 13, 15, 17, 21):
        for position in ('mid-ends','edge-ends','interior-span4'):
            if position=='interior-span4' and length==5:
                continue
            yield 3,length,position
    for length in (5,7,9,11):
        yield length,length,'mid-ends'
    for length in (5,7,9):
        yield length,length,'diagonal'


def setup(width,length,position):
    nodes=list(np.ndindex(width,length))
    graph=nx.grid_2d_graph(width,length)
    D=metric(graph,nodes)
    r,c=width//2,length//2
    endpoints={
        'mid-ends':((r,0),(r,length-1)),
        'edge-ends':((0,0),(0,length-1)),
        'interior-span4':((r,c-2),(r,c+2)),
        'diagonal':((0,0),(width-1,length-1)),
    }[position]
    return D,tuple(nodes.index(p) for p in endpoints),endpoints


def stretch(old,width,length):
    old=np.asarray(old).reshape(3,5,2)
    output=np.empty((width,length,2))
    for r in range(width):
        source=2*r/(width-1)
        lo=int(source)
        mix=source-lo
        row=(1-mix)*old[lo]+mix*old[min(lo+1,2)]
        for j in range(2):
            output[r,:,j]=np.interp(np.linspace(0.,4.,length),np.arange(5),row[:,j])
    return output.reshape((-1,2))*(length-1)/4


def track_fold(D,indices,d,effect,edge,x,w0,w1,hop):
    scale=np.linalg.norm(d)
    original=pdist(x)
    next_x,_,_=fit(add_distance(D,*edge,w1),x,warm=True)
    total_movement=np.linalg.norm(pdist(next_x)-original)/scale
    if total_movement<.014:
        # A fold can connect minima close in shape. The cold search also seeds
        # the augmented equations directly at selected sampled minima.
        return None
    left,right=w0,w1
    current=x
    for _ in range(12):
        mid=(left+right)/2
        x1,_,resid=fit(add_distance(D,*edge,mid),current,warm=True)
        dist=np.linalg.norm(pdist(x1)-pdist(current))/scale
        if dist<.009 and resid<1e-4*len(D):
            left,current=mid,x1
        else:
            right=mid
    root=solve_fold(current,d,effect,left,(1.,hop),indices)
    if root is None or root['stable_side']!=-1:
        return None
    if left-.015*(w1-w0)>root['w'] or root['w']>right+.015*(w1-w0) or root['from_distance']>.025:
        return None
    root['tracked_from']=[float(w0),float(w1)]
    root['last_bracket']=[float(left),float(right)]
    return root


def worker(index,case,reference,restarts,levels,boost=False):
    width,length,position=case
    D,edge,ends=setup(*case)
    ij=np.triu_indices(len(D),1)
    d=D[ij]
    effect=pair_effect(D,*edge)[ij]
    hop=float(D[edge])
    rng=np.random.default_rng(281918+1307*index+int(boost)*8190)
    noisy=rng.random((restarts,len(D),2))
    layout=np.array(list(np.ndindex(width,length)),dtype=float)
    chord=stretch(reference,width,length)
    anchors=np.stack([layout,chord,chord+rng.normal(size=chord.shape)*.18,
                      chord+rng.normal(size=chord.shape)*.45])
    starts=np.concatenate([noisy,anchors])
    base_grid=np.linspace(1,hop,levels)
    grid=np.unique(np.r_[base_grid,1+(hop-1)*np.array([.17,.27,.43,.61,.77])])
    results=[]
    counts=[]
    attempts=0
    for t,w in enumerate(grid[:-1]):
        D1=add_distance(D,*edge,w)
        X,F,G,R=ensemble(D1,starts)
        labels=clusters(R,F,D1)
        occupancy=np.bincount(labels)
        order=list(dict.fromkeys([*np.argsort(-occupancy,kind='stable')[:5],0,int(labels[-3])]))[:7]
        counts.append(dict(w=float(w), nei=float(np.mean(R.var(axis=0)/R.mean(axis=0)**2)),
                           shapes=len(occupancy),largest=float(occupancy.max()/len(F)),
                           best_F=float(F.min()),max_gradient=float(G.max())))
        for ranked,label in enumerate(order):
            ii=np.flatnonzero(labels==label)
            ii=ii[np.argmin(F[ii])]
            if G[ii]>1e-4*len(D):
                continue
            x=X[ii]
            root=track_fold(D,ij,d,effect,edge,x,float(w),float(grid[t+1]),hop)
            attempts+=1
            if root is None and ranked<=1 and (t%3==0 or boost):
                # A direct augmented solve also looks for a fold when the branch
                # has no conspicuous motion in the continuation step.
                root=solve_fold(x,d,effect,float(w),(1.,hop),ij)
                if root is not None and (root['stable_side']!=-1 or root['w']<=w or root['from_distance']>.018):
                    root=None
            if root is None:
                continue
            match=next((p for p in results if abs(root['w']-p['w'])<1e-5 and abs(root['stress']-p['stress'])<1e-3),None)
            if match is None:
                root['detections']=1
                root['initial_occupancy']=float(occupancy[label]/len(F))
                root['initial_stress_gap']=float(F[ii]-F.min())
                results.append(root)
            else:
                match['detections']+=1
    results.sort(key=lambda item:-item['w'])
    return dict(index=index,width=width,length=length,placement=position,n=len(D),ell=hop,
                link=ends,attempts=attempts,restarts=len(starts),levels=len(grid),curves=counts,folds=results)


def run(output,ref,restarts,levels,workers,only=None,boost=False):
    jobs=list(enumerate(cases()))
    if only is not None:
        jobs=[(i,c) for i,c in jobs if only in f'{c[0]}x{c[1]}-{c[2]}']
    reference=ref['critical_positions']
    with ProcessPoolExecutor(max_workers=workers) as pool,output.open('w',encoding='utf-8') as f:
        tasks=[pool.submit(worker,i,c,reference,restarts,levels,boost) for i,c in jobs]
        for task in as_completed(tasks):
            record=task.result()
            f.write(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n')
            f.flush()
            print(record['width'],record['length'],record['placement'],[round(p['w'],6) for p in record['folds']],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--restarts',type=int,default=18)
    p.add_argument('--levels',type=int,default=9)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--only')
    p.add_argument('--boost',action='store_true')
    a=p.parse_args()
    run(a.output,json.loads(a.reference.read_text(encoding='utf-8')),a.restarts,a.levels,a.workers,a.only,a.boost)
