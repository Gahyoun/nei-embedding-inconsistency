from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from typec_atlas_scan import pair_effect
from typec_braess import add_distance, clusters, ensemble, fit
from typec_grid_fold_sweep import setup,track_fold
from typec_grid_fss_fold import solve_fold


def transfer(X,old_length,length,scaled):
    rows=np.asarray(X).reshape(3,old_length,2)
    source=np.arange(old_length)
    target=np.linspace(0.,old_length-1,length)
    mapped=np.stack([np.stack([np.interp(target,source,row[:,j]) for j in range(2)],axis=1) for row in rows])
    return mapped.reshape(-1,2)*((length-1)/(old_length-1) if scaled else 1)


def augment(case,references,restarts):
    width,length,position=case['width'],case['length'],case['placement']
    D,edge,_=setup(width,length,position)
    ix=np.triu_indices(len(D),1)
    d=D[ix]
    scale=np.linalg.norm(d)
    effect=pair_effect(D,*edge)[ix]
    hop=case['ell']
    rs=np.random.default_rng(61940+case['index'])
    starters=[]
    for old in sorted(references,key=lambda r:abs(r['length']-length))[:3]:
        for f in old['folds'][:2]:
            x=transfer(f['positions'],old['length'],length,position!='interior-span4')
            v=transfer(f['mode'],old['length'],length,False)
            starters.extend([x,x+.28*v,x-.28*v])
    starts=np.concatenate([rs.random((restarts,len(D),2)),np.stack(starters)])
    samples=sorted((r['length'],r['folds'][0]['w']/r['ell']) for r in references)
    guess=float(hop*np.interp(length,*np.transpose(samples)))
    lower,upper=max(1,guess-.16*hop),min(hop,guess+.16*hop)
    grid=np.linspace(lower,upper,23)
    folds=[]
    attempts=0
    for attempted,w in enumerate(grid):
        if w>=hop:
            continue
        cur=add_distance(D,*edge,w)
        X,F,G,R=ensemble(cur,starts)
        ids=clusters(R,F,cur)
        counts=np.bincount(ids)
        levels=list(dict.fromkeys([*np.argsort(-counts,kind='stable')[:6],*ids[restarts:].tolist()]))[:12]
        for label in levels:
            off=np.flatnonzero(ids==label)
            j=off[np.argmin(F[off])]
            if G[j]>1e-4*len(D):
                continue
            x=X[j]
            w1=min(hop,w+.025*hop)
            root=track_fold(D,ix,d,effect,edge,x,float(w),float(w1),hop)
            if root is None and attempted%3==0:
                root=solve_fold(x,d,effect,float(w),(1.,hop),ix)
                if root is not None and (root['w']<=w or root['stable_side']!=-1 or root['from_distance']>.022):
                    root=None
            attempts+=1
            if root is None:
                continue
            old=next((r for r in folds if abs(r['w']-root['w'])<1e-5 and abs(r['stress']-root['stress'])<1e-3),None)
            if old is None:
                root['detections']=1
                root['initial_occupancy']=float(counts[label]/len(F))
                root['initial_stress_gap']=float(F[j]-F.min())
                root['search']='transfer'
                folds.append(root)
            else:
                old['detections']+=1
    folds.sort(key=lambda x:-x['w'])
    return dict(index=case['index'],width=width,length=length,placement=position,ell=hop,n=len(D),
                attempts=attempts,search_interval=[lower,upper],restarts=len(starts),folds=folds)


def main(source,output,restarts,workers,supplement=None):
    cases=[json.loads(x) for x in source.read_text(encoding='utf-8').splitlines()]
    if supplement is None:
        extra=[x for x in cases if x['width']==3 and not x['folds']]
    else:
        cases += [json.loads(x) for x in supplement.read_text(encoding='utf-8').splitlines()]
        targets=[(n,'mid-ends') for n in (19,23,25,29,33)]+[(n,'edge-ends') for n in (19,25,29)]
        extra=[dict(index=100+i,width=3,length=n,placement=position,ell=float(n-1))
               for i,(n,position) in enumerate(targets)]
    with ProcessPoolExecutor(max_workers=workers) as pool, output.open('w',encoding='utf-8') as f:
        jobs=[pool.submit(augment,x,[y for y in cases if y['width']==3 and y['placement']==x['placement'] and y['folds']],
                          restarts) for x in extra]
        for future in as_completed(jobs):
            row=future.result()
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            f.flush()
            print(row['length'],row['placement'],[round(p['w'],6) for p in row['folds']],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--restarts',type=int,default=32)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--supplement',type=Path)
    args=ap.parse_args()
    main(args.source,args.output,args.restarts,args.workers,args.supplement)
