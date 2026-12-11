from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import pdist

from typec_atlas_scan import cost_for_eta,pair_effect,solution
from typec_braess import add_distance,fit,graph_for,metric
from typec_braess_landscape import local_spectrum


def choices(screen):
    strongest = {}
    small_empirical = None
    early_square = None
    for record in screen:
        family = record['family']
        for link in record['links']:
            original = [p for p in link['points'] if np.isclose(4*p['eta']/link['eta_max'],
                                                                  round(4*p['eta']/link['eta_max']),atol=1e-8,rtol=0)]
            for left,right in zip(original,original[1:]):
                delta = right['nei']-left['nei']
                row = (delta,record,link,left,right)
                if delta>0 and (family not in strongest or delta>strongest[family][0]):
                    strongest[family] = row
                if family=='real' and right['eta']<=.02 and (small_empirical is None or delta>small_empirical[0]):
                    small_empirical = row
                if record['cohort']=='square-3x5' and family=='regular' and .10<left['eta']<.20:
                    if early_square is None or delta>early_square[0]:
                        early_square = row
    selected = list(strongest.values())
    for extra in (small_empirical,early_square):
        if extra is not None and extra not in selected:
            selected.append(extra)
    return selected


def bootstrap(R0,R1,hit0,hit1,rng,count=400):
    values = []
    for size in [50]*(count//50):
        n = len(R0)
        w = rng.multinomial(n,np.full(n,1/n),size=size)/n
        mean0,mean1 = w@R0,w@R1
        d0 = np.maximum(w@(R0**2)-mean0**2,0)/np.maximum(mean0,1e-12)**2
        d1 = np.maximum(w@(R1**2)-mean1**2,0)/np.maximum(mean1,1e-12)**2
        values.extend(np.column_stack(((d1-d0).mean(axis=1),w@(hit1.astype(float)-hit0))))
    return np.quantile(values,[.025,.975],axis=0).T.tolist()


def representatives(arrays):
    X,F,_,_,labels,_ = arrays
    dominant = int(np.bincount(labels).argmax())
    ix = np.flatnonzero(labels==dominant)
    return {'best':X[F.argmin()], 'dominant':X[ix[np.argmin(F[ix])]]}


def trace(D,u,v,curve,start):
    paths=[]
    x=start
    a=np.triu_indices(len(D),1)
    dnorm=np.linalg.norm(D[a])
    for point in curve:
        current=add_distance(D,u,v,point['w'])
        previous=pdist(x)
        x,f,g=fit(current,x,warm=True)
        spec=local_spectrum(current,x)
        move=np.linalg.norm(pdist(x)-previous)/dnorm
        paths.append(dict(w=point['w'],eta=point['eta'],F=f,max_grad=g,move=float(move),
                          min_curvature=spec['planar_min'],transverse=spec['transverse_min'],X=x))
    return paths


def crossing(D,u,v,A,B):
    pairs = np.triu_indices(len(D),1)
    scale = np.linalg.norm(D[pairs])
    n = len(D)
    def valid(a,b):
        return (a['min_curvature']>1e-6 and b['min_curvature']>1e-6 and
                max(a['move'],b['move'])<.03 and max(a['max_grad'],b['max_grad'])<1e-4*n and
                np.linalg.norm(pdist(a['X'])-pdist(b['X']))>.001*scale)
    if not all(valid(a,b) for a,b in zip(A,B)):
        return None
    for i in range(len(A)-1):
        da = A[i]['F']-B[i]['F']
        db = A[i+1]['F']-B[i+1]['F']
        if da*db>=0:
            continue
        def evaluation(w):
            K=add_distance(D,u,v,w)
            xa,fa,ga=fit(K,A[i]['X'],warm=True)
            xb,fb,gb=fit(K,B[i]['X'],warm=True)
            return K,xa,fa,ga,xb,fb,gb
        def gap(w):
            _,_,fa,_,_,fb,_=evaluation(w)
            return fa-fb
        try:
            root=brentq(gap,min(A[i]['w'],A[i+1]['w']),max(A[i]['w'],A[i+1]['w']),xtol=1e-10)
        except ValueError:
            continue
        K,a,fa,ga,b,fb,gb=evaluation(root)
        la,lb=(local_spectrum(K,x)['planar_min'] for x in (a,b))
        if abs(fa-fb)>1e-6 or min(la,lb)<=1e-6 or np.linalg.norm(pdist(a)-pdist(b))<.001*scale:
            continue
        return dict(w=root,eta=float(np.linalg.norm((D-K)[pairs])/scale),local_gap=fa-fb,
                    curvature=[la,lb],gradients=[ga,gb],before_gap=da,after_gap=db)
    return None


def return_rate(D,X,directions,eps):
    n=len(D)
    target=np.sqrt(np.mean(D[np.triu_indices(n,1)]**2))
    p=X.shape[1]
    assert p==2
    rigid=np.c_[np.tile([1.,0.],n),np.tile([0.,1.],n),(-X[:,::-1]*[1,-1]).ravel()]
    Q=np.linalg.qr(rigid)[0]
    delta=directions.reshape(len(directions),-1)
    delta=delta-(delta@Q)@Q.T
    delta=delta/np.linalg.norm(delta,axis=1)[:,None]
    base=pdist(X)
    result=[]
    for e in eps:
        hits=[]
        for step in delta:
            y,_,_=fit(D,X+step.reshape(X.shape)*e*target*np.sqrt(n),warm=True)
            hits.append(np.sqrt(np.mean((pdist(y)-base)**2))<.001*target)
        result.append(np.array(hits,dtype=bool))
    return result


def refine(data,raw,restarts,seed):
    screen_delta,record,link,left,right=data
    D=metric(graph_for(raw))
    iu=np.triu_indices(len(D),1)
    norm=np.linalg.norm(D[iu])
    u,v=link['u'],link['v']
    effect=pair_effect(D,u,v)[iu]
    rng=np.random.default_rng(seed)
    starts=rng.random((restarts,len(D),3))
    grid=np.linspace(left['eta'],right['eta'],7)
    arrays, curve = [], []
    for eta in grid:
        w=cost_for_eta(effect,norm,eta,link['hop'],link['eta_max'])
        stats,arr=solution(add_distance(D,u,v,w),starts[:,:,:2])
        arrays.append(arr)
        curve.append(dict(eta=float(eta),w=float(w),affected=int(np.sum(effect>w+1e-10)),**stats))
    ci,bci=bootstrap(arrays[0][3],arrays[-1][3],arrays[0][5],arrays[-1][5],rng)
    changes=[b['nei']-a['nei'] for a,b in zip(curve,curve[1:])]
    j=int(np.argmax(changes))
    short_ci,_=bootstrap(arrays[j][3],arrays[j+1][3],arrays[j][5],arrays[j+1][5],rng)
    old, new = representatives(arrays[0]),representatives(arrays[-1])
    A={label:trace(D,u,v,curve,x) for label,x in old.items()}
    B={label:trace(D,u,v,curve[::-1],x)[::-1] for label,x in new.items()}
    rank_events=[]
    for l,a in A.items():
        for rr,b in B.items():
            event=crossing(D,u,v,a,b)
            if event:
                rank_events.append(dict(before_branch=l,after_branch=rr,**event))
    active_kinks=[w for w in link['kinks'] if curve[-1]['w']-1e-10<=w<=curve[0]['w']+1e-10]
    ref=A['dominant']
    ret=None
    if min(x['min_curvature'] for x in ref)>1e-6 and max(x['move'] for x in ref)<.025:
        eps=[.025,.1,.25]
        directions=rng.normal(size=(40,len(D),2))
        arr=[]
        for r in [ref[0],ref[-1]]:
            arr.append(return_rate(add_distance(D,u,v,r['w']),r['X'],directions,eps))
        ret=[]
        for e,a,b in zip(eps,*arr):
            ids=rng.integers(40,size=(800,40))
            ret.append(dict(epsilon=e,before=float(a.mean()),after=float(b.mean()),
                            delta_ci=np.quantile((b[ids].astype(float)-a[ids]).mean(axis=1),[.025,.975]).tolist()))
    p3=[]
    p3_arr=[]
    for p in (curve[0],curve[-1]):
        stats,arr=solution(add_distance(D,u,v,p['w']),starts)
        p3_arr.append(arr)
        p3.append(stats)
    p3_ci,_=bootstrap(p3_arr[0][3],p3_arr[1][3],p3_arr[0][5],p3_arr[1][5],rng)
    all_branches= {k:{label:[{key:v for key,v in r.items() if key!='X'} for r in rows] for label,rows in val.items()}
                   for k,val in [('from_left',A),('from_right',B)]}
    return dict(cohort=record['cohort'],family=record['family'],index=record['index'],band=link['band'],
                n=raw['n'],m=raw['m'],u=u,v=v,hop=link['hop'],eta_max=link['eta_max'],screen_delta=screen_delta,
                p2=curve,ci=ci,best_hit_ci=bci,biggest_substep=j,substep_ci=short_ci,restarts=restarts,
                kink_costs=active_kinks,rank_events=rank_events,return_rates=ret,p3=p3,p3_ci=p3_ci,branches=all_branches)


def main(catalog,screen,output,restarts,workers):
    g=json.loads(catalog.read_text(encoding='utf-8'))['graphs']
    rows=[json.loads(line) for line in screen.read_text(encoding='utf-8').splitlines()]
    selected=choices(rows)
    with ProcessPoolExecutor(max_workers=workers) as pool, output.open('w',encoding='utf-8') as f:
        for fut in as_completed([pool.submit(refine,data,g[data[1]['index']],restarts,34088+data[1]['index'])
                                for data in selected]):
            result=fut.result()
            f.write(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n')
            f.flush()
            print(result['family'],result['cohort'],tuple(np.round(result['ci'],6)),
                  len(result['rank_events']),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('catalog',type=Path)
    ap.add_argument('screen',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--restarts',type=int,default=96)
    ap.add_argument('--workers',type=int,default=4)
    params=ap.parse_args()
    main(params.catalog,params.screen,params.output,params.restarts,params.workers)
