from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import brentq

from scipy.spatial.distance import pdist

from typec_braess import add_distance,ensemble,fit,graph_for,metric,partition,clusters


FRACTIONS = (.25,.50,.75,1.)


def pair_effect(D,u,v):
    # Each entry activates when w falls below its original shortest-path slack.
    a = D[:,u,None]+D[v,None,:]
    b = D[:,v,None]+D[u,None,:]
    return D-np.minimum(a,b)


def make_plan(g,seed):
    D = metric(graph_for(g))
    iu = np.triu_indices(len(D),1)
    d = D[iu]
    nd = np.linalg.norm(d)
    low = d[d>1].min()
    high = np.quantile(d[d>1],.8,method='higher')
    choices = [('short',np.flatnonzero(d==low)),('long',np.flatnonzero(d>=max(low+1,high)))]
    rng = np.random.default_rng(seed)
    links = []
    for band,subset in choices:
        if not len(subset):
            continue
        best = None
        for idx in rng.choice(subset,size=min(32,len(subset)),replace=False):
            u,v = [int(x[idx]) for x in iu]
            effect = pair_effect(D,u,v)[iu]
            capacity = float(np.linalg.norm(np.maximum(0.,effect-1))/nd)
            score = (capacity,np.count_nonzero(effect>1))
            if best is None or score>best[0]:
                best = score,dict(u=u,v=v,band=band,hop=float(D[u,v]),eta_max=capacity,
                                  affected_unit=int(np.sum(effect>1)),
                                  kinks=sorted(float(x) for x in np.unique(effect) if 1<x<D[u,v]))
        links.append(best[1])
    return dict(g,links=links)


def add_common_targets(plans):
    groups = {}
    for graph in plans:
        links = [r for r in graph['links'] if r['band']=='long'] or graph['links']
        groups.setdefault(graph['cohort'],[]).append(links[0]['eta_max'])
    for graph in plans:
        links = [r for r in graph['links'] if r['band']=='long'] or graph['links']
        links[0]['common_eta'] = min(groups[graph['cohort']])


def solution(D,starts):
    X,F,G,R = ensemble(D,starts)
    scale = len(D)*D.mean()
    for i in np.flatnonzero(G>1e-5*scale):
        rng = np.random.default_rng(19422+int(i))
        for attempt in range(3):
            init = X[i] if attempt==0 else X[i]+rng.normal(size=X[i].shape)*(1e-4*D.mean())
            x,f,g = fit(D,init,warm=True)
            if g<G[i] and f<=F[i]+1e-8*max(1,F[i]):
                X[i],F[i],G[i],R[i] = x,f,g,pdist(x)
            if G[i]<=1e-5*scale:
                break
    assigned = clusters(R,F,D)
    b,w = partition(R,assigned)
    counts = np.bincount(assigned)
    best = F-F.min() <= 1e-7*max(1,F.min())
    return dict(nei=float((b+w).mean()), between=float(b.mean()), within=float(w.mean()),
                n_eff=float(len(F)**2/np.sum(counts**2)), best_hit=float(best.mean()),
                F=float(F.min()), gradient=float(G.max()), relative_gradient=float(G.max()/scale)), (X,F,G,R,assigned,best)


def cost_for_eta(effect,dnorm,eta,hop,eta_max):
    if abs(eta-eta_max)<1e-12:
        return 1.
    if eta==0:
        return hop
    return brentq(lambda w: np.linalg.norm(np.maximum(effect-w,0))/dnorm-eta,1.,hop,xtol=1e-11)


def evaluate(plan,repeats,index):
    g = graph_for(plan)
    D = metric(g)
    iu = np.triu_indices(len(D),1)
    d = D[iu]
    nd = np.linalg.norm(d)
    M = np.linalg.pinv(nx.laplacian_matrix(g,nodelist=range(len(D))).toarray().astype(float),hermitian=True)
    starts = np.random.default_rng(266719+index).random((repeats,len(D),2))
    base,_ = solution(D,starts)
    for link in plan['links']:
        u,v = link['u'],link['v']
        effect = pair_effect(D,u,v)[iu]
        a = M[:,u]-M[:,v]
        eta_max = link['eta_max']
        grid = {round(f*eta_max,13) for f in FRACTIONS}
        if 'common_eta' in link:
            grid.add(round(link['common_eta'],13))
        out = [dict(eta=0.,w=float(D[u,v]),affected=0,**base)]
        for eta in sorted(grid):
            w = cost_for_eta(effect,nd,eta,link['hop'],eta_max)
            D1 = add_distance(D,u,v,w)
            s = (D-D1)[iu]
            assert np.isclose(np.linalg.norm(s)/nd,eta,atol=4e-12,rtol=0)
            stats,_ = solution(D1,starts)
            gain = (a@a)/(np.trace(M)*(w+a[u]-a[v]))
            out.append(dict(eta=eta,w=w,affected=int(np.sum(s>1e-10)),relative_path_gain=float(s.sum()/d.sum()),
                            relative_resistance_gain=float(gain), **stats))
        link['points'] = out
    result = {k:v for k,v in plan.items() if k not in ('edges','degree','block_labels','blocks')}
    return dict(result,index=index,repeats=repeats)


def main(catalog,output,repeats,workers):
    records = json.loads(catalog.read_text(encoding='utf-8'))
    plans = [make_plan(g,23718+i) for i,g in enumerate(records['graphs'])]
    add_common_targets(plans)
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool, output.open('w',encoding='utf-8') as f:
        tasks = [pool.submit(evaluate,g,repeats,i) for i,g in enumerate(plans)]
        for future in as_completed(tasks):
            row = future.result()
            results[row['index']] = row
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            f.flush()
            print(len(results),len(plans),row['cohort'],row['family'],[
                (r['band'],round(r['eta_max'],4),
                 round(max(y['nei']-x['nei'] for x,y in zip(r['points'],r['points'][1:])),5))
                for r in row['links']],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('catalog',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--restarts',type=int,default=16)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    main(args.catalog,args.output,args.restarts,args.workers)
