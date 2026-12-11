from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.optimize import brentq

from typec_braess import add_distance, bootstrap, ensemble, fit, graph_for, relvar


def local_spectrum(D,X):
    n,p = X.shape
    d = cdist(X,X)
    np.fill_diagonal(d,1.)
    w = 1-D/d
    np.fill_diagonal(w,0.)
    S = np.diag(w.sum(axis=1))-w
    dr = X[:,None]-X[None,:]
    g = 2*(S@X)
    pair = 2*(w[:,:,None,None]*np.eye(p)+(D/d**3)[:,:,None,None]*dr[:,:,:,None]*dr[:,:,None,:])
    H = -pair
    ii = np.arange(n)
    H[ii,ii] = pair.sum(axis=1)
    H = H.transpose(0,2,1,3).reshape(n*p,n*p)
    assert p==2
    rigid = np.c_[np.tile([1.,0.],n),np.tile([0.,1.],n),(-X[:,::-1]*[1,-1]).ravel()]
    Q = np.linalg.qr(rigid,mode='complete')[0][:,3:]
    N = np.linalg.qr(np.c_[np.ones(n),X],mode='complete')[0][:,3:]
    return dict(planar_min=float(np.linalg.eigvalsh(Q.T@H@Q)[0]),
                transverse_min=float(np.linalg.eigvalsh(N.T@S@N)[0]),
                grad=float(np.max(np.abs(g))))


def quotients(graph,D,X,summary,limit=2000):
    aut = list(islice(nx.algorithms.isomorphism.GraphMatcher(graph,graph).isomorphisms_iter(),limit+1))
    perm = np.array([[p[i] for i in range(len(graph))] for p in aut[:limit]],dtype=int)
    tol = 1e-3*np.sqrt(np.mean(D[np.triu_indices(len(D),1)]**2))
    distinct = []
    for group in summary['groups']:
        pos = X[group['example']]
        original = pdist(pos)
        sorted_r = np.sort(original)
        hit = None
        for shape in distinct:
            if np.sqrt(np.mean((sorted_r-shape['sorted'])**2))>=tol:
                continue
            if any(np.sqrt(np.mean((pdist(pos[p])-shape['original'])**2))<tol for p in perm):
                hit = shape
                break
        if hit:
            hit['count'] += group['n']
            hit['ids'].append(group['id'])
        else:
            distinct.append(dict(sorted=sorted_r,original=original,count=group['n'],ids=[group['id']],
                                 F=group['F'],example=group['example']))
    return dict(automorphisms_used=len(perm),complete_automorphisms=len(aut)<=limit,
                groups=[{k:v for k,v in group.items() if k not in ('sorted','original')}
                        for group in sorted(distinct,key=lambda item:-item['count'])])


def follow(D,u,v,start,direction):
    W = D[u,v]
    rows = []
    x = start
    tau = np.linspace(0,1,81)
    if direction=='minus':
        tau = tau[::-1]
    old = None
    for t in tau:
        current = add_distance(D,u,v,W-t*(W-1))
        x,f,grad = fit(current,x,warm=True)
        R = pdist(x)
        spec = local_spectrum(current,x)
        movement = None if old is None else float(np.sqrt(np.mean((R-old)**2)))
        rows.append(dict(t=float(t),F=f,movement=movement,**spec))
        old = R
    return sorted(rows,key=lambda r:r['t'])


def cross_florentine(D,u,v,Xa,Xb,paths):
    first,second = [p['points'] for p in paths if p['direction']=='plus'][:2]
    W = D[u,v]
    def difference(t):
        current = add_distance(D,u,v,W-t*(W-1))
        a,fa,_ = fit(current,Xa,warm=True)
        b,fb,_ = fit(current,Xb,warm=True)
        return fa-fb,a,b,current
    g1 = np.array([a['F']-b['F'] for a,b in zip(first,second)])
    crossings = []
    for j in np.flatnonzero(g1[:-1]*g1[1:]<0):
        t = brentq(lambda t:difference(t)[0],first[j]['t'],first[j+1]['t'],xtol=1e-10)
        gap,a,b,current = difference(t)
        if abs(gap)>1e-6:
            raise RuntimeError('Branch gap did not close.')
        i, k = np.triu_indices(len(D),1)
        active = (current<D-1e-8)[i,k]
        prediction = 2*(W-1)*np.sum((pdist(a)-pdist(b))[active])
        numerical = (difference(t+1e-5)[0]-difference(t-1e-5)[0])/(2e-5)
        crossings.append(dict(t=t,cost=float(W-t*(W-1)),gap=gap,n_active=int(active.sum()),
                              slope_predicted=float(prediction),slope_numeric=numerical,
                              planar_H=[local_spectrum(current,y)['planar_min'] for y in (a,b)]))
    np.testing.assert_allclose([difference(0)[0],difference(1)[0]],g1[[0,-1]],atol=1e-5)
    return dict(initial_gap=float(g1[0]),final_gap=float(g1[-1]),crossings=crossings)


def sensitivity(D,u,v,target_saving):
    W = D[u,v]
    upper = np.triu_indices(len(D),1)
    def savings(w):
        return float((D-add_distance(D,u,v,w))[upper].mean())
    w = brentq(lambda w:savings(w)-target_saving,1,W)
    D1 = add_distance(D,u,v,w)
    starts = np.random.default_rng(67187).random((256,len(D),3))
    out = dict(cost=w,mean_saving=savings(w),dimensions={})
    for p in (2,3):
        _,_,_,R0 = ensemble(D,starts[:,:,:p])
        _,_,_,R1 = ensemble(D1,starts[:,:,:p])
        out['dimensions'][p] = dict(before=float(relvar(R0).mean()),after=float(relvar(R1).mean()),
                                    ci=bootstrap(R0,R1,np.random.default_rng(7123+p)))
    return out


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('--folder',type=Path,default=Path.cwd())
    folder = arg.parse_args().folder
    screen = [json.loads(line) for line in (folder/'braess_screen.jsonl').read_text(encoding='utf-8').splitlines()]
    val = json.loads((folder/'braess_validation.json').read_text(encoding='utf-8'))
    records = []
    with np.load(folder/'braess_validation.npz') as arrays:
        for i,s in enumerate(val):
            if s['graph_id'] not in ('florentine-real-0','florentine-rgg-4','karate-rgg-3'):
                continue
            meta = next(k for k in screen if (k['cohort'],k['family'],k['rep'])==(s['cohort'],s['family'],s['rep']))
            base = graph_for(meta)
            after = base.copy()
            u,v = s['u'],s['v']
            after.add_edge(u,v)
            Ds = [arrays[f'item{i}_D'],arrays[f'item{i}_D1']]
            Xs = [arrays[f'item{i}_X0'],arrays[f'item{i}_X1']]
            geometry = {}
            if meta['positions'] is not None:
                Z = np.asarray(meta['positions'])
                geometry['length_over_radius'] = float(np.linalg.norm(Z[u]-Z[v])/max(np.linalg.norm(Z[a]-Z[b]) for a,b in base.edges))
            summaries = []
            paths = []
            for j,(label,g,D,X) in enumerate(zip(('before','after'),(base,after),Ds,Xs)):
                q = quotients(g,D,X,s['dimensions']['2'][label])
                for group in q['groups'][:5]:
                    group['spectrum'] = local_spectrum(D,X[group['example']])
                summaries.append(dict(side=label,**q))
                candidates = q['groups'][:3]
                for k,item in enumerate(candidates):
                    paths.append(dict(direction='plus' if j==0 else 'minus',start_rank=k+1,weight=item['count'],
                                      points=follow(Ds[0],u,v,X[item['example']],'plus' if j==0 else 'minus')))
            record = dict(graph_id=s['graph_id'],geometry=geometry,basins=summaries,continuation=paths)
            if s['graph_id']=='florentine-real-0':
                a,b = [Xs[0][g['example']] for g in summaries[0]['groups'][:2]]
                record['gap_crossing'] = cross_florentine(Ds[0],u,v,a,b,paths)
            elif s['graph_id']=='florentine-rgg-4':
                real_saving = next(r for r in val if r['graph_id']=='florentine-real-0')['screen']['average_shortening']
                record['matched_saving'] = sensitivity(Ds[0],u,v,real_saving)
            records.append(record)
            print(s['graph_id'],[(x['automorphisms_used'],len(x['groups'])) for x in summaries],flush=True)
    (folder/'braess_landscape.json').write_text(json.dumps(records,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
