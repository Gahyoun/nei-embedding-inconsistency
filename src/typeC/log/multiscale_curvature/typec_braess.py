from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist, pdist


def metric(graph, label=None):
    nodes = list(graph) if label is None else label
    return shortest_path(nx.to_numpy_array(graph, nodelist=nodes, weight=None),
                         directed=False, unweighted=True)


def add_distance(D, u, v, w=1.):
    return np.minimum(D, np.minimum(D[:,u,None]+w+D[v,None,:], D[:,v,None]+w+D[u,None,:]))


def rgg(n,m,rng):
    iu = np.triu_indices(n,1)
    for _ in range(60000):
        xy = rng.random((n,2))
        rs = pdist(xy)
        ix = np.argpartition(rs,m-1)[:m]
        u,v = iu[0][ix],iu[1][ix]
        if np.any(np.bincount(np.r_[u,v],minlength=n)==0):
            continue
        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from(zip(u,v))
        if nx.is_connected(graph):
            return graph, xy.tolist()
    raise RuntimeError('No connected RGG found')


def fit(D, x, warm=False):
    n,p = x.shape
    mask = ~np.eye(n,dtype=bool)

    def parts(z):
        r = cdist(z,z)
        np.fill_diagonal(r,1)
        a = np.divide(D,np.maximum(r,1e-12))
        return r, a

    def fg(z):
        z = z.reshape((n,p))
        r,a = parts(z)
        residual = (r-D)[mask]
        g = 2*(n*(z-z.mean(axis=0))-a.sum(axis=1)[:,None]*z+a@z)
        return .5*(residual@residual),g.ravel()

    x = x-x.mean(axis=0)
    if not warm:
        for _ in range(25):
            _,a = parts(x)
            x = (a.sum(axis=1)[:,None]*x-a@x)/n
    res = minimize(fg,x.ravel(),jac=True,method='L-BFGS-B',
                   options={'maxiter':800,'ftol':1e-14,'gtol':1e-8,'maxcor':12})
    y = res.x.reshape((n,p))
    return y-y.mean(axis=0), float(res.fun), float(np.max(np.abs(res.jac)))


def ensemble(D,starts):
    result = [fit(D,x) for x in starts]
    X,F,grad = [np.array(x) for x in zip(*result)]
    return X,F,grad,np.array([pdist(x) for x in X])


def relvar(R):
    return np.var(R,axis=0)/np.maximum(np.mean(R,axis=0),1e-12)**2


def bins(D,rng,k):
    u,v = np.triu_indices(len(D),1)
    d = D[u,v]
    for name,sel in [('2',d==2),('3',d==3),('4+',d>=4)]:
        ids = np.flatnonzero(sel)
        for i in sorted(rng.choice(ids,min(k,len(ids)),replace=False)):
            yield int(u[i]), int(v[i]),name,int(len(ids))


def graphs():
    cohorts = [('karate',nx.karate_club_graph()),('davis',nx.davis_southern_women_graph()),
               ('florentine',nx.florentine_families_graph())]
    for j,(name,g) in enumerate(cohorts):
        yield name, 'real', 0, g, None
        for rep in range(1,5):
            gr,positions = rgg(len(g),g.number_of_edges(),np.random.default_rng(721937+j*53+rep))
            yield name,'rgg', rep, gr, positions


def scan(out, per_bin=10, repeats=24):
    records = []
    with out.open('w',encoding='utf-8') as f:
        for gidx,(name,family,rep,g,positions) in enumerate(graphs()):
            labels = list(g)
            D = metric(g, labels)
            rng = np.random.default_rng(260912+gidx)
            candidates = list(bins(D,rng,per_bin))
            starts = np.random.default_rng(882118+gidx).random((repeats,len(g),2))
            _,F0,G0,R0 = ensemble(D,starts)
            before = relvar(R0)
            iu = np.triu_indices(len(D),1)
            values = []
            for u,v,stratum,n_candidates in candidates:
                D1 = add_distance(D,u,v)
                _,F1,G1,R1 = ensemble(D1,starts)
                delta = relvar(R1)-before
                saving = D[iu]-D1[iu]
                flat = saving==0
                values.append(dict(u=u,v=v,hop=int(D[u,v]),stratum=stratum,n_candidates=n_candidates,
                                   average_shortening=float(saving.mean()),n_changed=int((~flat).sum()),
                                   delta_nei=float(delta.mean()),before_nei=float(before.mean()),
                                   after_nei=float(relvar(R1).mean()),delta_unchanged=float(delta[flat].mean()) if flat.any() else None,
                                   F0=float(F0.min()),F1=float(F1.min()),
                                   fit_gradient_max=float(max(G0.max(),G1.max()))))
            lookup = {v:i for i,v in enumerate(labels)}
            rec = dict(cohort=name,family=family,rep=rep,n=len(g),m=g.number_of_edges(),restarts=repeats,
                       labels=labels,positions=positions,edges=[(lookup[u],lookup[v]) for u,v in g.edges()],
                       candidates=values)
            f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
            f.flush()
            records.append(rec)
            print(name,family,rep,len(values),round(max(x['delta_nei'] for x in values),5),flush=True)
    return records


def clusters(R,F,D):
    Q = np.sqrt(np.mean(D[np.triu_indices(len(D),1)]**2))
    assignment = np.full(len(F),-1,dtype=int)
    for seed in np.argsort(F):
        if assignment[seed]>=0:
            continue
        j = int(assignment.max()+1)
        assignment[(assignment<0) & (np.sqrt(np.mean((R-R[seed])**2,axis=1))<1e-3*Q)] = j
    return assignment


def partition(R,assignment):
    mu = np.mean(R,axis=0)
    scale = np.maximum(mu,1e-12)**2
    between = np.zeros_like(mu)
    within = np.zeros_like(mu)
    for k in np.unique(assignment):
        group = R[assignment==k]
        p = len(group)/len(R)
        between += p*(group.mean(axis=0)-mu)**2/scale
        within += p*np.var(group,axis=0)/scale
    np.testing.assert_allclose(within+between,relvar(R),atol=1e-12)
    return between,within


def summaries(D,X,F,R,G,unchanged):
    ids = clusters(R,F,D)
    groups = []
    for i in np.unique(ids):
        ix = np.flatnonzero(ids==i)
        j = ix[np.argmin(F[ix])]
        groups.append(dict(id=int(i),n=len(ix),F=float(F[j]),example=int(j)))
    b,w = partition(R,ids)
    return dict(nei=float(relvar(R).mean()),unchanged_nei=float(relvar(R)[unchanged].mean()) if unchanged.any() else None,
                between=float(b.mean()),within=float(w.mean()),groups=groups,assigned=ids.tolist(),
                gradient_max=float(G.max()))


def bootstrap(A,B,rng,reps=600):
    draws = rng.integers(0,len(A),size=(reps,len(A)))
    values = [float(relvar(B[ix]).mean()-relvar(A[ix]).mean()) for ix in draws]
    return np.quantile(values,[.025,.975]).tolist()


def graph_for(rec):
    g = nx.Graph()
    g.add_nodes_from(range(rec['n']))
    g.add_edges_from(rec['edges'])
    return g


def validation_candidates(rows):
    for family in ['real','rgg']:
        entries = [(r,c) for r in rows if r['family']==family for c in r['candidates']
                   if c['fit_gradient_max']<.01 and (family!='real' or r['cohort']!='davis' or c['hop']%2)]
        # One candidate per graph, before choosing the families' strongest screens.
        by_graph = {}
        for r,c in sorted(entries,key=lambda pair:pair[1]['delta_nei'],reverse=True):
            by_graph.setdefault((r['cohort'],r['rep']),(r,c))
        yield from list(by_graph.values())[:3]


def validate(rows,out,repeats=256):
    outputs = []
    coords = {}
    for index,(rec,cand) in enumerate(validation_candidates(rows)):
        g = graph_for(rec)
        D = metric(g)
        u,v = cand['u'],cand['v']
        D1 = add_distance(D,u,v)
        g.add_edge(u,v)
        np.testing.assert_array_equal(D1,metric(g))
        unchanged = (D==D1)[np.triu_indices(len(D),1)]
        starts = np.random.default_rng(491502+index).random((repeats,len(D),3))
        info = dict(cohort=rec['cohort'],family=rec['family'],rep=rec['rep'],n=len(D),m=rec['m'],
                    labels=[rec['labels'][u],rec['labels'][v]],u=u,v=v,screen=cand,
                    graph_id=f'{rec["cohort"]}-{rec["family"]}-{rec["rep"]}',restarts=repeats,dimensions={})
        for p in [2,3]:
            X0,F0,G0,R0 = ensemble(D,starts[:,:,:p])
            X1,F1,G1,R1 = ensemble(D1,starts[:,:,:p])
            before = summaries(D,X0,F0,R0,G0,unchanged)
            after = summaries(D1,X1,F1,R1,G1,unchanged)
            m0 = R0.mean(axis=0)
            normalized_variance = (R1.var(axis=0)-R0.var(axis=0))/np.maximum(m0,1e-12)**2
            info['dimensions'][p] = dict(before=before,after=after,delta=after['nei']-before['nei'],
                                        common_mean_variance_delta=float(normalized_variance.mean()),
                                        common_mean_unchanged_delta=float(normalized_variance[unchanged].mean()),
                                        ci=bootstrap(R0,R1,np.random.default_rng(388+index*2+p)),
                                        normalized_F_before=float(F0.min()/((D*D).sum()*.5)),
                                        normalized_F_after_common_scale=float(F1.min()/((D*D).sum()*.5)))
            if p==2:
                coords[f'item{index}_X0']=X0
                coords[f'item{index}_X1']=X1
                coords[f'item{index}_D']=D
                coords[f'item{index}_D1']=D1
        outputs.append(info)
        out.write_text(json.dumps(outputs,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
        np.savez_compressed(out.with_suffix('.npz'),**coords)
        print(info['graph_id'],info['labels'],round(info['dimensions'][2]['delta'],5),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which',choices=['scan','validate'])
    ap.add_argument('--folder',type=Path,default=Path.cwd())
    args = ap.parse_args()
    scan_path = args.folder/'braess_screen.jsonl'
    if args.which=='scan':
        scan(scan_path)
    else:
        validate([json.loads(x) for x in scan_path.read_text(encoding='utf-8').splitlines()],
                 args.folder/'braess_validation.json')


if __name__=='__main__':
    main()
