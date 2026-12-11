import argparse
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist, pdist

from pre_compute import transverse


ROOT = Path(__file__).resolve().parent
EXPECTED = {'ca-sandi_auths': (86, 124), 'ia-infect-hyper': (113, 2196),
            'eco-foodweb-baydry': (128, 2106), 'eco-foodweb-baywet': (128, 2075),
            'ia-radoslaw-email': (167, 3250)}


def observed(name):
    with ZipFile(ROOT / (name+'.zip')) as archive:
        source = next(p for p in archive.namelist() if p.endswith(('.mtx', '.edges')))
        data = [line.split() for line in archive.read(source).decode().splitlines()
                if line and not line.startswith(('%', '#'))]
    if name == 'ia-infect-hyper':
        assert data.pop(0) == ['113', '113', '2196']
    g = nx.Graph((int(u), int(v)) for u, v, *_ in data if u != v)
    g = nx.convert_node_labels_to_integers(g.subgraph(max(nx.connected_components(g), key=len)), ordering='sorted')
    assert (len(g), g.number_of_edges()) == EXPECTED[name], (len(g), g.number_of_edges())
    return g


def lattice(n, m):
    side = int(np.ceil(np.sqrt(n)))
    if n % 2 and side % 2 == 0:
        side += 1

    def rotate(u):
        return tuple(side-1-t for t in u)

    def orbit(u, v):
        return tuple(sorted({tuple(sorted((u, v))), tuple(sorted((rotate(u), rotate(v))))}))

    def squared(u, v):
        return sum((a-b)**2 for a,b in zip(u,v))

    grid = nx.grid_2d_graph(side, side)
    ring = sorted(grid.nodes, key=lambda u: (-squared(u, rotate(u)), u))
    if (len(grid)-n) % 2:
        grid.remove_node((side//2, side//2))
    for u in ring:
        if len(grid)==n:
            break
        if u in grid:
            grid.remove_nodes_from([u, rotate(u)])
    assert nx.is_connected(grid) and len(grid)==n
    groups = sorted({orbit(u,v) for u,v in combinations(grid.nodes,2)},
                    key=lambda group: (squared(*group[0]), group))
    g = nx.Graph()
    g.add_nodes_from(grid.nodes)
    if m % 2:
        g.add_edges_from(next(group for group in groups if len(group)==1))
    pairs = [group for group in groups if len(group)==2]
    remaining = []
    for group in pairs:
        if any(not nx.has_path(g, u,v) for u,v in group):
            g.add_edges_from(group)
        else:
            remaining.append(group)
    need = m-g.number_of_edges()
    assert need>=0 and need%2==0 and need//2 <= len(remaining)
    for group in remaining[:need//2]:
        g.add_edges_from(group)
    assert nx.is_connected(g) and g.number_of_edges()==m
    return g


def geometric(n,m,rng):
    iu = np.triu_indices(n,1)
    for rejected in range(2_000_000):
        points = rng.random((n,2))
        distance = pdist(points, metric='sqeuclidean')
        idx = np.argpartition(distance,m-1)[:m]
        left,right = iu[0][idx],iu[1][idx]
        if np.min(np.bincount(np.r_[left,right],minlength=n))==0:
            continue
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(zip(left,right))
        if nx.is_connected(g):
            return g, float(np.sqrt(distance[idx].max())), rejected
    raise RuntimeError('Connectivity rejection cap exceeded')


def fit(G, starts):
    n = len(G)
    adjacency = nx.to_numpy_array(G, nodelist=list(G.nodes), weight=None)
    D = shortest_path(adjacency, directed=False, unweighted=True)
    upper = np.triu_indices(n, 1)
    Q = float(np.sum(D[upper]**2))

    def weights(x):
        r = cdist(x,x)
        np.fill_diagonal(r, 1.0)
        ratio = D/r
        np.fill_diagonal(r, 0.0)
        return r, ratio

    def objective(a, shape):
        x = a.reshape(shape)
        r, ratio = weights(x)
        f = (r-D)[upper]
        g = 2*(n*(x-x.mean(0))-ratio.sum(1)[:,None]*x+ratio@x)
        return float(f@f), g.ravel()

    def optimize(x):
        x = x - x.mean(0)
        for _ in range(65):
            _, ratio = weights(x)
            x = (ratio.sum(1)[:,None]*x-ratio@x)/n
        result = minimize(objective, x.ravel(), args=(x.shape,), jac=True, method='L-BFGS-B',
                          options={'maxiter': 1800, 'ftol': 2e-15, 'gtol': 2e-10, 'maxcor': 16})
        x = result.x.reshape(x.shape)
        return float(result.fun), x-x.mean(0)

    rows = {}
    prior = None
    for p in range(2,6):
        terms = [optimize(x[:,:p]) for x in starts]
        distances = np.array([cdist(x,x)[upper] for _,x in terms])
        NEI = float(np.mean(distances.var(0)/(distances.mean(0)**2)))
        ff,x = min(terms, key=lambda item:item[0])
        if prior is not None:
            prev_f,prev_x,prev_lam,prev_v = prior
            options = [(ff,x),(prev_f,np.c_[prev_x,np.zeros(n)])]
            if prev_lam < -1e-7:
                options.extend(optimize(np.c_[prev_x,prev_v*amplitude]) for amplitude in (.1,.7))
            ff,x = min(options, key=lambda item:item[0])
        lam,v,_,s = transverse(x,D)
        rows[p] = dict(F=ff, normalized=ff/Q, NEI=NEI, lambda_per_node=float(lam/n),
                       rank=int(np.sum(s>1e-7*s[0])), max_gradient=float(np.max(abs(objective(x.ravel(),x.shape)[1]))))
        prior = (ff,x,lam,v)
    return Q,rows


def run(name, restarts, draws):
    G = observed(name)
    n,m = EXPECTED[name]
    starts = np.random.default_rng(461130+n).random((restarts,n,5))
    rng = np.random.default_rng(270125+n+3*m)
    design = [('lattice', 0, lattice(n,m), None, None),('real', 0, G, None, None)]
    for i in range(1,draws+1):
        g,r,rejected = geometric(n,m,rng)
        design.append(('rgg',i,g,r,rejected))
    for family, rep, graph, radius, rejected in design:
        Q,rows = fit(graph,starts)
        print(json.dumps(dict(dataset=name,family=family,rep=rep,n=n,m=m,Q=Q,restarts=restarts,
                              radius=radius,rejected=rejected,metrics=rows),allow_nan=False),flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('name', choices=EXPECTED)
    args.add_argument('--restarts', type=int, default=16)
    args.add_argument('--draws', type=int, default=6)
    opts = args.parse_args()
    run(opts.name,opts.restarts,opts.draws)
