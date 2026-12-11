from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from typec_axis_empirical import observed


ROOT = Path(__file__).resolve().parent
FAMILIES = ('ER', 'degree', 'degree+T', 'SBM', 'DC-SBM', 'RGG-MST')


def key(a, b):
    return (a, b) if a < b else (b, a)


def triangles(g):
    return sum(nx.triangles(g).values())//3


def take_gcc(g):
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    return nx.convert_node_labels_to_integers(g.subgraph(max(nx.connected_components(g),key=len)),ordering='sorted')


def enzyme_graphs(path):
    with ZipFile(path) as z:
        indicator = [int(x) for x in z.read('ENZYMES/ENZYMES_graph_indicator.txt').splitlines()]
        graphs = {id:nx.Graph() for id in [295,296,297]}
        for i,id in enumerate(indicator,1):
            if id in graphs:
                graphs[id].add_node(i)
        for row in z.read('ENZYMES/ENZYMES_A.txt').splitlines():
            a,b = map(int,row.split(b','))
            if indicator[a-1] in graphs:
                graphs[indicator[a-1]].add_edge(a,b)
    return {f'ENZYMES-g{i}':take_gcc(g) for i,g in graphs.items()}


def empirical_graphs():
    sources = {'ia-infect-hyper': 'ia-infect-hyper', 'eco-foodweb-baydry':'eco-foodweb-baydry',
               'eco-foodweb-baywet':'eco-foodweb-baywet','ia-radoslaw-email':'ia-radoslaw-email'}
    candidates = {name:observed(file) for name,file in sources.items()}
    candidates['ca-sandi auths'] = observed('ca-sandi_auths')
    if (ROOT/'ENZYMES.zip').exists():
        candidates.update(enzyme_graphs(ROOT/'ENZYMES.zip'))
    archive = ROOT/'bn-mouse_visual-cortex_2.zip'
    if archive.exists():
        with ZipFile(archive) as z:
            path = next(x for x in z.namelist() if x.endswith(('.mtx','.edges')))
            rows = [s.split()[:2] for s in z.read(path).splitlines() if s.strip() and not s.startswith((b'%',b'#'))]
            if path.endswith('.mtx') and rows[0][0] == rows[0][1]:
                rows.pop(0)
            candidates['bn-mouse-vis-cortex-2'] = take_gcc(nx.Graph((int(a),int(b)) for a,b in rows))
    with (ROOT/'axis_source_networks.csv').open(encoding='utf-8',newline='') as f:
        targets = {r['network']:(int(r['N']),int(r['E'])) for r in csv.DictReader(f) if r['group']=='non-road'}
    included, discrepancies = {}, {}
    for name,g in candidates.items():
        observed_size = (len(g),g.number_of_edges())
        if observed_size == targets[name]:
            included[name] = g
        else:
            discrepancies[name] = [targets[name],observed_size]
    return included, discrepancies


def lattice_graphs():
    return {
        'ring-36': nx.cycle_graph(36),
        'square-3x5': nx.grid_2d_graph(3,5),
        'square-6x6': nx.grid_2d_graph(6,6),
        'square-torus-6x6': nx.grid_2d_graph(6,6,periodic=True),
        'triangular-6x8': nx.triangular_lattice_graph(6,8),
        'honeycomb-3x4': nx.hexagonal_lattice_graph(3,4),
        'cubic-3x3x3': nx.grid_graph((3,3,3)),
        'hypercube-Q5': nx.hypercube_graph(5),
    }


def partition(g, seed):
    groups = nx.community.louvain_communities(g,weight=None,seed=seed)
    labels = [0]*len(g)
    for b,group in enumerate(groups):
        for i in group:
            labels[i] = b
    return labels


def block_counts(g, blocks):
    return Counter(key(blocks[a],blocks[b]) for a,b in g.edges())


def edge_sample(g, blocks, rng, attempts=1200):
    counts = block_counts(g,blocks)
    pools = {b:[] for b in counts}
    for a in range(len(g)):
        for b in range(a+1,len(g)):
            slot = key(blocks[a],blocks[b])
            if slot in pools:
                pools[slot].append((a,b))
    for _ in range(attempts):
        new = nx.Graph()
        new.add_nodes_from(g)
        for b,c in counts.items():
            new.add_edges_from(pools[b][int(i)] for i in rng.choice(len(pools[b]),size=c,replace=False))
        if nx.is_connected(new):
            return new, 'connected rejection'

    # Reversible relocations preserve the exact number of edges per block pair.
    new = g.copy()
    edges = sorted(key(a,b) for a,b in g.edges())
    for _ in range(30*len(edges)):
        j = int(rng.integers(len(edges)))
        a,b = edges[j]
        pool = pools[key(blocks[a],blocks[b])]
        c,d = pool[int(rng.integers(len(pool)))]
        if new.has_edge(c,d):
            continue
        new.remove_edge(a,b)
        new.add_edge(c,d)
        if nx.is_connected(new):
            edges[j] = (c,d)
        else:
            new.remove_edge(c,d)
            new.add_edge(a,b)
    return new, 'connected relocations'


def switched(g, rng, *, blocks=None, preserve_triangles=False):
    new = g.copy()
    edges = sorted(key(a,b) for a,b in new.edges())
    accepted = 0
    attempts = 30*len(edges)
    proposals = rng.integers(len(edges),size=(attempts,2))
    orientation = rng.integers(2,size=attempts)
    for (i,j),flip in zip(proposals,orientation):
        a,b = edges[i]
        c,d = edges[j]
        if len({a,b,c,d}) != 4:
            continue
        if flip:
            c,d = d,c
        if new.has_edge(a,c) or new.has_edge(b,d):
            continue
        if blocks is not None:
            before = sorted((key(blocks[a],blocks[b]),key(blocks[c],blocks[d])))
            after = sorted((key(blocks[a],blocks[c]),key(blocks[b],blocks[d])))
            if before != after:
                continue
        if preserve_triangles:
            lost = len(new[a].keys() & new[b].keys())+len(new[c].keys() & new[d].keys())
            gained = (len((new[a].keys() & new[c].keys())-{b,d})
                      +len((new[b].keys() & new[d].keys())-{a,c}))
            if gained != lost:
                continue
        new.remove_edges_from(((a,b),(c,d)))
        new.add_edges_from(((a,c),(b,d)))
        if not nx.is_connected(new):
            new.remove_edges_from(((a,c),(b,d)))
            new.add_edges_from(((a,b),(c,d)))
            continue
        edges[i],edges[j] = key(a,c),key(b,d)
        accepted += 1
    assert dict(g.degree) == dict(new.degree)
    if preserve_triangles:
        assert triangles(new) == triangles(g)
    if blocks is not None:
        assert block_counts(new,blocks) == block_counts(g,blocks)
    return new, f'{accepted}/{attempts} accepted switches'


def geometric(n,m,rng):
    xy = rng.random((n,2))
    lengths = pdist(xy)
    tree = minimum_spanning_tree(squareform(lengths)).tocoo()
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(zip(tree.row.tolist(),tree.col.tolist()))
    i,j = np.triu_indices(n,1)
    for k in np.argsort(lengths,kind='stable'):
        if g.number_of_edges() == m:
            break
        g.add_edge(int(i[k]),int(j[k]))
    return g, 'Euclidean MST then shortest available pairs'


def record(name, family, g, blocks, method, original, replicate=0):
    n,m = len(g),g.number_of_edges()
    edges = sorted(key(int(a),int(b)) for a,b in g.edges)
    old = {key(int(a),int(b)) for a,b in original.edges}
    assert len(original)==n and original.number_of_edges()==m and nx.is_connected(g)
    return dict(cohort=name,family=family,rep=replicate,n=n,m=m,edges=edges,degree=[g.degree[i] for i in range(n)],
                triangle_count=triangles(g),transitivity=nx.transitivity(g),mean_clustering=nx.average_clustering(g),
                block_labels=blocks,blocks=[[*keys,c] for keys,c in sorted(block_counts(g,blocks).items())],
                shared_edges=len(set(edges) & old)/m,method=method)


def catalog(replicates):
    real, differences = empirical_graphs()
    data = []
    for i,(name,raw) in enumerate(lattice_graphs().items()):
        g = nx.convert_node_labels_to_integers(raw,ordering='sorted')
        z = [0]*len(g)
        data.append(record(name,'regular',g,z,'lattice',g))
        if name in ('square-6x6','triangular-6x8','hypercube-Q5'):
            for j, label in enumerate(('ER','RGG-MST')):
                rng = np.random.default_rng(7334+100*i+j)
                others, description = edge_sample(g,z,rng) if label == 'ER' else geometric(len(g),g.number_of_edges(),rng)
                data.append(record(name,label,others,z,description,g,1))
    for i,(name,g) in enumerate(real.items()):
        z = [0]*len(g)
        blocks = partition(g,50221+i)
        data.append(record(name,'real',g,blocks,'Type A/B non-road catalog and matching (N,M)',g))
        for rep in range(1,1+replicates):
            for j,label in enumerate(FAMILIES):
                rng = np.random.default_rng(8801+1000*i+100*rep+j)
                if label in ('ER','SBM'):
                    other,desc = edge_sample(g,z if label=='ER' else blocks,rng)
                elif label == 'RGG-MST':
                    other,desc = geometric(len(g),g.number_of_edges(),rng)
                else:
                    other,desc = switched(g,rng,blocks=blocks if label=='DC-SBM' else None,preserve_triangles=label=='degree+T')
                data.append(record(name,label,other,blocks,desc,g,rep))
                print(name,label,rep,desc,flush=True)
    return dict(graphs=data,discrepant_inputs=differences)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--replicates',type=int,default=1)
    args=ap.parse_args()
    args.output.write_text(json.dumps(catalog(args.replicates),ensure_ascii=False,separators=(',',':')),encoding='utf-8')
