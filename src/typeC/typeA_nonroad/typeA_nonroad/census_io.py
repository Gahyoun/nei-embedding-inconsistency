"""Read-only access to the Type A census store (nei_s9): exact census graphs, node order, null graphs, stored terminals."""
import os, sys, glob
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1'); sys.dont_write_bytecode = True
import numpy as np
S9 = os.environ.get("NEI_S9", "nei_s9")   # path to the Type A census store (graphs, nulls, stored terminals X/)
os.environ.setdefault("NEI_ARCH", os.path.join(S9, "arch")); sys.path.insert(0, S9)
import t3_common as TC
UNWEIGHTED = {'the_reduced_Chilean_power_grid_Seung-Woo_Son'}

def tasks():
    out = {}
    for f in glob.glob(f'{S9}/done/*__real__r0'):
        if os.path.basename(f).startswith('._'): continue
        name, rel = open(f).read().split('\t')[:2]
        out[name] = os.path.join(S9, rel)
    return out

def real(path):
    G, w = TC.load_real(path); stem = TC.stem_of(path)
    if stem in UNWEIGHTED: w = None
    nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}
    edges = np.asarray([(idx[a], idx[b]) for a, b in G.edges()], np.int64)
    Ln = np.asarray([G[a][b][w] for a, b in G.edges()], float) if w is not None else np.zeros(0)
    return stem, G, w, edges, Ln, TC.delta_of(len(nodes), edges, Ln)

def null(path, model, r):
    stem, G, w, _, _, _ = real(path)
    import null_census as NC, fastswitch; fastswitch.install()
    edges, Ln, m_ = NC.make_null(G, w, model, r, stem)
    edges = np.asarray(edges, np.int64); Nn = m_['N']
    return stem, edges, np.asarray(Ln, float), TC.delta_of(Nn, edges, np.asarray(Ln, float))

def terminals(stem, model, r):
    f = f'{S9}/X/{stem}__{model}__r{r:02d}.npy'
    return np.load(f).astype(np.float64) if os.path.exists(f) else None


def sbm_null(path, model, r):
    """DC-SBM ('sbm') or plain SBM ('psbm') census null r: the archived switch chain run verbatim, as in s9_run.chain."""
    import random, networkx as nx
    stem, G, w, _, _, _ = real(path)
    src_file, part_dir = {'sbm': ('t3_sample.py', 'part'), 'psbm': ('t3_sample_plain.py', 'part_plain')}[model]
    src = open(os.path.join(S9, src_file), encoding='utf-8').read()
    body = src[src.index('rng = random.Random(seed)'):src.index('edges = np.asarray(edges_l')]
    lab = np.load(os.path.join(S9, part_dir, f'{stem}.npz'))['lab']
    nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}; N, E = len(nodes), G.number_of_edges()
    assert lab.size == N
    seed = TC.graph_seed(stem, model, r); np.random.seed(seed)
    H = nx.Graph(); H.add_nodes_from(range(N)); H.add_edges_from((idx[a], idx[b]) for a, b in G.edges())
    edges_l = [tuple(sorted(e)) for e in H.edges()]
    members = [np.where(lab == b)[0].tolist() for b in range(int(lab.max()) + 1)]
    ns = dict(np=np, nx=nx, random=random, G=G, H=H, edges_l=edges_l, lab=lab, idx=idx, E=E, N=N, seed=seed, members=members)
    exec(body, ns)
    edges = np.asarray(ns['edges_l'], np.int64); Ln = np.asarray(TC.lengths_rule(G, w, len(edges), seed), float)
    return stem, edges, Ln, TC.delta_of(N, edges, Ln)
