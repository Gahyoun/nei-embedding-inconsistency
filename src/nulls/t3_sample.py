"""t3_sample.py -- one realization r of the microcanonical DC-SBM null for one network, then M=50 embeddings.
Sample: connected switch chain of the archived degree null (graph_null_ensemble: lazy hold 0.5,
self-loop / multi-edge / disconnection rejected), with one extra rejection: a switch must keep the multiset of block pairs
of the two edges, so the degree sequence and every block edge count e_rs stay exactly those of the empirical graph
(microcanonical DC-SBM, simple and connected, N and E exact). The block constraint rejects most proposals, so the chain
runs until 5E accepted switches (cap 400E attempts) instead of the degree null's fixed 6E attempts. With B*=1 it is the degree null chain. A first try with
For E > 5000 the connectivity test runs after windows of accepted switches with rollback (Viger-Latapy).
graph_tool.generate_sbm removed 11% of the edges as self-loops / multi-edges in ca-netscience, so it was dropped. Seed = graph_seed(stem, 'sbm', r) for the chain (random.Random) and the edge-length permutation.
Output res/<stem>__sbm__rNN.json
Usage: python t3_sample.py NAME PATH R
"""
import sys, os, json, time
import numpy as np
from t3_common import HERE, load_real, stem_of, graph_seed, lengths_rule, delta_of, nei, nei_auto
import networkx as nx, random

name, path, r = sys.argv[1], sys.argv[2], int(sys.argv[3])
stem = stem_of(path); fo = os.path.join(HERE, 'res', f'{stem}__sbm__r{r:02d}.json')
if os.path.exists(fo) or os.path.exists(fo[:-5] + '.remote'):   # .remote = this realization runs on node0
    sys.exit(0)
t0 = time.time()
Z = np.load(os.path.join(HERE, 'part', f'{stem}.npz')); meta = json.loads(str(Z['meta']))
G, w = load_real(path)
seed = graph_seed(stem, 'sbm', r); np.random.seed(seed)
lab = Z['lab']
nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}; N = len(nodes); E = G.number_of_edges()
H = nx.Graph(); H.add_nodes_from(range(N)); H.add_edges_from((idx[a], idx[b]) for a, b in G.edges())
edges_l = [tuple(sorted(e)) for e in H.edges()]
rng = random.Random(seed); acc = 0; att = 0; why = {}
WIN_E = 5000; win, batch = 10, []   # E > WIN_E uses the windowed connectivity check
TARGET, CAP = 5 * E, 400 * E   # run until 5 accepted switches per edge (the degree null reached 0.7-2.8), at most 400E attempts
bp = lambda u, v: tuple(sorted((int(lab[u]), int(lab[v]))))
while acc < TARGET and att < CAP:
    att += 1
    if rng.random() < 0.5:
        why['lazy_hold'] = why.get('lazy_hold', 0) + 1; continue
    i1, i2 = sorted(rng.sample(range(len(edges_l)), 2)); (a, b), (c, d) = edges_l[i1], edges_l[i2]
    cand = ((a, c), (b, d)) if rng.randrange(2) == 0 else ((a, d), (b, c))
    if any(u == v for u, v in cand):
        why['self_loop'] = why.get('self_loop', 0) + 1; continue
    cand = tuple(tuple(sorted(e)) for e in cand)
    if cand[0] == cand[1] or frozenset(cand) == frozenset((edges_l[i1], edges_l[i2])):
        why['no_change'] = why.get('no_change', 0) + 1; continue
    if sorted([bp(*edges_l[i1]), bp(*edges_l[i2])]) != sorted([bp(*cand[0]), bp(*cand[1])]):
        why['block_count'] = why.get('block_count', 0) + 1; continue
    if any(H.has_edge(*e) for e in cand):
        why['multiedge'] = why.get('multiedge', 0) + 1; continue
    H.remove_edges_from((edges_l[i1], edges_l[i2])); H.add_edges_from(cand)
    if E <= WIN_E:
        if not nx.is_connected(H):
            H.remove_edges_from(cand); H.add_edges_from((edges_l[i1], edges_l[i2]))
            why['disconnected'] = why.get('disconnected', 0) + 1; continue
        edges_l[i1], edges_l[i2] = cand; acc += 1
        continue
    # windowed connectivity check (Viger-Latapy style) for large E: test after `win` accepted switches,
    # roll the whole window back if the graph became disconnected, adapt the window size
    batch.append((i1, i2, edges_l[i1], edges_l[i2], cand)); edges_l[i1], edges_l[i2] = cand
    if len(batch) >= win:
        if nx.is_connected(H):
            acc += len(batch); win = min(2 * win, max(1, E // 20))
        else:
            for j1, j2, o1, o2, c in reversed(batch):
                H.remove_edges_from(c); H.add_edges_from((o1, o2)); edges_l[j1], edges_l[j2] = o1, o2
            why['disconnected_window'] = why.get('disconnected_window', 0) + len(batch); win = max(1, win // 2)
        batch = []
if batch:   # unchecked tail of the last window
    if nx.is_connected(H):
        acc += len(batch)
    else:
        for j1, j2, o1, o2, c in reversed(batch):
            H.remove_edges_from(c); H.add_edges_from((o1, o2)); edges_l[j1], edges_l[j2] = o1, o2
assert nx.is_connected(H) and H.number_of_edges() == E
edges = np.asarray(edges_l, dtype=np.int64); Nn, En = N, len(edges)
real_set = {tuple(sorted((idx[a], idx[b]))) for a, b in G.edges()}
overlap = len(real_set & set(edges_l)) / E
L = lengths_rule(G, w, En, seed)
D = delta_of(Nn, edges, L)
I, S, capf = nei_auto(D, M=50)
ENGINE = (os.environ.get('NEI_ENGINE') or 'orig') + ':' + (os.environ.get('NEI_DEVICE') or 'cpu')
json.dump(dict(network=name, stem=stem, model='sbm', r=r, seed=seed, B=meta['B'], N_real=meta['N'], E_real=meta['E'], N=Nn, E=En,
               attempts=att, accepted=acc, accept_per_edge=acc / E, rejections=why, edge_overlap_with_real=overlap, I=I, S=S, M=50,
               frac_smacof_cap=capf, engine=ENGINE, host=os.uname().nodename, secs=round(time.time() - t0, 1)), open(fo, 'w'))
print(name, r, Nn, En, round(I, 5), round(time.time() - t0, 1), flush=True)
