"""t3_sample_plain.py -- one realization r of the microcanonical (non-degree-corrected) SBM null, then M=50 embeddings.
Partition: part_plain/<stem>.npz (nested plain SBM, t3_partition_plain.py).
Sample: connected edge-move chain started from the empirical graph. A move picks an edge uniformly, whose endpoints lie
in blocks (a, b), and a node pair uniformly among all pairs with one node in a and one in b (distinct nodes if a == b);
lazy hold 0.5; self-loops, multi-edges and disconnection rejected. The proposal is symmetric, so the chain targets the
uniform law on simple connected graphs with the empirical block sizes and block edge counts e_rs (N, E exact); the
degree sequence is not kept. With B=1 it is the connected G(n,m) edge-move chain. Run until 5E accepted moves
(cap 400E attempts); for E > 5000 connectivity is checked after windows of moves with rollback, as in t3_sample.py.
Edge lengths, Delta, embedding and seeds as in t3_sample.py; seed = graph_seed(stem, 'psbm', r).
Output res/<stem>__psbm__rNN.json
Usage: python t3_sample_plain.py NAME PATH R
"""
import sys, os, json, time
import numpy as np
from t3_common import HERE, load_real, stem_of, graph_seed, lengths_rule, delta_of, nei, nei_auto
import networkx as nx, random

name, path, r = sys.argv[1], sys.argv[2], int(sys.argv[3])
stem = stem_of(path); fo = os.path.join(HERE, 'res', f'{stem}__psbm__r{r:02d}.json')
if os.path.exists(fo) or os.path.exists(fo[:-5] + '.remote'):
    sys.exit(0)
t0 = time.time()
Z = np.load(os.path.join(HERE, 'part_plain', f'{stem}.npz')); meta = json.loads(str(Z['meta']))
G, w = load_real(path)
seed = graph_seed(stem, 'psbm', r); np.random.seed(seed)
lab = Z['lab']
nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}; N = len(nodes); E = G.number_of_edges()
assert N == lab.size
members = [np.where(lab == b)[0].tolist() for b in range(int(lab.max()) + 1)]
H = nx.Graph(); H.add_nodes_from(range(N)); H.add_edges_from((idx[a], idx[b]) for a, b in G.edges())
edges_l = [tuple(sorted(e)) for e in H.edges()]
rng = random.Random(seed); acc = 0; att = 0; why = {}
WIN_E = 5000; win, batch = 10, []
TARGET, CAP = 5 * E, 400 * E
while acc < TARGET and att < CAP:
    att += 1
    if rng.random() < 0.5:
        why['lazy_hold'] = why.get('lazy_hold', 0) + 1; continue
    i = rng.randrange(E); u, v = edges_l[i]
    A, B = members[int(lab[u])], members[int(lab[v])]
    if A is B:
        if len(A) < 2:
            why['no_change'] = why.get('no_change', 0) + 1; continue
        x, y = rng.sample(A, 2)
    else:
        x, y = rng.choice(A), rng.choice(B)
    cand = (x, y) if x < y else (y, x)
    if cand == edges_l[i]:
        why['no_change'] = why.get('no_change', 0) + 1; continue
    if H.has_edge(*cand):
        why['multiedge'] = why.get('multiedge', 0) + 1; continue
    H.remove_edge(*edges_l[i]); H.add_edge(*cand)
    if E <= WIN_E:
        if not nx.is_connected(H):
            H.remove_edge(*cand); H.add_edge(*edges_l[i])
            why['disconnected'] = why.get('disconnected', 0) + 1; continue
        edges_l[i] = cand; acc += 1
        continue
    batch.append((i, edges_l[i], cand)); edges_l[i] = cand
    if len(batch) >= win:
        if nx.is_connected(H):
            acc += len(batch); win = min(2 * win, max(1, E // 20))
        else:
            for j, o, c in reversed(batch):
                H.remove_edge(*c); H.add_edge(*o); edges_l[j] = o
            why['disconnected_window'] = why.get('disconnected_window', 0) + len(batch); win = max(1, win // 2)
        batch = []
if batch:
    if nx.is_connected(H):
        acc += len(batch)
    else:
        for j, o, c in reversed(batch):
            H.remove_edge(*c); H.add_edge(*o); edges_l[j] = o
assert nx.is_connected(H) and H.number_of_edges() == E and len(set(edges_l)) == E
# block edge counts preserved
bc = lambda el: sorted(tuple(sorted((int(lab[a]), int(lab[b])))) for a, b in el)
assert bc(edges_l) == bc([tuple(sorted((idx[a], idx[b]))) for a, b in G.edges()])
edges = np.asarray(edges_l, dtype=np.int64)
real_set = {tuple(sorted((idx[a], idx[b]))) for a, b in G.edges()}
overlap = len(real_set & set(edges_l)) / E
deg_new = np.bincount(edges.ravel(), minlength=N); deg_real = np.array([G.degree(u) for u in nodes])
L = lengths_rule(G, w, E, seed)
D = delta_of(N, edges, L)
I, S, capf = nei_auto(D, M=50)
ENGINE = (os.environ.get('NEI_ENGINE') or 'orig') + ':' + (os.environ.get('NEI_DEVICE') or 'cpu')
json.dump(dict(network=name, stem=stem, model='psbm', r=r, seed=seed, B=meta['B'], N_real=meta['N'], E_real=meta['E'], N=N, E=E,
               attempts=att, accepted=acc, accept_per_edge=acc / E, rejections=why, edge_overlap_with_real=overlap,
               kmax_real=int(deg_real.max()), kmax_null=int(deg_new.max()), k2_ratio=float((deg_new ** 2).mean() / (deg_real ** 2).mean()),
               I=I, S=S, M=50, frac_smacof_cap=capf, engine=ENGINE, host=os.uname().nodename, secs=round(time.time() - t0, 1)), open(fo, 'w'))
print(name, r, N, E, round(I, 5), round(time.time() - t0, 1), flush=True)
