"""clu_validate.py -- independent checks of the clustering-matched nulls (2026-11-14).
(1) for 3 small networks x R=10: networkx recount of degree sequence, C-bar (nx.average_clustering), T (nx.triangles),
    simplicity, connectivity, window; length multiset = real multiset and = default_rng(seed).permutation(real lengths);
(2) same seed -> same edge list: regenerate r00, r01 into a temp dir and compare arrays bit for bit."""
import os, sys, json, tempfile
for v in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, networkx as nx
import clu_null as CN
OUT = os.path.join(CN.HONE, 'NEI-clunull-2026-11-14'); GD = os.path.join(OUT, 'graphs')
STEMS = sys.argv[1:] or ['ca-sandi_auths.edges.cleaned.tsv', 'bio-celegans', 'Chilean_power_grid_with_tap_Seung-Woo_Son']
rows = []; ok_all = True
for stem in STEMS:
    cg = CN.census_graph(stem); N = cg['N']
    Gr = nx.Graph(); Gr.add_nodes_from(range(N)); Gr.add_edges_from(map(tuple, cg['edges']))
    C_r = nx.average_clustering(Gr); T_r = sum(nx.triangles(Gr).values()) // 3; k_r = np.array([Gr.degree(u) for u in range(N)])
    for r in range(10):
        Z = np.load(os.path.join(GD, f'{stem}__clu__r{r:02d}.npz')); e = Z['edges'].astype(int); L = Z['lengths']
        H = nx.Graph(); H.add_nodes_from(range(N)); H.add_edges_from(map(tuple, e))
        C_h = nx.average_clustering(H); T_h = sum(nx.triangles(H).values()) // 3; k_h = np.array([H.degree(u) for u in range(N)])
        seed = CN.graph_seed(stem, 'clu', r)
        chk = dict(stem=stem, r=r, seed=seed, N=N, E=len(e), C_real_nx=C_r, T_real_nx=T_r, C_null_nx=C_h, T_null_nx=T_h,
                   C_null_saved=float(Z['C_null']), T_null_saved=int(Z['T_null']), reached=bool(Z['reached']),
                   real_C_match=abs(C_r - float(Z['C_real'])) < 1e-12, real_T_match=T_r == int(Z['T_real']),
                   degree_preserved=bool(np.array_equal(k_h, k_r)), simple=(H.number_of_edges() == len(e) and nx.number_of_selfloops(H) == 0),
                   connected=nx.is_connected(H), C_match=abs(C_h - float(Z['C_null'])) < 1e-12, T_match=T_h == int(Z['T_null']),
                   relC=abs(C_h - C_r) / C_r, relT=abs(T_h - T_r) / max(T_r, 1))
        if cg['vals'].size:
            chk['lengths_multiset'] = bool(np.array_equal(np.sort(L), np.sort(cg['vals'])))
            chk['lengths_rule'] = bool(np.array_equal(L, np.random.default_rng(seed).permutation(cg['vals'])))
        else:
            chk['lengths_multiset'] = chk['lengths_rule'] = L.size == 0
        bools = [v for k, v in chk.items() if isinstance(v, (bool, np.bool_)) and k != 'reached']
        chk['all_checks_pass'] = bool(all(bools)); ok_all &= chk['all_checks_pass']; rows.append(chk)
rep = []
with tempfile.TemporaryDirectory() as td:
    for stem in STEMS:
        for r in (0, 1):
            fo, m = CN.generate(stem, r, td)
            A = np.load(fo); B = np.load(os.path.join(GD, f'{stem}__clu__r{r:02d}.npz'))
            same = bool(np.array_equal(A['edges'], B['edges']) and np.array_equal(A['lengths'], B['lengths']))
            rep.append(dict(stem=stem, r=r, same_edges_and_lengths=same, n_edges=int(len(A['edges'])))); ok_all &= same
json.dump(dict(checks=rows, rerun=rep, all_pass=bool(ok_all)), open(os.path.join(OUT, 'log', 'validation_small3.json'), 'w'), indent=1, default=float)
import pandas as pd
print(pd.DataFrame(rows)[['stem', 'r', 'C_real_nx', 'C_null_nx', 'T_real_nx', 'T_null_nx', 'relC', 'relT', 'degree_preserved', 'simple', 'connected', 'C_match', 'T_match', 'lengths_rule', 'all_checks_pass']].to_string())
print(pd.DataFrame(rep).to_string()); print('ALL_PASS', ok_all)
