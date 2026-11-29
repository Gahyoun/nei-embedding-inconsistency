"""t3_partition_plain.py -- nested (non-degree-corrected) SBM MDL partition for the plain SBM null; otherwise as t3_partition.py.
Former docstring: nested DC-SBM MDL partition for one network (same settings as node0 t1_run.py: 10 restarts,
seeds 20261021+k, deg_corr=False (plain SBM), lowest description length kept). Saves part/<stem>.npz with the bottom-level labels in
list(G) order, the block edge-count matrix e_rs (diagonal = 2 x intra edges), degrees and DL values.
Usage: python t3_partition.py NAME PATH
"""
import sys, os, json
import numpy as np
from t3_common import HERE, load_real, stem_of
import graph_tool.all as gt

name, path = sys.argv[1], sys.argv[2]
G, w = load_real(path); nodes = list(G); idx = {u: i for i, u in enumerate(nodes)}; N = len(nodes)
g = gt.Graph(directed=False); g.add_vertex(N); g.add_edge_list([(idx[a], idx[b]) for a, b in G.edges() if a != b])
best = None; runs = []
for k in range(10):
    gt.seed_rng(20261021 + k); np.random.seed(20261021 + k)
    st = gt.minimize_nested_blockmodel_dl(g, state_args=dict(deg_corr=False))
    H = float(st.entropy()); runs.append(H)
    if best is None or H < best[0]:
        best = (H, st, 20261021 + k)
H, st, sd = best
_, lab = np.unique(np.asarray(st.get_levels()[0].get_blocks().a), return_inverse=True)
bs = gt.BlockState(g, b=g.new_vp('int', vals=lab), deg_corr=False)
ers = np.asarray(bs.get_matrix().todense(), dtype=np.int64)
deg = g.get_out_degrees(g.get_vertices()).astype(np.int64)
assert ers.sum() == 2 * g.num_edges() and deg.sum() == 2 * g.num_edges()
one = float(gt.BlockState(g, b=g.new_vp('int', vals=np.zeros(N, int)), deg_corr=False).entropy())
np.savez_compressed(os.path.join(HERE, 'part_plain', f'{stem_of(path)}.npz'), lab=lab, ers=ers, deg=deg,
                    meta=json.dumps(dict(network=name, path=path, N=N, E=int(g.num_edges()), weighted=w is not None,
                                         B=int(lab.max() + 1), DL_nested=H, DL_flat=float(bs.entropy()), DL_B1=one,
                                         seed=sd, DL_runs=runs, levels=[int(np.unique(np.asarray(l.get_blocks().a)).size) for l in st.get_levels()])))
print(name, N, 'B*', int(lab.max() + 1), flush=True)
