"""chi_exact.py -- 2026-11-20: exact mean compression chi = Q^-1 sum_{i<j} d^G_ij/d_ij - 1 of the 50 real terminals of
block 0 (nei_s9/X real r00, seeds 1000..1049) vs the stored chi_proxy = 1 - n*mean_pos/(4Q) of the same terminals
(res_hess __b00). Env: NEI_P = Project-HONE."""
import os, sys, json, time
import numpy as np
P = os.path.realpath(os.environ['NEI_P'])
sys.path[:0] = [os.path.join(P, 'nei_s9'), os.path.dirname(os.path.abspath(__file__))]
import mod_r5m50 as MR
import s9_lib as L
from t3_common import load_real, stem_of, delta_of
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chi_exact')
names = sorted(MR.man, key=lambda n: MR.man[n]['N'])
for name in names:
    f = os.path.join(OUT, name + '.json')
    if os.path.exists(f): continue
    t0 = time.time(); mf = MR.man[name]; s = stem_of(mf['path']); N = mf['N']
    if not os.path.exists(os.path.join(MR.S9, 'X', f'{s}__real__r00.npy')):
        print('no S9 terminals', name, flush=True); continue
    G, w = load_real(os.path.join(MR.S9, mf['path']))
    if s in MR.UNWEIGHTED: w = None
    nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}
    edges = np.asarray([(idx[a], idx[b]) for a, b in G.edges()], np.int64)
    Ln = np.asarray([G[a][b][w] for a, b in G.edges()], float) if w is not None else np.zeros(0)
    D = delta_of(N, edges, Ln); iu = np.triu_indices(N, 1); dg = D[iu]; del D
    X = np.load(os.path.join(MR.S9, 'X', f'{s}__real__r00.npy'), mmap_mode='r')
    z = np.load(os.path.join(MR.HA, 'res_hess', f"{mf['stem']}__b00.npz"), allow_pickle=True)
    chi = []
    for a in range(50):
        x = np.asarray(X[a], np.float64)
        d = np.sqrt(((x[iu[0]] - x[iu[1]]) ** 2).sum(1))
        chi.append(float(np.mean(dg / d) - 1))
    o = dict(name=name, N=N, chi=chi, chi_proxy=[float(v) for v in z['chi_proxy']], n_neg=[int(v) for v in z['n_neg']],
             secs=round(time.time() - t0, 1))
    json.dump(o, open(f, 'w')); print(time.strftime('%H:%M:%S'), name, N, o['secs'], flush=True)
