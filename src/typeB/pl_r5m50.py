"""pl_r5m50.py NAME... -- 2026-11-20: plain-partition pair split (I_intra, I_inter) of the REAL network per disjoint block
b=0..4 of M=50 census terminals, same definitions as mod_r5m50.py (s9_lib.pair_moments / pair_split), but with the plain
partition part_plain/<stem>.npz. Needed for the 'real below' row of the null ladder (G(n,m) and SBM columns) at R=5.
Env: NEI_P = Project-HONE folder."""
import os, sys, json, time
import numpy as np
P = os.path.realpath(os.environ['NEI_P'])
S9 = os.path.join(P, 'nei_s9'); HA = os.path.join(P, 'NEI-trackA-2026-11-10', 'hess_pdim_nonroad')
os.environ.setdefault('NEI_ARCH', os.path.join(S9, 'arch'))
sys.path[:0] = [S9, os.path.dirname(os.path.abspath(__file__))]
import mod_r5m50 as MR
import s9_lib as L
from t3_common import load_real, stem_of, delta_of
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pl_blocks')
man = MR.man
for name in sys.argv[1:]:
    f = os.path.join(OUT, name + '.json')
    if os.path.exists(f): continue
    t0 = time.time(); mf = man[name]; s = stem_of(mf['path']); N = mf['N']
    lab = np.load(os.path.join(S9, 'part_plain', f'{s}.npz'))['lab']
    o = dict(name=name, B=int(lab.max() + 1), blocks=[])
    if lab.max() > 0:
        G, w = load_real(os.path.join(S9, mf['path']))
        if s in MR.UNWEIGHTED: w = None
        nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}
        edges = np.asarray([(idx[a], idx[b]) for a, b in G.edges()], np.int64)
        Ln = np.asarray([G[a][b][w] for a, b in G.edges()], float) if w is not None else np.zeros(0)
        D = delta_of(N, edges, Ln); iu = L.iu_of(N); dl = np.round(D[iu], 9); del D
        X = np.load(os.path.join(S9, 'X', f'{s}__real__r00.npy'), mmap_mode='r')
        for b in range(5):
            Xb = np.asarray(X[50 * b:50 * (b + 1)], np.float64)
            mu, rr, ok = L.pair_moments(Xb)
            ps = L.pair_split(rr, ok, lab, dl, iu)
            o['blocks'].append(dict(b=b, I_intra=ps['I_intra'], I_inter=ps['I_inter']))
    o['secs'] = round(time.time() - t0, 1)
    json.dump(o, open(f, 'w'), default=float); print(time.strftime('%H:%M:%S'), name, o['secs'], flush=True)
