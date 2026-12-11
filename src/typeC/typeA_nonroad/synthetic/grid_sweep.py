import os, sys, json
import numpy as np, networkx as nx, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', 'braess')]
import fds, tcore as T
def lowrank(D, p0=12, gtol=1e-12):
    p = p0
    while True:
        X, F = fds.lbfgs(fds.cmds(D, p), D, gtol=gtol)
        lam = np.linalg.eigvalsh(fds.lomega(X, D)); lam = lam / np.abs(lam).max()
        s = np.linalg.svd(X, compute_uv=False); ev = np.sort(s ** 2 / s[0] ** 2)[::-1]
        r = int((ev > 1e-8).sum())
        if lam[0] > -1e-7 and r < p: return F, r, int((lam < 1e-7).sum()) - 1, float(lam[0]), ev
        p *= 2
rows = []
for L in list(range(2, 33)) + [36, 40, 44, 48, 56, 64]:
    D = T.gdist(nx.convert_node_labels_to_integers(nx.grid_2d_graph(L, L)))
    F, r, nl, lm, ev = lowrank(D)
    rows.append(dict(L=L, n=L * L, F_inf_Q=F / (np.triu(D, 1) ** 2).sum(), rank=r, null=nl, lmin=lm, **{f'ev{k+1}': float(ev[k]) if k < len(ev) else 0.0 for k in range(8)}))
    print(L, r, nl, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(H, 'grid_psat.csv'), index=False)
