"""rerun55.py -- PRE review (2026-12-06) item: rerun the 55 p=2 survey cells that kept < 120 restarts
with one common collision safeguard (fix_k1_n75.solve: B_ij = 0 at r_ij = 0, 1e-9 split) for ALL 120 seeds.
Same seeds (50000+s), same acceptance (finite F, max|grad| < 1e-7), same basin/NEI/cert code as restarts_p2p5.run.
Also records why each rejected restart failed (nan vs gradient)."""
import os, sys, json, time
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'NEI-typeC-p1p5-review-2026-11-27')
sys.path.insert(0, R0); os.chdir(R0)
import numpy as np
from multiprocessing import Pool
import restarts_p2p5 as R
from fix_k1_n75 import solve as gsolve
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from analyze import align
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rerun55.json')
def cell(D, pool, M=120):
    n = len(D); Wt = np.ones_like(D) - np.eye(n)
    out = pool.map(gsolve, [(D, Wt, 2, 50_000 + s) for s in range(M)])
    gmax = np.array([o[2] for o in out]); Fs = np.array([o[1] for o in out])
    fin = np.isfinite(Fs) & np.isfinite(gmax); ok = fin & (gmax < 1e-7)
    X = np.stack([o[0] for o in out])[ok]; F = Fs[ok]; Mk = len(F)
    res = dict(M=int(Mk), n_nan=int((~fin).sum()), n_grad=int((fin & ~ok).sum()),
               grad_rejected=sorted(float(g) for g in gmax[fin & ~ok])[:5],
               F_rejected_min=float(Fs[fin & ~ok].min()) if (fin & ~ok).any() else None)
    if Mk == 0: return res
    Dm = np.zeros((Mk, Mk))
    for a in range(Mk):
        for b in range(a + 1, Mk): Dm[a, b] = Dm[b, a] = align(X[a], X[b])[1]
    lab = fcluster(linkage(squareform(Dm, checks=False), 'single'), 1e-3, 'distance') if Mk > 1 else np.ones(1, int)
    i0 = int(np.argmin(F)); Fmin = float(F[i0])
    iu = np.triu_indices(n, 1); Rm = np.sqrt(((X[:, :, None] - X[:, None]) ** 2).sum(-1))[:, iu[0], iu[1]]
    Xg = X[i0]
    res.update(F_min=Fmin, share_gs=float(np.mean(F < Fmin + 1e-7)), n_minima=int(lab.max()),
               nei_terminal=float((Rm.var(0) / Rm.mean(0) ** 2).mean()), cert_lmin=R.cert(Xg, D),
               rank=int((np.linalg.svd(Xg - Xg.mean(0), compute_uv=False) > 1e-6).sum()))
    return res
if __name__ == '__main__':
    p = json.load(open('survey_p2.json'))
    bad = sorted([k for k, v in p.items() if v['M'] < 120], key=lambda s: tuple(map(int, s.split(','))))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with Pool(W) as pool:
        for key in bad:
            if key in res: continue
            n, k = map(int, key.split(',')); t = time.time()
            r = cell(R.Dmat(n, k), pool); r['old'] = {a: p[key][a] for a in ('M', 'F_min', 'share_gs', 'nei_terminal')}
            res[key] = r; json.dump(res, open(OUT + '.tmp', 'w'), indent=1); os.replace(OUT + '.tmp', OUT)
            print(key, {a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items() if a not in ('grad_rejected', 'old')},
                  'old M', p[key]['M'], f'{time.time()-t:.0f}s', flush=True)
