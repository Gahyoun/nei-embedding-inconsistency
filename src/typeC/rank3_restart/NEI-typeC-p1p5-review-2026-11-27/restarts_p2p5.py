"""restarts_p2p5.py -- numerical companion to the p1-p5 note (2026-11-27).
(1) For the 14 table graphs and p=2..5: M restarts (census pipeline: SMACOF -> L-BFGS -> Newton polish), lowest stress,
    share of terminals at the global minimum, number of distinct terminal minima (Procrustes rms < 1e-3), census terminal NEI,
    and the full-dimensional certificate at the lowest terminal: smallest eigenvalue of L_w = sum_ij (1 - d_ij/r_ij)(e_i-e_j)(e_i-e_j)^T
    outside span(1, X) (>= 0 certifies the global minimum over all dimensions).
(2) Survey P_n+(0,k), n=5..16, all k: is the planar lowest terminal certified in every dimension?"""
import sys, os
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import json, numpy as np
from multiprocessing import Pool
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
TB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'NEI-typeC-twoblock-2026-11-27'); sys.path.insert(0, TB)
from wbridge import solve, fg
from analyze import align
H = os.path.dirname(os.path.abspath(__file__))

def Dmat(n, k):
    """P_n + (0,k); k = None -> plain path; k = n-1 closes the cycle"""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); a, b = np.minimum(i, j), np.maximum(i, j)
    D = (b - a).astype(float)
    if k is not None: D = np.minimum(D, a + 1 + np.abs(k - b))
    return D

def cert(X, D):
    n, p = X.shape; R = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(R, 1)
    W = 1 - D / R; np.fill_diagonal(W, 0); L = np.diag(W.sum(1)) - W
    U, sv, _ = np.linalg.svd(np.column_stack([np.ones(n), X - X.mean(0)]), full_matrices=True)
    r = int((sv > 1e-8 * sv.max()).sum()); C = U[:, r:]                # orthonormal complement of span(1, X)
    if C.shape[1] == 0: return float('inf')
    return float(np.linalg.eigvalsh(C.T @ L @ C)[0])

def run(D, p, M, pool):
    n = len(D); Wt = np.ones_like(D) - np.eye(n)
    out = pool.map(solve, [(D, Wt, p, 50_000 + s) for s in range(M)])
    guard = False
    ok = np.array([o[2] < 1e-7 for o in out]); X = np.stack([o[0] for o in out])[ok]; F = np.array([o[1] for o in out])[ok]
    if len(F) == 0:                                                   # every restart hit an exact point collision (nan): redo with the r = 0 guard
        from fix_k1_n75 import solve as gsolve                        # (fix_k1_n75.py; added 11/27 after rank 75,5 failed)
        out = pool.map(gsolve, [(D, Wt, p, 50_000 + s) for s in range(M)]); guard = True
        ok = np.array([np.isfinite(o[1]) and o[2] < 1e-7 for o in out]); X = np.stack([o[0] for o in out])[ok]; F = np.array([o[1] for o in out])[ok]
    Mk = len(X); Dm = np.zeros((Mk, Mk))
    for a in range(Mk):
        for b in range(a + 1, Mk): Dm[a, b] = Dm[b, a] = align(X[a], X[b])[1]
    lab = fcluster(linkage(squareform(Dm, checks=False), 'single'), 1e-3, 'distance') if Mk > 1 else np.ones(1, int)
    i0 = int(np.argmin(F)); Fmin = float(F[i0]); at_gs = float(np.mean(F < Fmin + 1e-7))
    iu = np.triu_indices(n, 1); Rm = np.sqrt(((X[:, :, None] - X[:, None]) ** 2).sum(-1))[:, iu[0], iu[1]]
    nei = float((Rm.var(0) / Rm.mean(0) ** 2).mean())
    Xg = X[i0]; rank = int((np.linalg.svd(Xg - Xg.mean(0), compute_uv=False) > 1e-6).sum())
    levels = sorted({round(float(f), 6) for f in F})
    return dict(M=Mk, drop=int((~ok).sum()), F_min=Fmin, share_gs=at_gs, n_minima=int(lab.max()), n_levels=len(levels), levels=levels[:6],
                nei_terminal=nei, cert_lmin=cert(Xg, D), rank=rank, **({'guard': True} if guard else {}))

if __name__ == '__main__':
    table = [('C%d' % n, n, n - 1) for n in range(3, 10)] + [('P9+(0,%d)' % k, 9, k) for k in range(2, 8)] + [('P9', 9, None)]
    res = {'table': {}, 'survey': {}}
    with Pool(8) as pool:
        for name, n, k in table:
            D = Dmat(n, k); res['table'][name] = {}
            for p in (2, 3, 4, 5):
                r = run(D, p, 400, pool); res['table'][name][p] = r
                print(name, p, {x: (round(v, 6) if isinstance(v, float) else v) for x, v in r.items() if x != 'levels'}, flush=True)
        for n in range(5, 17):
            for k in range(2, n):
                D = Dmat(n, k); r = run(D, 2, 120, pool)
                if r['cert_lmin'] < 1e-8:      # planar lowest terminal not certified -> does p=3 go lower?
                    r3 = run(D, 3, 120, pool); r['F_min_p3'] = r3['F_min']; r['rank_p3'] = r3['rank']; r['cert_p3'] = r3['cert_lmin']
                res['survey'][f'{n},{k}'] = r
                print('survey', n, k, round(r['F_min'], 6), 'cert', round(r['cert_lmin'], 5), r.get('F_min_p3'), r.get('rank_p3'), flush=True)
    json.dump(res, open(os.path.join(H, 'restarts_p2p5.json'), 'w'), indent=1)
