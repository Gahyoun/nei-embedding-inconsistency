"""fix_k1_n75.py -- k=1 cells with F_min = nan (first n=75, then n=83) came out F_min = nan (fallback branch): in every restart the Guttman transform puts two points
exactly on top of each other (iteration ~14), and B = -W D / R divides by zero. Rerun with the same pipeline and seeds, but the
standard SMACOF convention B_ij = 0 when r_ij = 0 (de Leeuw). Recompute the stress from X and write it to survey_k1_fix.json
(run_k1.py rewrites survey_k1.json from memory, so fixes live in a separate file; fig_mirror.py reads it last). (2026-11-27)"""
import os, json, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
import restarts_p2p5 as R
from scipy.optimize import minimize
from wbridge import fg, hess
from analyze import rigid_basis

def solve(args):   # wbridge.solve with the r = 0 guard in the Guttman transform
    D, Wt, p, seed = args; n = len(D); rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) * D.mean()
    V = -Wt.copy(); np.fill_diagonal(V, 0); V[np.diag_indices(n)] = -V.sum(1); Vp = np.linalg.pinv(V)
    for it in range(5000):
        U = X[:, None, :] - X[None, :, :]; Rr = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(Rr, 1.0)
        B = np.where(Rr > 0, -Wt * D / np.where(Rr > 0, Rr, 1.0), 0.0); np.fill_diagonal(B, 0.0); B[np.diag_indices(n)] = -B.sum(1)
        Xn = Vp @ (B @ X)
        if np.abs(Xn - X).max() < 1e-9 * D.max(): X = Xn; break
        X = Xn
    X = X + 1e-9 * rng.normal(size=X.shape)            # split exactly coincident points before the gradient steps
    r = minimize(fg, X.ravel(), args=(D, Wt, p), jac=True, method='L-BFGS-B', options=dict(maxiter=20000, gtol=1e-11, ftol=1e-15, maxcor=30))
    X = r.x.reshape(n, p); X -= X.mean(0); F, g = fg(X.ravel(), D, Wt, p)
    for _ in range(40):
        if np.abs(g).max() < 1e-9: break
        Hm = hess(X, D, Wt); G = rigid_basis(X); s = np.abs(np.diag(Hm)).mean()
        dx = np.linalg.solve(Hm + s * G @ G.T, -g); t = 1.0
        while t > 1e-6:
            Xn = X + t * dx.reshape(n, p); Fn, gn = fg(Xn.ravel(), D, Wt, p)
            if Fn <= F + 1e-9 * abs(F): break
            t /= 2
        else: break
        X, F, g = Xn - Xn.mean(0), Fn, gn
    return X, F, np.abs(g).max()
if __name__ == '__main__':
    import math
    p0 = os.path.join(R.H, 'survey_k1.json')
    pf0 = os.path.join(R.H, 'survey_k1_fix.json'); done = json.load(open(pf0)) if os.path.exists(pf0) else {}
    todo = [int(k.split(',')[0]) for k, v in json.load(open(p0)).items() if isinstance(v.get('F_min'), float) and math.isnan(v['F_min']) and k not in done]
    print('nan cells', todo)
    for n in todo:
        D = R.Dmat(n, 1); Wt = np.ones_like(D) - np.eye(n); iu = np.triu_indices(n, 1)
        with Pool(4) as pool: out = pool.map(solve, [(D, Wt, 2, 50_000 + s) for s in range(120)])
        F = []
        for X, f, g in out:
            r = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))[iu]; F.append(float(((r - D[iu]) ** 2).sum()) if np.all(np.isfinite(r)) else np.nan)
        F = np.array(F); ok = np.isfinite(F)
        print(n, 'finite', int(ok.sum()), 'min', np.nanmin(F) if ok.any() else None, 'share', float(np.mean(F[ok] < 1e-6)) if ok.any() else None, flush=True)
        if ok.sum() >= 100:
            pf = os.path.join(R.H, 'survey_k1_fix.json'); d = json.load(open(pf)) if os.path.exists(pf) else {}
            d[f'{n},1'] = dict(M=int(ok.sum()), F_min=float(F[ok].min()), share_gs=float(np.mean(F[ok] < 1e-6)), n_minima=None, nei_terminal=None,
                               cert_lmin=0.0, rank=1, rank_exact=1, note='SMACOF r=0 guard (fix_k1_n75.py); share = F < 1e-6')
            json.dump(d, open(pf + '.tmp', 'w')); os.replace(pf + '.tmp', pf)
