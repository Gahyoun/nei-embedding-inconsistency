"""coincide.py -- why does the guard change hit fractions? For cells 85,6 / 75,16 / 97,18: run the SMACOF stage of the
original solver (same seeds) and record the minimum pair distance at its end and whether any r_ij == 0 occurred."""
import os, sys, json, numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'NEI-typeC-p1p5-review-2026-11-27')
def smacof_end(args):
    D, seed = args; n = len(D); Wt = np.ones_like(D) - np.eye(n); rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2)) * D.mean()
    V = -Wt.copy(); np.fill_diagonal(V, 0); V[np.diag_indices(n)] = -V.sum(1); Vp = np.linalg.pinv(V); zero = False
    for it in range(5000):
        U = X[:, None] - X[None]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1.0)
        if (R == 0).any(): zero = True
        with np.errstate(all='ignore'): B = -Wt * D / R
        np.fill_diagonal(B, 0.0); B[np.diag_indices(n)] = -B.sum(1); Xn = Vp @ (B @ X)
        if not np.all(np.isfinite(Xn)): return dict(nan=True, zero=zero, it=it)
        if np.abs(Xn - X).max() < 1e-9 * D.max(): X = Xn; break
        X = Xn
    R = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(R, np.inf)
    return dict(nan=False, zero=zero, it=it, rmin=float(R.min()))
if __name__ == '__main__':
    sys.path.insert(0, R0); os.chdir(R0)
    import restarts_p2p5 as RR
    from multiprocessing import Pool
    res = {}
    with Pool(3) as pool:
        for key in ('85,6', '75,16', '97,18'):
            n, k = map(int, key.split(',')); D = RR.Dmat(n, k)
            o = pool.map(smacof_end, [(D, 50_000 + s) for s in range(120)])
            rm = np.array([x.get('rmin', 0) for x in o])
            res[key] = dict(nan=sum(x['nan'] for x in o), zero_hit=sum(x['zero'] for x in o), rmin_lt_1e6=int((rm < 1e-6).sum()), rmin_lt_1e3=int((rm < 1e-3).sum()),
                            rmin_median=float(np.median(rm)), not_converged=sum(x['it'] == 4999 for x in o))
            print(key, res[key], flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coincide.json'), 'w'), indent=1)
