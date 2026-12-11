"""shape.py -- what does the rank-3 global minimum of P_n+(0,k) look like? (2026-11-29)
Hypothesis to test: in the plane the cycle looks 'too small' from the tail (far side at Euclidean <= 2R, graph pi R);
in p=3 the cycle stretches along the tail axis and buckles out of plane to restore its transverse distances.
For each cell: lowest of M restarts at p=2 and p=3 (raw stress, census solver), certificate, principal axes,
cycle extent along / across the tail axis, Fourier content of the out-of-plane coordinate on the cycle,
and stress split into cycle-cycle / tail-cycle / tail-tail pairs. Cycle = vertices 0..k, tail = k+1..n-1 (attached at k)."""
import os, sys, json, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
sys.path.insert(0, os.path.join(R, '..', 'NEI-typeC-twoblock-2026-11-27'))
from wbridge import solve

def Dmat(n, k):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); a, b = np.minimum(i, j), np.maximum(i, j)
    return np.minimum((b - a).astype(float), a + 1 + np.abs(k - b))

def cert(X, D):
    n = len(X); Rr = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(Rr, 1)
    W = 1 - D / Rr; np.fill_diagonal(W, 0); L = np.diag(W.sum(1)) - W
    U, sv, _ = np.linalg.svd(np.column_stack([np.ones(n), X - X.mean(0)]), full_matrices=True)
    C = U[:, int((sv > 1e-8 * sv.max()).sum()):]
    return float(np.linalg.eigvalsh(C.T @ L @ C)[0]) if C.shape[1] else float('inf')

def best(D, p, M, pool):
    out = [o for o in pool.map(solve, [(D, np.ones_like(D) - np.eye(len(D)), p, 70_000 + s) for s in range(M)]) if np.isfinite(o[1]) and o[2] < 1e-7]
    X, F, _ = min(out, key=lambda o: o[1]); return X - X.mean(0), float(F)

def describe(X, D, n, k):
    cyc = np.arange(k + 1); tail = np.arange(k + 1, n)
    U, s, Vt = np.linalg.svd(X, full_matrices=False); Y = X @ Vt.T          # principal-axis coordinates
    t = X[n - 1] - X[k]; t /= np.linalg.norm(t)                               # tail axis: attachment -> tail end
    e = X[cyc] - X[cyc].mean(0)
    along = e @ t; perp = e - np.outer(along, t)
    # transverse width: largest extent in the plane of PC1,PC2 orthogonal to t (for p=3 also report the out-of-plane part)
    Rm = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); res = Rm - D; iu = np.triu_indices(n, 1)
    g = lambda A, B: float(sum((res[i, j]) ** 2 for i in A for j in B if i < j) if A is B else (res[np.ix_(A, B)] ** 2).sum())
    split = dict(cc=g(cyc, cyc), tc=g(tail, cyc), tt=g(tail, tail))
    sgn_tc = float(res[np.ix_(tail, cyc)].mean())                             # mean signed residual tail-cycle (<0: too close)
    far = cyc[np.argsort(D[k, cyc])[-max(1, (k + 1) // 6):]]                 # far side of the cycle seen from the attachment
    sgn_far = float(res[np.ix_(tail, far)].mean())
    d = dict(sv=[round(float(x), 4) for x in s], cos_tail_pc1=round(float(abs(Vt[0] @ t)), 4),
             cyc_along=round(float(np.ptp(along)), 3), cyc_perp=round(float(np.linalg.norm(perp, axis=1).max() * 2), 3),
             split={a: round(b, 4) for a, b in split.items()}, res_tail_cyc=round(sgn_tc, 4), res_tail_far=round(sgn_far, 4))
    if X.shape[1] == 3:
        z = Y[:, 2]; th = 2 * np.pi * (k - cyc) / (k + 1)                     # angle along the cycle, 0 at the attachment
        zc = z[cyc]; A = np.column_stack([np.ones_like(th)] + [f(m * th) for m in range(1, 5) for f in (np.cos, np.sin)])
        c, *_ = np.linalg.lstsq(A, zc, rcond=None); pw = {f'{nm}{m}': round(float(c[1 + 2 * (m - 1) + o] ** 2), 5) for m in range(1, 5) for o, nm in ((0, 'cos'), (1, 'sin'))}
        d.update(z_rms_cycle=round(float(np.sqrt((zc ** 2).mean())), 4), z_rms_tail=round(float(np.sqrt((z[tail] ** 2).mean())), 4) if len(tail) else 0,
                 fourier_power=pw, fit_R2=round(float(1 - ((zc - A @ c) ** 2).sum() / ((zc - zc.mean()) ** 2).sum()), 4))
    return d

if __name__ == '__main__':
    cells = [tuple(map(int, c.split(','))) for c in sys.argv[1:]] or [(30, 10), (30, 20), (100, 10), (100, 20), (100, 40), (100, 54), (100, 70), (100, 76), (100, 80)]
    path = os.path.join(H, 'shape.json'); out = json.load(open(path)) if os.path.exists(path) else {}
    with Pool(8) as pool:
        for n, k in cells:
            D = Dmat(n, k); r = {}
            for p in (2, 3):
                X, F = best(D, p, 16, pool); np.save(os.path.join(H, f'X_{n}_{k}_p{p}.npy'), X)
                r[p] = dict(F=F, cert=cert(X, D), rank=int((np.linalg.svd(X, compute_uv=False) > 1e-6).sum()), **describe(X, D, n, k))
            out[f'{n},{k}'] = r; json.dump(out, open(path, 'w'), indent=1)
            print(n, k, json.dumps(r), flush=True)
