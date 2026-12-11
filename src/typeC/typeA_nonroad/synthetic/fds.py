"""fds.py -- full-dimensional (unconstrained) raw-stress optimum by a Burer-Monteiro staircase with a dual certificate.
F(X) = sum_{i<j} (r_ij - D_ij)^2 is convex in the centered Gram matrix, so its minimum F_inf has a unique distance table and
a unique centered Gram G*. p_sat = rank G* is a graph invariant. Certificate: L_omega X = 0 and L_omega >= 0 (PSD).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import eigh


def fg(x, D, p):
    X = x.reshape(-1, p)
    r = squareform(pdist(X))
    with np.errstate(divide='ignore', invalid='ignore'):
        W = np.where(r > 0, 1.0 - D / np.where(r > 0, r, 1.0), 0.0)
    np.fill_diagonal(W, 0.0)
    iu = np.triu_indices(len(D), 1)
    f = ((r - D)[iu] ** 2).sum()
    g = 2.0 * (np.diag(W.sum(1)) - W) @ X
    return f, g.ravel()


def lomega(X, D):
    r = squareform(pdist(X)); np.fill_diagonal(r, 1.0)
    W = 1.0 - D / r; np.fill_diagonal(W, 0.0)
    return np.diag(W.sum(1)) - W


def cmds(D, p):
    n = len(D); J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    w, V = w[::-1][:p], V[:, ::-1][:, :p]
    return V * np.sqrt(np.clip(w, 1e-6, None))


def lbfgs(X, D, gtol=1e-11, maxiter=200000):
    p = X.shape[1]
    res = minimize(fg, X.ravel(), args=(D, p), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=maxiter, gtol=gtol, ftol=0, maxcor=50))
    X = res.x.reshape(-1, p)
    return X - X.mean(0), res.fun


def fds(D, r0=3, tol_neg=1e-9, max_rounds=200, add=4, seed=0):
    rng = np.random.default_rng(seed)
    n = len(D)
    X, F = lbfgs(cmds(D, min(r0, n - 1)), D)
    hist = []
    for k in range(max_rounds):
        L = lomega(X, D)
        lam, V = eigh(L)
        scale = np.abs(lam).max()
        neg = np.where(lam < -tol_neg * scale)[0]
        hist.append((X.shape[1], F, float(lam[0] / scale)))
        if len(neg) == 0:
            break
        m = min(len(neg), add)
        amp = np.sqrt(np.abs(lam[neg[:m]]) / scale) * np.sqrt(F / n) * 0.3 + 1e-3
        Z = V[:, neg[:m]] * amp + 1e-6 * rng.standard_normal((n, m))
        X, F = lbfgs(np.hstack([X, Z]), D)
        # drop numerically dead directions
        U, s, Wt = np.linalg.svd(X, full_matrices=False)
        keep = s > 1e-7 * s[0]
        X = U[:, keep] * s[keep]
    U, s, Wt = np.linalg.svd(X, full_matrices=False)
    L = lomega(X, D); lam = eigh(L, eigvals_only=True); scale = np.abs(lam).max()
    out = dict(n=n, F_inf=float(F), Q=float((np.triu(D, 1) ** 2).sum()), sv=s, lam=lam / scale,
               grad=float(np.abs(fg(X.ravel(), D, X.shape[1])[1]).max()), rounds=len(hist), hist=hist,
               certified=bool(lam[0] >= -tol_neg * scale))
    out['rank_primal'] = int((s ** 2 > 1e-8 * s[0] ** 2).sum())
    out['nullity_dual'] = int((lam < 1e-7).sum()) - 1   # minus the all-ones vector
    return X, out
