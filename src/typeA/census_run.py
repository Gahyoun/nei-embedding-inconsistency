"""Census protocol, copied verbatim from nei_sweep_v2.py (_stress_grad/_init/_one_run),
so that terminal configurations here match the archived census map (incl. the grad/2 convention)."""
import numpy as np
from scipy.optimize import minimize
from sklearn.manifold import smacof

_G = {}


def _stress_grad(x, Delta, n, p):
    X = x.reshape(n, p)
    diff = X[:, None, :] - X[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    np.fill_diagonal(d, 1.0)
    r = d - Delta
    np.fill_diagonal(r, 0.0)
    F = 0.5 * float((r ** 2).sum())
    w = r / d
    np.fill_diagonal(w, 0.0)
    return F, ((w[:, :, None] * diff).sum(1)).ravel()


def init(Delta, p=2, max_iter=500, eps=1e-10, gtol=1e-12):
    _G.update(Delta=Delta, p=p, max_iter=max_iter, eps=eps, gtol=gtol, n=Delta.shape[0])


def one_run(seed):
    Delta, p, n = _G["Delta"], _G["p"], _G["n"]
    Y, st, nit = smacof(Delta, n_components=p, n_init=1, max_iter=_G["max_iter"],
                        eps=_G["eps"], random_state=seed, normalized_stress=False,
                        n_jobs=1, return_n_iter=True)
    res = minimize(_stress_grad, Y.ravel(), args=(Delta, n, p), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=100000, ftol=1e-18, gtol=_G["gtol"]))
    X = res.x.reshape(n, p)
    X -= X.mean(0, keepdims=True)
    F1, g1 = _stress_grad(res.x, Delta, n, p)
    return X.astype(np.float32), float(F1), float(np.linalg.norm(g1)), str(res.message)
