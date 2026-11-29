"""t3_common.py -- shared pieces of the local Task 3 (community rung, microcanonical DC-SBM null), 2026-10-21.
Census conventions reused verbatim: loader + GCC + force_unweighted (null_census.load_real), graph_seed hash,
edge-length rule of null_census.make_null (permutation of the empirical multiset; subset if fewer edges, supplement
with replacement if more), embedding = archived SMACOF (<=500, 1e-10) then L-BFGS-B with the archived gradient
convention (F/2 scaling, gtol 1e-12, ftol 1e-18), seeds 1000..1000+M-1, variance divisor M.
"""
import os, sys, re, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = os.path.realpath(os.environ.get('NEI_ARCH', os.path.join(HERE, '..', 'arch')))
sys.path[:0] = [ARCH, os.path.join(ARCH, 'Real_network_NEI'), os.path.join(ARCH, 'Real_network_NEI', 'census')]
import run_nei_unified as U
U.SPECIAL_DIR_RULES = {k: v.replace(U.NEI_DATA_ROOT, os.path.join(ARCH, 'Real_network_NEI')) for k, v in U.SPECIAL_DIR_RULES.items()}
from census_observables import force_unweighted
import arch_mds
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


def stem_of(path):
    b = os.path.basename(path)
    for suf in ('.edges.cleaned.ts', '.cleaned.ts', '.edges.cleaned', '.cleaned', '.edges', '.mtx', '.txt', '.csv'):
        if b.endswith(suf):
            b = b[:-len(suf)]; break
    return re.sub(r'[^A-Za-z0-9._-]+', '_', b).strip('_')


def graph_seed(stem, model, r):
    return int.from_bytes(hashlib.sha256(f'{stem}|{model}|{r}'.encode()).digest()[:4], 'big') & 0x7fffffff


def load_real(path):
    path = os.path.realpath(path)   # the loader dispatches on the path prefix (SPECIAL_DIR_RULES)
    G_raw, meta = U.load_network(path); G = U.get_gcc(G_raw)
    w = meta.get('weight_for_nei', None)
    if w is not None and meta.get('dataset_type') == 'generic' and force_unweighted(path):
        w = None
    return G, w


def lengths_rule(G, w, En, seed):
    if w is None:
        return np.zeros(0)
    vals = np.asarray([G[a][b][w] for a, b in G.edges()], dtype=np.float64); E = len(vals)
    rg = np.random.default_rng(seed)
    L = rg.permutation(vals)[:En] if En <= E else np.r_[rg.permutation(vals), rg.choice(vals, En - E)]
    assert np.all(L > 0)
    return L


def delta_of(N, edges, lengths):
    data = lengths if lengths.size else np.ones(len(edges))
    A = csr_matrix((np.r_[data, data], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(N, N))
    D = np.asarray(shortest_path(A, method='D', directed=False, unweighted=not lengths.size), dtype=np.float64)
    assert np.isfinite(D).all()
    return D


def _grad(x, Delta, n, p):
    X = x.reshape(n, p); diff = X[:, None, :] - X[None, :, :]; d = np.sqrt((diff ** 2).sum(-1)); np.fill_diagonal(d, 1.0)
    r = d - Delta; np.fill_diagonal(r, 0.0); w = r / d; np.fill_diagonal(w, 0.0)
    return 0.5 * float((r ** 2).sum()), ((w[:, :, None] * diff).sum(1)).ravel()


def nei(D, M=50, p=2):
    n = D.shape[0]; iu = np.triu_indices(n, 1); s1 = np.zeros(iu[0].size); s2 = np.zeros(iu[0].size); nit_cap = 0
    for m in range(M):
        Y, _, nit = arch_mds.smacof(D, n_components=p, n_init=1, max_iter=500, eps=1e-10, random_state=1000 + m,
                                    normalized_stress=False, n_jobs=1, return_n_iter=True)
        nit_cap += nit >= 500
        res = minimize(_grad, Y.ravel(), args=(D, n, p), jac=True, method='L-BFGS-B', options=dict(maxiter=100000, ftol=1e-18, gtol=1e-12))
        X = res.x.reshape(n, p); d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))[iu]
        s1 += d; s2 += d * d
    mu = s1 / M; var = np.maximum(s2 / M - mu * mu, 0.0); ok = mu > 0; r = var[ok] / mu[ok] ** 2
    return float(r.mean()), float(r.var()), nit_cap / M


# ---------------------------------------------------------------- lean / GPU engine (2026-10-22, for the N > 2000 networks)
# Same protocol as nei(): SMACOF (<=500, eps 1e-10, seed 1000+m) then L-BFGS-B (maxiter 1e5, ftol 1e-18, gtol 1e-12)
# with the archived convention (F = sum_{i<j} r^2 returned with gradient grad F / 2). The evaluator is the archived
# nei_gpu.py (md5 2d817ae84cb39f60ab413b61ade9b05c), which computes the same arithmetic without (N,N,p) arrays:
# StressCPU + sklearn smacof on CPU, StressGPU + its verbatim GPU port of sklearn _smacof_single on a GPU.
# Terminal distances are taken in float64 from the L-BFGS-B result, as in nei().
def nei_engine(D, M=50, p=2, device=None):
    import nei_gpu as GP
    from scipy.spatial.distance import pdist
    n = D.shape[0]
    GP._init(D, p, 500, 1e-10, 1e-12, device=device, gpu_smacof=True)
    ev = GP._G['ev']; s1 = s2 = None; nit_cap = 0
    try:
        for m in range(M):
            if GP._G.get('gpu_smacof'):
                Y, _, nit = ev.smacof(1000 + m, 500, 1e-10)
            else:
                Y, _, nit = GP.smacof(D, n_components=p, n_init=1, max_iter=500, eps=1e-10, random_state=1000 + m,
                                      normalized_stress=False, n_jobs=1, return_n_iter=True)
            nit_cap += nit >= 500
            res = minimize(ev.fg, Y.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=100000, ftol=1e-18, gtol=1e-12))
            d = pdist(res.x.reshape(n, p))
            if s1 is None:
                s1 = np.zeros_like(d); s2 = np.zeros_like(d)
            s1 += d; s2 += d * d
            del d
    finally:
        ev.close(); GP._G.clear()
    mu = s1 / M; var = np.maximum(s2 / M - mu * mu, 0.0); ok = mu > 0; r = var[ok] / mu[ok] ** 2
    return float(r.mean()), float(r.var()), nit_cap / M


def nei_auto(D, M=50):
    """NEI_ENGINE=lean -> nei_engine on NEI_DEVICE (default cpu); otherwise the original nei()."""
    if os.environ.get('NEI_ENGINE') == 'lean':
        dev = os.environ.get('NEI_DEVICE') or None
        return nei_engine(D, M=M, device=dev)
    return nei(D, M=M)
