"""hd_lib.py -- non-road Hessian spectra (p=2) and dimension sweep p=3,4,5 (track hess_pdim_nonroad, 2026-11-10).

Reuses the census code in nei_s9/ verbatim (imported, not copied):
  graph + Delta   t3_common.load_real / delta_of, null_census.make_null (+ fastswitch, exact same graph per seed)
  embedding       s9_lib.embed  (SMACOF <=500, eps 1e-10, seeds seed0+m, then L-BFGS-B maxiter 1e5, ftol 1e-18,
                  gtol 1e-12, archived F/2 convention; nei_gpu StressCPU on CPU / StressGPU on CUDA)
  pair moments    s9_lib.pair_moments (variance divisor M, r = var/mu^2 over pairs with mu>0)
  Hessian         same H and rigid deflation as s9_lib.spectrum_soft / spectrum_soft_torch (hess_spec_gpu.py
                  convention: K_ij = 2[u u^T + (1-delta/d)(I-u u^T)], translations + rotation deflated by QR + shift)
Added here: full eigenvalue spectrum statistics (n_neg, soft fraction, PN_1 by shifted inverse iteration).
"""
import os, sys, json, time
import numpy as np

S9 = os.environ.get('S9_DIR') or os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'nei_s9'))
os.environ.setdefault('NEI_ARCH', os.path.join(S9, 'arch'))
if S9 not in sys.path:
    sys.path.insert(0, S9)
UNWEIGHTED = {'the_reduced_Chilean_power_grid_Seung-Woo_Son'}   # as in s9_run.py


def atomic_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def atomic_npz(path, **kw):
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


def atomic_npy(path, arr):
    tmp = path[:-4] + '.tmp.npy'
    np.save(tmp, arr)
    os.replace(tmp, path)


# ---------------------------------------------------------------- graphs
def real_graph(path):
    from t3_common import load_real, stem_of, delta_of
    p = path if os.path.isabs(path) else os.path.join(S9, path)
    G, w = load_real(p)
    stem = stem_of(p)
    if stem in UNWEIGHTED:
        w = None
    nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}
    edges = np.asarray([(idx[a], idx[b]) for a, b in G.edges()], np.int64)
    Ln = np.asarray([G[a][b][w] for a, b in G.edges()], float) if w is not None else np.zeros(0)
    return G, w, stem, delta_of(G.number_of_nodes(), edges, Ln)


def null_delta(G, w, stem, model, r):
    import null_census as NC, fastswitch
    from t3_common import delta_of
    fastswitch.install()
    edges, Ln, m_ = NC.make_null(G, w, model, r, stem)
    edges = np.asarray(edges, np.int64)
    return delta_of(m_['N'], edges, np.asarray(Ln, float)), dict(N=int(m_['N']), E=int(len(edges)))


# ---------------------------------------------------------------- embedding / NEI
def embed(D, M, p, seed0=1000, device=None):
    import s9_lib as L
    return L.embed(D, M, device=device, seed0=seed0, p=p)


def nei_of(Xs):
    import s9_lib as L
    mu, r, ok = L.pair_moments(Xs)
    return float(r[ok].mean()), float(r[ok].var()), int(ok.sum())


# ---------------------------------------------------------------- Hessian (p=2)
def build_hperp_np(X, Delta):
    """Projected Hessian with rigid modes shifted to sigma (s9_lib.spectrum_soft, returned instead of diagonalized)."""
    N, p = X.shape; n = N * p
    dif = X[:, None, :] - X[None, :, :]; Dm = np.sqrt((dif ** 2).sum(-1)); np.fill_diagonal(Dm, 1.0)
    U = dif / Dm[:, :, None]; S = Delta / Dm
    off = 1.0 - np.eye(N); W2 = 2.0 * off
    H = np.zeros((N, p, N, p))
    for a in range(p):
        for b in range(p):
            H[:, a, :, b] = -W2 * (S * U[:, :, a] * U[:, :, b] + ((1.0 - S) if a == b else 0.0))
    del dif, U, S
    dg = -H.sum(axis=2); ii = np.arange(N)
    for a in range(p):
        for b in range(p):
            H[ii, a, ii, b] = dg[:, a, b]
    H = H.reshape(n, n)
    cols = []
    for k in range(p):
        v = np.zeros((N, p)); v[:, k] = 1.0; cols.append(v.ravel())
    Xc = X - X.mean(0)
    v = np.zeros((N, p)); v[:, 0] = -Xc[:, 1]; v[:, 1] = Xc[:, 0]; cols.append(v.ravel())
    Qm, _ = np.linalg.qr(np.stack(cols, 1)); q = Qm.shape[1]
    sigma = float(np.trace(H)) / n * 1e3 + 1.0
    HQ = H @ Qm; QHQ = Qm.T @ HQ
    H -= HQ @ Qm.T; H -= Qm @ HQ.T; H += Qm @ (QHQ + sigma * np.eye(q)) @ Qm.T; H = 0.5 * (H + H.T)
    return H, q, sigma


def _stats(lam, N, p):
    n = lam.size; mx = float(np.abs(lam).max())
    pos = lam[lam > 0]; mp = float(pos.mean()) if pos.size else float('nan')
    Q = N * (N - 1) / 2
    return dict(n=int(n), lam1=float(lam[0]), lam2=float(lam[1]), lam_max=float(lam[-1]), mean_pos=mp,
                lam_tilde_min=float(lam[0] / mp), n_neg=int((lam < -1e-10 * mx).sum()), n_nonpos=int((lam <= 0).sum()),
                soft_frac=float((lam < 0.1 * mp).mean()), stable_soft_frac=float(((lam > 0) & (lam < 0.1 * mp)).mean()),
                chi_proxy=float(1.0 - n * mp / (4 * Q)))


def _pn(v, N, p):
    pi = (v.reshape(N, p) ** 2).sum(1); pi /= pi.sum()
    return float(1.0 / (pi ** 2).sum())


def hess_terminal_np(X, Delta, n_keep=None):
    """Full spectrum + stats + PN_1 on CPU. Returns (lam_kept, stats)."""
    import scipy.linalg as sl
    X = np.asarray(X, np.float64); N, p = X.shape
    H, q, sigma = build_hperp_np(X, Delta)
    n = H.shape[0]
    lam = np.linalg.eigvalsh(H)
    assert np.all(np.abs(lam[-q:] - sigma) < 1e-6 * abs(sigma))
    lam = lam[:n - q]
    st = _stats(lam, N, p); mx = float(np.abs(lam).max())
    shift = lam[0] - 1e-7 * mx
    H[np.diag_indices(n)] -= shift
    lu = sl.lu_factor(H, overwrite_a=True, check_finite=False)
    v = np.random.default_rng(12345).standard_normal(n)
    for _ in range(4):
        v = sl.lu_solve(lu, v, check_finite=False); v /= np.linalg.norm(v)
    del H, lu
    H2, _, _ = build_hperp_np(X, Delta)
    Hv = H2 @ v; rq = float(v @ Hv)
    st.update(PN1=_pn(v, N, p), PN1_rq=rq, PN1_resid=float(np.linalg.norm(Hv - rq * v) / mx),
              gap12_rel=float((lam[1] - lam[0]) / mx))
    return (lam if n_keep is None else lam[:n_keep]), st


def hess_terminal_torch(X, Delta, n_keep=256, device='cuda:0'):
    """Same as hess_terminal_np in fp64 torch (s9_lib.spectrum_soft_torch build + deflation)."""
    import torch
    dev = torch.device(device); f64 = torch.float64
    Xn = np.asarray(X, np.float64); N, p = Xn.shape; n = N * p
    Xt = torch.as_tensor(Xn, dtype=f64, device=dev); Dt = torch.as_tensor(Delta, dtype=f64, device=dev)

    def build():
        dif = Xt[:, None, :] - Xt[None, :, :]; Dm = torch.linalg.norm(dif, dim=2); Dm.fill_diagonal_(1.0)
        U = dif / Dm[:, :, None]; S = Dt / Dm; del dif
        W2 = 2.0 * (1.0 - torch.eye(N, dtype=f64, device=dev))
        H = torch.zeros((N, p, N, p), dtype=f64, device=dev)
        for a in range(p):
            for b in range(p):
                H[:, a, :, b] = -W2 * (S * U[:, :, a] * U[:, :, b] + ((1.0 - S) if a == b else 0.0))
        del U, S, Dm, W2
        dg = -H.sum(dim=2); ii = torch.arange(N, device=dev)
        for a in range(p):
            for b in range(p):
                H[ii, a, ii, b] = dg[:, a, b]
        H = H.reshape(n, n)
        Xc = Xt - Xt.mean(0); cols = []
        for k in range(p):
            v = torch.zeros((N, p), dtype=f64, device=dev); v[:, k] = 1.0; cols.append(v.reshape(-1))
        v = torch.zeros((N, p), dtype=f64, device=dev); v[:, 0] = -Xc[:, 1]; v[:, 1] = Xc[:, 0]; cols.append(v.reshape(-1))
        Qm, _ = torch.linalg.qr(torch.stack(cols, 1), mode='reduced'); q = Qm.shape[1]
        sigma = float(torch.diagonal(H).sum().item()) / n * 1e3 + 1.0
        HQ = H @ Qm; QHQ = Qm.T @ HQ
        H -= HQ @ Qm.T; H -= Qm @ HQ.T; H += Qm @ (QHQ + sigma * torch.eye(q, dtype=f64, device=dev)) @ Qm.T
        H = 0.5 * (H + H.T)
        return H, q, sigma

    H, q, sigma = build()
    lam_t = torch.linalg.eigvalsh(H)
    assert torch.all((lam_t[-q:] - sigma).abs() < 1e-6 * abs(sigma))
    lam = lam_t[:n - q].cpu().numpy(); del lam_t
    st = _stats(lam, N, p); mx = float(np.abs(lam).max())
    H.diagonal().sub_(lam[0] - 1e-7 * mx)
    LU, piv = torch.linalg.lu_factor(H); del H
    g = torch.Generator(device='cpu').manual_seed(12345)
    v = torch.randn(n, 1, dtype=f64, generator=g).to(dev)
    for _ in range(4):
        v = torch.linalg.lu_solve(LU, piv, v); v /= torch.linalg.norm(v)
    del LU, piv
    H, _, _ = build()
    Hv = H @ v; rq = float((v.T @ Hv).item()); res = float(torch.linalg.norm(Hv - rq * v).item() / mx)
    vv = v[:, 0].cpu().numpy(); del H, Hv
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    st.update(PN1=_pn(vv, N, p), PN1_rq=rq, PN1_resid=res, gap12_rel=float((lam[1] - lam[0]) / mx))
    return lam[:n_keep], st
