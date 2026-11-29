"""s9_lib.py -- module resolution of the NEI for Table S9 (type A) and the module tables of type B (2026-11-01).

Embedding protocol = census / Task 3 (nei_gpu evaluator, the lean engine of t3_common.nei_engine): SMACOF (<=500 iterations,
eps 1e-10, seed 1000+m) then L-BFGS-B (maxiter 1e5, ftol 1e-18, gtol 1e-12) with the archived F/2 convention. The terminal
configurations are kept. Everything below is computed from them:
  pair split      r_ij split into intra/inter-module pairs of the REAL partition (plain 'pl', degree-corrected 'dc'),
                  f_intra, I_intra, I_inter (Eq. pairsplit), and delta-shells (>=5 pairs of each kind) -> ell_sh
  rigidity        module (>=10 nodes) and whole-graph orthogonal Procrustes residual / RMS size, terminal-pair mean,
                  first 50 terminals (as Task 1)
  orientation     s_k^(a) = det R_k^(a) det R^(a) against terminal 0, modules with >=3 nodes (Eq. orient)
  between/within  law of total variance for any terminal partition, split by intra/inter pairs (Eq. decomp)
  spectrum        projected Hessian (rigid deflation, hess_spec_gpu.py convention), lam_tilde = lam / mean_pos,
                  64 softest, D_spec (floor 1e-12), complete linkage classes at eps = 0.003, 0.01, 0.03, 0.1
"""
import numpy as np

EPS_LIST = (0.003, 0.01, 0.03, 0.1)


# ---------------------------------------------------------------- embedding
def embed(D, M, device=None, seed0=1000, p=2, log=None):
    import nei_gpu as GP
    from scipy.optimize import minimize
    n = D.shape[0]
    GP._init(D, p, 500, 1e-10, 1e-12, device=device, gpu_smacof=True)
    ev = GP._G['ev']; Xs = np.zeros((M, n, p)); cap = 0; F = np.zeros(M)
    try:
        for m in range(M):
            if GP._G.get('gpu_smacof'):
                Y, _, nit = ev.smacof(seed0 + m, 500, 1e-10)
            else:
                Y, _, nit = GP.smacof(D, n_components=p, n_init=1, max_iter=500, eps=1e-10, random_state=seed0 + m,
                                      normalized_stress=False, n_jobs=1, return_n_iter=True)
            cap += nit >= 500
            res = minimize(ev.fg, Y.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=100000, ftol=1e-18, gtol=1e-12))
            Xs[m] = res.x.reshape(n, p); F[m] = res.fun
            if log and (m + 1) % 50 == 0:
                log(f'embed {m + 1}/{M}')
    finally:
        ev.close(); GP._G.clear()
    return Xs, F, cap / M


# ---------------------------------------------------------------- pair statistics
def pair_moments(Xs):
    from scipy.spatial.distance import pdist
    M = Xs.shape[0]; s1 = s2 = None
    for m in range(M):
        d = pdist(Xs[m])
        if s1 is None:
            s1 = np.zeros_like(d); s2 = np.zeros_like(d)
        s1 += d; s2 += d * d
    mu = s1 / M; var = np.maximum(s2 / M - mu * mu, 0.0); ok = mu > 0
    r = np.zeros_like(mu); r[ok] = var[ok] / mu[ok] ** 2
    return mu, r, ok


def iu_of(n):
    return np.triu_indices(n, 1)   # same order as scipy pdist (row-major upper triangle)


def pair_split(r, ok, lab, dl, iu):
    intra = (lab[iu[0]] == lab[iu[1]]) & ok; inter = (lab[iu[0]] != lab[iu[1]]) & ok
    I = float(r[ok].mean()); fi = float(intra.sum() / ok.sum())
    Ii = float(r[intra].mean()) if intra.any() else float('nan'); Io = float(r[inter].mean()) if inter.any() else float('nan')
    assert abs(fi * (0 if intra.sum() == 0 else Ii) + (1 - fi) * (0 if inter.sum() == 0 else Io) - I) <= 1e-10 * I + 1e-18
    sh = []; num = den = 0.0
    # vectorized over shells (same result as looping over np.unique(dl[ok])); pairs with ok=False never enter a shell
    sel = intra | inter
    u, inv = np.unique(dl[sel], return_inverse=True)
    isin = intra[sel]; rs = r[sel]; K = u.size
    na = np.bincount(inv, weights=isin, minlength=K).astype(np.int64); nb = np.bincount(inv, weights=~isin, minlength=K).astype(np.int64)
    sa = np.bincount(inv, weights=np.where(isin, rs, 0.0), minlength=K); sb = np.bincount(inv, weights=np.where(isin, 0.0, rs), minlength=K)
    for k in np.where((na >= 5) & (nb >= 5))[0]:
        am, bm = sa[k] / na[k], sb[k] / nb[k]
        sh.append([float(u[k]), int(na[k]), int(nb[k]), float(am), float(bm)])
        if am > 0 and bm > 0:
            w = na[k] + nb[k]; num += w * np.log(am / bm); den += w
    return dict(B=int(lab.max() + 1), f_intra=fi, f_inter=1 - fi, I_intra=Ii, I_inter=Io,
                ell_sh=float(num / den) if den else float('nan'), n_shell=len(sh), shells=sh)


def between_within(Xs, mu, ok, part, lab, iu):
    """Eq. (decomp) for a terminal partition `part` (length M), split by intra/inter pairs of `lab`.
    Returns I_b, I_w and the four cells (each a share-weighted contribution to I, i.e. the four add to I)."""
    from scipy.spatial.distance import pdist
    M = Xs.shape[0]; ks = np.unique(part); Q = int(ok.sum())
    bvar = np.zeros_like(mu)
    for k in ks:
        idx = np.where(part == k)[0]; P = idx.size / M
        mk = np.zeros_like(mu)
        for a in idx:
            mk += pdist(Xs[a])
        mk /= idx.size
        bvar += P * (mk - mu) ** 2
    rb = np.zeros_like(mu); rb[ok] = bvar[ok] / mu[ok] ** 2
    intra = (lab[iu[0]] == lab[iu[1]]) & ok; inter = (lab[iu[0]] != lab[iu[1]]) & ok
    return dict(I_b=float(rb[ok].sum() / Q), I_b_intra=float(rb[intra].sum() / Q), I_b_inter=float(rb[inter].sum() / Q),
                k=int(ks.size)), rb


def adjusted_share(Ib, I, k, M):
    if not (1 < k < M) or I <= 0:
        return float('nan')
    b = (k - 1) / (M - 1)
    return float((Ib / I - b) / (1 - b))


def n_eff_of(part):
    _, c = np.unique(part, return_counts=True); P = c / c.sum()
    return float(1.0 / (P ** 2).sum())


# ---------------------------------------------------------------- Procrustes: rigidity and orientation states
def _procrustes(A, B):
    """min_R ||A - B R|| over orthogonal R (reflections allowed); A, B centred. Returns residual^2, det R."""
    U_, s, Vt = np.linalg.svd(B.T @ A)
    R = U_ @ Vt
    return max(float((A ** 2).sum() + (B ** 2).sum() - 2 * s.sum()), 0.0), float(np.linalg.det(R))


def rigidity(Xs, lab, M0=50, nmin=10):
    Xs = Xs[:M0]; M = Xs.shape[0]
    mods = [np.where(lab == k)[0] for k in range(lab.max() + 1)]
    out = []
    for k, ix in enumerate([m for m in mods if m.size >= nmin] + [np.arange(Xs.shape[1])]):
        res = []
        for i in range(M):
            A = Xs[i, ix] - Xs[i, ix].mean(0)
            for j in range(i + 1, M):
                B = Xs[j, ix] - Xs[j, ix].mean(0)
                sc = ((A ** 2).sum() + (B ** 2).sum()) / 2
                r2, _ = _procrustes(A, B); res.append(np.sqrt(r2 / sc) if sc > 0 else 0.0)
        out.append(dict(size=int(ix.size), mean=float(np.mean(res)), median=float(np.median(res))))
    mod, whole = out[:-1], out[-1]
    return dict(n_mod=len(mod), rho_mod=float(np.median([m['median'] for m in mod])) if mod else float('nan'),
                rho_all=whole['median'], modules=mod)


def orientation(Xs, lab, nmin=3):
    M, N, p = Xs.shape
    mods = [np.where(lab == k)[0] for k in range(lab.max() + 1)]; big = [ix for ix in mods if ix.size >= nmin]
    ref = Xs[0] - Xs[0].mean(0)
    S = np.ones((M, len(big)), np.int8)
    for a in range(1, M):
        A = Xs[a] - Xs[a].mean(0)
        _, dg = _procrustes(ref, A)
        for k, ix in enumerate(big):
            _, dk = _procrustes(ref[ix] - ref[ix].mean(0), A[ix] - A[ix].mean(0))
            S[a, k] = int(np.sign(dk * dg))
    keys = [''.join('+' if v > 0 else '-' for v in row) for row in S]
    _, part = np.unique(keys, return_inverse=True)
    return dict(B_prime=len(big), n_st=int(part.max() + 1), n_eff=n_eff_of(part)), part


# ---------------------------------------------------------------- Hessian spectrum (hess_spec_gpu.py convention, numpy)
def spectrum_soft(X, Delta, n_soft=64):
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
    lam = np.linalg.eigvalsh(H)
    assert np.all(np.abs(lam[-q:] - sigma) < 1e-6 * abs(sigma))
    lam = lam[:n - q]; pos = lam[lam > 0]
    mean_pos = float(pos.mean()) if pos.size else float('nan')
    return lam[:min(n_soft, lam.size)], mean_pos


def spectrum_soft_torch(X, Delta, n_soft=64, device='cuda:0'):
    """Same quantity as spectrum_soft, built and diagonalized in fp64 with torch (hess_spec_gpu.py build_H/deflation)."""
    import torch
    dev = torch.device(device)
    Xt = torch.as_tensor(X, dtype=torch.float64, device=dev); Dt = torch.as_tensor(Delta, dtype=torch.float64, device=dev)
    N, p = Xt.shape; n = N * p
    dif = Xt[:, None, :] - Xt[None, :, :]; Dm = torch.linalg.norm(dif, dim=2); Dm.fill_diagonal_(1.0)
    U = dif / Dm[:, :, None]; S = Dt / Dm; del dif
    W2 = 2.0 * (1.0 - torch.eye(N, dtype=torch.float64, device=dev))
    H = torch.zeros((N, p, N, p), dtype=torch.float64, device=dev)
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
        v = torch.zeros((N, p), dtype=torch.float64, device=dev); v[:, k] = 1.0; cols.append(v.reshape(-1))
    v = torch.zeros((N, p), dtype=torch.float64, device=dev); v[:, 0] = -Xc[:, 1]; v[:, 1] = Xc[:, 0]; cols.append(v.reshape(-1))
    Qm, _ = torch.linalg.qr(torch.stack(cols, 1), mode='reduced'); q = Qm.shape[1]
    sigma = float(torch.diagonal(H).sum().item()) / n * 1e3 + 1.0
    HQ = H @ Qm; QHQ = Qm.T @ HQ
    H -= HQ @ Qm.T; H -= Qm @ HQ.T; H += Qm @ (QHQ + sigma * torch.eye(q, dtype=torch.float64, device=dev)) @ Qm.T
    H = 0.5 * (H + H.T)
    lam = torch.linalg.eigvalsh(H); del H, HQ
    assert torch.all((lam[-q:] - sigma).abs() < 1e-6 * abs(sigma))
    lam = lam[:n - q]; pos = lam[lam > 0]
    mean_pos = float(pos.mean().item()) if pos.numel() else float('nan')
    out = lam[:min(n_soft, lam.numel())].cpu().numpy()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return out, mean_pos


def dspec_matrix(lt):
    """lt: (M, n_s) lam_tilde. D_spec(a,b) = rms of log10 difference, floor 1e-12."""
    L = np.log10(np.where(lt > 0, lt, 1e-12))
    from scipy.spatial.distance import pdist
    return pdist(L) / np.sqrt(L.shape[1])


def classes(dvec, M, eps_list=EPS_LIST):
    from scipy.cluster.hierarchy import linkage, fcluster
    Z = linkage(dvec, method='complete')
    out = {}
    for e in eps_list:
        part = fcluster(Z, t=e, criterion='distance') - 1
        out[e] = part
    return out


def block_split(Xs, labs, dl, iu, nb=10):
    """Mean over nb disjoint blocks of M/nb terminals of I, I_intra, I_inter (per partition key); each block uses
    its own pair moments, so I = f_intra I_intra + f_inter I_inter holds in every block and in the mean."""
    M = Xs.shape[0]; m = M // nb; blocks = []
    for b in range(nb):
        mu, rr, ok = pair_moments(Xs[b * m:(b + 1) * m])
        blk = dict(I=float(rr[ok].mean()))
        for key, lab in labs.items():
            ps = pair_split(rr, ok, lab, dl, iu)
            blk[key] = {k: ps[k] for k in ('B', 'f_intra', 'I_intra', 'I_inter', 'ell_sh', 'n_shell') if k in ps}
        blocks.append(blk)
    mean = dict(I=float(np.mean([b['I'] for b in blocks])), I_se=float(np.std([b['I'] for b in blocks], ddof=1) / np.sqrt(nb)))
    for key in labs:
        for k in ('I_intra', 'I_inter'):
            v = [b[key][k] for b in blocks if b[key].get(k) == b[key].get(k) and b[key].get(k) is not None]
            mean.setdefault(key, {})[k] = float(np.mean(v)) if len(v) == nb else float('nan')
        mean[key]['f_intra'] = blocks[0][key]['f_intra']
    return dict(nb=nb, m=m, mean=mean, blocks=blocks)
