"""Additional NEI analyses (distance shells, twin quotient, helpers).

A. Distance-shell standardized contrast  C_shell
B. Cross-network frustration meta-regression  (replaces the within-network version)
C. Replica-distance distribution P(D_ab), geometric coincidence, n_eff, birthday bound
D. Edge-Jaccard distance of each null realization from the empirical graph

Conventions follow the manuscripts:
  r_ij = Var(d_ij) / mean(d_ij)^2   (variance divisor M)
  I    = mean_{i<j} r_ij
  D_ab = ||z_a - z_b||^2 / (N(N-1)),  z_ij = d_ij / dbar_ij   ->   I = <D_ab>_{a,b} over all M^2 ordered pairs

All heavy loops are chunked over node pairs, so N ~ 10^4 works with M = 500
without materializing an (M, N(N-1)/2) array.

Inputs are plain numpy arrays:
  coords : (M, N, p) terminal configurations (float32 is fine; promoted to float64 per chunk)
  dG     : (N, N) shortest-path matrix, or (Q,) vector in np.triu_indices(N, 1) order
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------
# pair utilities
# ----------------------------------------------------------------------------

def _pair_index(N):
    return np.triu_indices(N, 1)


def _as_pair_vector(dG, N):
    dG = np.asarray(dG)
    if dG.ndim == 2:
        iu, ju = _pair_index(N)
        return dG[iu, ju]
    return dG


def _chunks(Q, size):
    for s in range(0, Q, size):
        yield s, min(s + size, Q)


def _pair_distances(coords, iu, ju):
    """(M, len(iu)) distances for the given node pairs, float64."""
    x = coords[:, iu, :].astype(np.float64) - coords[:, ju, :].astype(np.float64)
    return np.sqrt(np.einsum("mkp,mkp->mk", x, x))


def pair_ratios(coords, chunk=200_000):
    """r_ij for every pair i<j (divisor M). Returns (Q,) float64."""
    M, N, _ = coords.shape
    iu, ju = _pair_index(N)
    out = np.empty(iu.size)
    for s, e in _chunks(iu.size, chunk):
        d = _pair_distances(coords, iu[s:e], ju[s:e])
        mu = d.mean(0)
        out[s:e] = ((d - mu) ** 2).mean(0) / mu**2  # two-pass, as in the census
    return out


# ----------------------------------------------------------------------------
# A. distance-shell standardized contrast
# ----------------------------------------------------------------------------

def shell_edges_from_real(dG_real_vec, weighted, n_bins=20):
    """Shell definition fixed by the empirical graph and reused for every null.

    unweighted: integer hop shells 1, 2, ..., max
    weighted  : n_bins quantile bins of the empirical d^G (edges reused for nulls)
    """
    if not weighted:
        L = int(np.round(dG_real_vec.max()))
        return np.arange(0.5, L + 1.5, 1.0)
    q = np.quantile(dG_real_vec, np.linspace(0, 1, n_bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    return np.unique(q)


def shell_means(r, dG_vec, edges):
    """Per-shell mean of r and pair counts."""
    lab = np.digitize(dG_vec, edges) - 1
    nb = len(edges) - 1
    lab = np.clip(lab, 0, nb - 1)
    cnt = np.bincount(lab, minlength=nb).astype(float)
    sm = np.bincount(lab, weights=r, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sm / cnt
    return mean, cnt


def _pool_tail(counts_list, min_pairs):
    """Merge the largest shells downward until every ensemble has >= min_pairs.
    Returns an index map old_shell -> new_shell."""
    nb = len(counts_list[0])
    cmap = np.arange(nb)
    top = nb - 1
    while top > 0:
        ok = all(c[cmap == cmap[top]].sum() >= min_pairs for c in counts_list)
        if ok:
            break
        cmap[cmap == cmap[top]] = cmap[top - 1]
        top -= 1
    # also pool empty/small shells at the bottom upward (rare; e.g. weighted graphs)
    _, cmap = np.unique(cmap, return_inverse=True)
    return cmap


def _remap(mean, cnt, cmap):
    nb = cmap.max() + 1
    c = np.bincount(cmap, weights=cnt, minlength=nb)
    s = np.bincount(cmap, weights=np.nan_to_num(mean) * cnt, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / c, c


def shell_contrast(real_blocks, dG_real, nulls, weighted=False, n_bins=20,
                   min_pairs=5):
    """C_shell and the plain contrast with the census estimators.

    real_blocks : list of (M_b, N, p) arrays (ten disjoint blocks of 50 in the census)
    dG_real     : (N, N) or pair vector of the empirical graph
    nulls       : list of (coords (M, N', p), dG_null) for R realizations, M = 50
                  (N' may differ from N for ER-derived giant components)

    Returns dict with
      C_plain     : mean_b I_real / mean_r I_null          (= census C)
      C_shell     : sum_l w_l I_l^real / sum_l w_l I_l^null, w_l = real pair fraction
      C_shell_nw  : same with null pair fractions (sensitivity)
      per_shell   : table (edges, w_real, I_real_l, I_null_l, ratio_l)
    """
    N = real_blocks[0].shape[1]
    dGr = _as_pair_vector(dG_real, N)
    edges = shell_edges_from_real(dGr, weighted, n_bins)

    # real: shell means per block, then average over blocks
    rb = [shell_means(pair_ratios(b), dGr, edges) for b in real_blocks]
    I_real_plain = np.mean([pair_ratios(b).mean() for b in real_blocks])
    cnt_real = rb[0][1]

    nl = []
    I_null_plain = []
    for c, dGn in nulls:
        r = pair_ratios(c)
        I_null_plain.append(r.mean())
        nl.append(shell_means(r, _as_pair_vector(dGn, c.shape[1]), edges))

    cmap = _pool_tail([cnt_real] + [x[1] for x in nl], min_pairs)
    real_m = np.nanmean([_remap(m, cnt_real, cmap)[0] for m, _ in rb], axis=0)
    w_real = np.bincount(cmap, weights=cnt_real)
    null_pairs = [_remap(m, c, cmap) for m, c in nl]
    null_m = np.nanmean([m for m, _ in null_pairs], axis=0)
    w_null = np.mean([c / c.sum() for _, c in null_pairs], axis=0)
    w = w_real / w_real.sum()

    ok = np.isfinite(real_m) & np.isfinite(null_m)
    C_shell = np.sum(w[ok] * real_m[ok]) / np.sum(w[ok] * null_m[ok])
    C_shell_nw = np.sum(w_null[ok] * real_m[ok]) / np.sum(w_null[ok] * null_m[ok])
    return dict(
        C_plain=I_real_plain / np.mean(I_null_plain),
        C_shell=C_shell,
        C_shell_nw=C_shell_nw,
        coverage=w[ok].sum(),  # fraction of real pairs in shells shared with the nulls
        per_shell=dict(w_real=w, w_null=w_null, I_real=real_m, I_null=null_m,
                       ratio=real_m / null_m),
    )


# ----------------------------------------------------------------------------
# B. cross-network frustration meta-regression
# ----------------------------------------------------------------------------

def frustration_meta_regression(logC, log_frus_ratio, n_boot=10_000, seed=0):
    """Regress ln C on ln(F*_real/F*_null) across networks.

    The intercept is the contrast predicted at equal frustration (ratio = 1).
    Bootstrap over networks for its CI. Networks are not independent (shared
    sources/categories); report as descriptive, and repeat leave-one-category-out.
    """
    y = np.asarray(logC, float)
    x = np.asarray(log_frus_ratio, float)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(seed)
    bs = np.empty((n_boot, 2))
    n = len(y)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        bs[k] = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
    lo, hi = np.percentile(bs[:, 0], [2.5, 97.5])
    return dict(intercept=beta[0], slope=beta[1], C_at_equal_frustration=np.exp(beta[0]),
                C_CI95=(np.exp(lo), np.exp(hi)))


# ----------------------------------------------------------------------------
# C. replica-distance distribution and geometric state count
# ----------------------------------------------------------------------------

def replica_gram(coords, n_pairs=None, chunk=100_000, seed=0):
    """Gram matrix G_ab = sum_k z_a,k z_b,k over node pairs k (all pairs or a sample).

    D_ab = (G_aa + G_bb - 2 G_ab) / K  with K the number of pairs used.
    Exact over all pairs when n_pairs is None.
    """
    M, N, _ = coords.shape
    iu, ju = _pair_index(N)
    if n_pairs is not None and n_pairs < iu.size:
        sel = np.random.default_rng(seed).choice(iu.size, n_pairs, replace=False)
        iu, ju = iu[sel], ju[sel]
    G = np.zeros((M, M))
    for s, e in _chunks(iu.size, chunk):
        d = _pair_distances(coords, iu[s:e], ju[s:e])
        z = d / d.mean(0)
        G += z @ z.T
    return G, iu.size


def replica_distances(coords, n_pairs=None, **kw):
    """All D_ab for a<b, and I recomputed from them (consistency check)."""
    G, K = replica_gram(coords, n_pairs, **kw)
    g = np.diag(G)
    D = (g[:, None] + g[None, :] - 2 * G) / K
    D = np.maximum(D, 0.0)  # roundoff
    M = D.shape[0]
    a, b = np.triu_indices(M, 1)
    Dab = D[a, b]
    I_from_D = D.sum() / M**2  # equals plug-in I (divisor M)
    # NB: K counts unordered pairs; N(N-1) in the paper counts ordered ones -> factor 2
    return Dab / 2.0, I_from_D / 2.0


def geometric_states(Dab, M, delta):
    """Coincidence statistics at threshold delta (same labeled geometry if D_ab < delta).

    pi_hat : fraction of unordered terminal pairs that coincide  (estimates sum_k P_k^2)
    n_eff  : 1/pi_hat  (Hill number of order two of the geometric states)
    If no pair coincides, n_eff_lower ~ C(M,2)/3 (rule of three on the pair
    coincidence probability; heuristic because pairs share terminals).
    """
    npairs = M * (M - 1) // 2
    hits = int(np.sum(Dab < delta))
    if hits == 0:
        return dict(pi_hat=0.0, n_eff=np.inf, n_eff_lower=npairs / 3.0, hits=0)
    pi = hits / npairs
    return dict(pi_hat=pi, n_eff=1.0 / pi, n_eff_lower=None, hits=hits)


def suggest_delta(Dab, floor=1e-12):
    """Threshold in the gap of log10 D_ab between the numerical floor and real separations.
    Returns the geometric midpoint of the widest empty gap above `floor` (or floor)."""
    x = np.sort(np.log10(Dab[Dab > 0]))
    if x.size < 2:
        return floor
    gaps = np.diff(x)
    k = np.argmax(gaps)
    lo, hi = x[k], x[k + 1]
    if hi - lo < 2 or 10**hi < floor:  # no clear gap (< 2 decades)
        return floor
    return 10 ** (0.5 * (lo + hi))


# ----------------------------------------------------------------------------
# D. distance of a null realization from the empirical graph
# ----------------------------------------------------------------------------

def edge_jaccard(edges_a, edges_b):
    """Jaccard index of two undirected simple edge sets on the SAME node labels.
    Meaningful for degree / clustering / SBM / DC-SBM nulls (chains started from
    the empirical graph), not for the ER-derived null (labels unrelated)."""
    A = {tuple(sorted(e)) for e in edges_a}
    B = {tuple(sorted(e)) for e in edges_b}
    return len(A & B) / len(A | B)
