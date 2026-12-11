"""analyze.py -- terminal covariance PCs vs Hessian soft modes, block-rigid content, matched-d^G scatter (2026-11-27).
usage: python3 analyze.py <p>   (reads terminals_<net>_p<p>.npz, writes res_p<p>.json)"""
import sys, os
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '4'
import json, numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
H = os.path.dirname(os.path.abspath(__file__))
NETS = ['sbm_strong', 'sbm_mod', 'er']
TAU = 1e-3          # Procrustes rms distance (hop units) below which two terminals are the same minimum


def align(A, B):
    """rotate/reflect centered B onto centered A; return aligned B and rms distance"""
    U, _, Vt = np.linalg.svd(B.T @ A); Br = B @ (U @ Vt)
    return Br, np.sqrt(((A - Br) ** 2).sum() / len(A))


def hessian(X, D):
    n, p = X.shape; U = X[:, None, :] - X[None, :, :]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1.0)
    W = 1 - D / R; T = D / R ** 3; np.fill_diagonal(W, 0); np.fill_diagonal(T, 0)
    Kb = 2 * (W[:, :, None, None] * np.eye(p) + T[:, :, None, None] * U[:, :, :, None] * U[:, :, None, :])
    Hm = -Kb; idx = np.arange(n); Hm[idx, idx] = Kb.sum(1)
    return Hm.transpose(0, 2, 1, 3).reshape(n * p, n * p)


def rigid_basis(X, nodes=None):
    """orthonormal translations + infinitesimal rotations of the node subset (whole graph if None)"""
    n, p = X.shape; nodes = np.arange(n) if nodes is None else nodes; c = X[nodes].mean(0); V = []
    for a in range(p):
        v = np.zeros((n, p)); v[nodes, a] = 1; V.append(v.ravel())
    for a in range(p):
        for b in range(a + 1, p):
            v = np.zeros((n, p)); v[nodes, a] = -(X[nodes, b] - c[b]); v[nodes, b] = X[nodes, a] - c[a]; V.append(v.ravel())
    return np.linalg.qr(np.array(V).T)[0]


def block_rigid_basis(X, lab, G):
    """span of per-block rigid motions with the global rigid span projected out"""
    V = np.hstack([rigid_basis(X, np.where(lab == b)[0]) for b in np.unique(lab)])
    V = V - G @ (G.T @ V); Q, s, _ = np.linalg.svd(V, full_matrices=False)
    return Q[:, s > 1e-8 * s.max()]


def frac(P, v):
    return float(((P.T @ v) ** 2).sum() / (v @ v))


def block_procrustes(A, B, lab):
    """A: ref (centered), B: terminal aligned to A. Each block of B is rotated/reflected/translated onto A's block.
    Returns rigid fraction 1 - sum_b resid_b / ||A-B||^2 and the number of blocks that needed a reflection."""
    tot = ((A - B) ** 2).sum(); res = 0.0; flips = 0
    for b in np.unique(lab):
        m = lab == b; a = A[m] - A[m].mean(0); c = B[m] - B[m].mean(0)
        U, _, Vt = np.linalg.svd(c.T @ a); R = U @ Vt; res += ((a - c @ R) ** 2).sum(); flips += int(np.linalg.det(R) < 0)
    return float(1 - res / tot), flips


def participation(v, n, p):
    a = (v.reshape(n, p) ** 2).sum(1); return float(a.sum() ** 2 / (a ** 2).sum() / n)


def run(net, p, seed):
    z = np.load(os.path.join(H, f'terminals_{net}_p{p}_s{seed}_pol.npz')); X, F, D, lab = z['X'], z['F'], z['D'], z['lab']
    ok = z['gmax'] < 1e-6; n_drop = int((~ok).sum()); X, F = X[ok], F[ok]
    M, n, _ = X.shape; r0 = p + p * (p - 1) // 2; dof = n * p - r0
    # --- basins
    Dm = np.zeros((M, M))
    for a in range(M):
        for b in range(a + 1, M):
            Dm[a, b] = Dm[b, a] = align(X[a], X[b])[1]
    pd_ = squareform(Dm, checks=False)
    basin = fcluster(linkage(pd_, 'single'), TAU, 'distance')
    reps = [np.where(basin == b)[0][np.argmin(F[basin == b])] for b in np.unique(basin)]
    occ = np.array([np.sum(basin == basin[r]) for r in reps])
    small = pd_[pd_ < TAU]; large = pd_[pd_ >= TAU]
    ref = int(np.argmin(F)); Xr = X[ref]
    lab_rnd = np.random.default_rng(7).permutation(lab)
    deg = (D == 1).sum(1)
    # --- Hessian at ref
    Hr = hessian(Xr, D); lam, V = np.linalg.eigh(Hr)
    Gr = rigid_basis(Xr); Br = block_rigid_basis(Xr, lab, Gr)
    soft = V[:, r0:]; lam_s = lam[r0:]
    # --- displacements of every terminal, aligned to ref, global rigid part removed
    Dl = np.array([(align(Xr, X[m])[0] - Xr).ravel() for m in range(M)])
    Dl = Dl - (Dl @ Gr) @ Gr.T
    dist = np.sqrt((Dl ** 2).sum(1) / n)
    Dc = Dl - Dl.mean(0); _, sv, PCt = np.linalg.svd(Dc, full_matrices=False); evr = sv ** 2 / (sv ** 2).sum()
    ns = [1, 2, 5, 10, 20, 50, 100]
    cum = {k: [float(((soft[:, :nn].T @ PCt[k]) ** 2).sum()) for nn in ns] for k in range(3)}
    top5 = [float(((soft[:, :nn].T @ PCt[:5].T) ** 2).sum() / 5) for nn in ns]
    # --- per basin representative: softness of the jump seen from both ends
    lam_mean = float(lam_s.mean()); rows = []
    for r in reps:
        if r == ref: continue
        d = Dl[r]
        Xa = align(Xr, X[r])[0]; bp, fl = block_procrustes(Xr, Xa, lab); bp0, fl0 = block_procrustes(Xr, Xa, lab_rnd)
        Hb = hessian(X[r], D); lb, Vb = np.linalg.eigh(Hb)
        Gb = rigid_basis(X[r]); db = (align(X[r], Xr)[0] - X[r]).ravel(); db = db - Gb @ (Gb.T @ db)
        rows.append(dict(i=int(r), occ=int(np.sum(basin == basin[r])), dF=float(F[r] - F[ref]), dist=float(dist[r]),
                         q10_ref=frac(soft[:, :10], d), q10_own=frac(Vb[:, r0:r0 + 10], db),
                         kappa_ref=float(d @ Hr @ d / (d @ d) / lam_mean), kappa_own=float(db @ Hb @ db / (db @ db) / lb[r0:].mean()),
                         br_ref=frac(Br, d), bp=bp, flips=fl, bp_rnd=bp0, lam1_own=float(lb[r0]), lam_neg=int((lb[:r0] < -1e-6 * lb.max()).sum() + (lb[r0:] < 0).sum())))
    # --- block-rigid content of soft modes and PCs
    br_modes = [frac(Br, soft[:, l]) for l in range(20)]
    br_pcs = [frac(Br, PCt[k]) for k in range(5)]
    Br0 = block_rigid_basis(Xr, lab_rnd, Gr); br_pcs_rnd = [frac(Br0, PCt[k]) for k in range(5)]
    pr_modes = [participation(soft[:, l], n, p) for l in range(10)]
    deg_top = [int(deg[np.argmax((soft[:, l].reshape(n, p) ** 2).sum(1))]) for l in range(10)]
    # --- matched-d^G per-pair scatter (rotation invariant)
    iu = np.triu_indices(n, 1); Rm = np.sqrt(((X[:, :, None, :] - X[:, None, :, :]) ** 2).sum(-1))[:, iu[0], iu[1]]
    s_rel = Rm.std(0, ddof=1) / D[iu]; same = lab[iu[0]] == lab[iu[1]]
    match = {}
    for g in range(1, int(D.max()) + 1):
        a, b = (D[iu] == g) & same, (D[iu] == g) & ~same
        if a.sum() >= 5 and b.sum() >= 5:
            match[g] = dict(n_intra=int(a.sum()), n_inter=int(b.sum()), med_intra=float(np.median(s_rel[a])), med_inter=float(np.median(s_rel[b])))
    return dict(net=net, p=p, seed=seed, M=M, n_drop=n_drop, n_basins=len(reps), occ_top=sorted(occ.tolist(), reverse=True)[:8],
                F_ref=float(F[ref]), gap_small_max=float(small.max()) if small.size else None, gap_large_min=float(large.min()) if large.size else None,
                lam_rigid_absmax=float(np.abs(lam[:r0]).max()), lam_soft=lam_s[:10].tolist(), lam_mean=lam_mean,
                dim_br=int(Br.shape[1]), dof=dof, br_random=Br.shape[1] / dof, br_modes=br_modes, br_pcs=br_pcs, br_pcs_rnd=br_pcs_rnd, pr_modes=pr_modes, deg_top=deg_top, deg_med=float(np.median(deg)), evr=evr[:5].tolist(),
                ns=ns, cum_pc=cum, cum_top5=top5, rand=[nn / dof for nn in ns], basins=rows, match_dG=match,
                s_intra_all=float(np.median(s_rel[same])), s_inter_all=float(np.median(s_rel[~same])))


if __name__ == '__main__':
    p = int(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1127
    res = {net: run(net, p, seed) for net in NETS}
    json.dump(res, open(os.path.join(H, f'res_p{p}_s{seed}.json'), 'w'), indent=1)
    if len(sys.argv) > 3: sys.exit()
    for net, r in res.items():
        b = r['basins']
        print(f"\n== {net} p={p}: basins {r['n_basins']} occ {r['occ_top']}  gap {r['gap_small_max']} | {r['gap_large_min']:.3g}")
        print(f"  rigid |lam| {r['lam_rigid_absmax']:.2e}  soft lam {np.round(r['lam_soft'][:5], 3)}  mean {r['lam_mean']:.2f}")
        print(f"  block-rigid dim {r['dim_br']}/{r['dof']} random {r['br_random']:.3f}; modes1-10 {np.round(r['br_modes'][:10], 2)}")
        print(f"  PC evr {np.round(r['evr'], 3)}  PC br {np.round(r['br_pcs'], 2)}  (random partition {np.round(r['br_pcs_rnd'], 2)})")
        print(f"  soft modes PR {np.round(r['pr_modes'], 3)}  deg of max node {r['deg_top']} (median deg {r['deg_med']})")
        print(f"  cum overlap PC1 {np.round(r['cum_pc'][0], 3)}  top5 {np.round(r['cum_top5'], 3)}  rand {np.round(r['rand'], 3)}")
        if b:
            q = np.array([[x['q10_ref'], x['q10_own'], x['kappa_ref'], x['kappa_own'], x['br_ref'], x['dist']] for x in b])
            bp = np.array([[x['bp'], x['bp_rnd'], x['flips'], x['dist']] for x in b]); big = bp[:, 3] >= np.median(bp[:, 3])
            print(f"  block-Procrustes rigid fraction med {np.median(bp[:, 0]):.2f} (random partition {np.median(bp[:, 1]):.2f}); far half {np.median(bp[big, 0]):.2f} near half {np.median(bp[~big, 0]):.2f}; basins with a block flip {int((bp[:, 2] > 0).sum())}/{len(bp)}")
            print(f"  basins: q10 ref/own med {np.median(q[:, 0]):.3f}/{np.median(q[:, 1]):.3f} (rand {10 / r['dof']:.3f})  kappa ref/own med {np.median(q[:, 2]):.3f}/{np.median(q[:, 3]):.3f}  br med {np.median(q[:, 4]):.2f}  dist med {np.median(q[:, 5]):.3f}  neg-eig reps {sum(x['lam_neg'] > 0 for x in b)}")
        print('  matched dG (intra vs inter median s_rel):', {g: (v['n_intra'], v['n_inter'], round(v['med_intra'], 4), round(v['med_inter'], 4)) for g, v in r['match_dG'].items()},
              ' all', round(r['s_intra_all'], 4), round(r['s_inter_all'], 4))
