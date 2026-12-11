"""toy2.py -- two-block toy for Type C+alpha (2026-11-27).
Two blocks of n_b=50 nodes with internal structure S in {er, path, tree, lattice}, joined by m_out random inter-block edges.
Raw all-pair stress on hop distances, M restarts (SMACOF -> L-BFGS -> Newton polish). At the lowest-F terminal we read
local curvature (full Hessian, Hessian without the prestress term, RTB inter-block stiffness, Schur complements);
across terminals we read the census per-pair NEI = var_m(r_ij)/mean_m(r_ij)^2 for intra and inter pairs.
usage: python3 toy2.py <struct> <m_out> <seed> <p>   -> res/<struct>_m<m_out>_s<seed>_p<p>.json"""
import sys, os
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import json, numpy as np, networkx as nx
from multiprocessing import Pool
from scipy.sparse.csgraph import shortest_path
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
RIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'NEI-typeC-rigid-2026-11-27'); sys.path.insert(0, RIG)
from run_terminals import one, stress_grad
from polish import newton
from analyze import align, hessian, rigid_basis, block_rigid_basis, block_procrustes
H = os.path.dirname(os.path.abspath(__file__)); NB, M, TAU = 50, 100, 1e-3

def block(struct, rng):
    if struct == 'er':
        while True:
            g = nx.gnm_random_graph(NB, 150, seed=int(rng.integers(1 << 31)))
            if nx.is_connected(g): return g
    if struct == 'path': return nx.path_graph(NB)
    if struct == 'tree':
        return nx.from_prufer_sequence(rng.integers(0, NB, NB - 2).tolist())
    if struct == 'lattice': return nx.convert_node_labels_to_integers(nx.grid_2d_graph(5, 10))

def graph(struct, m_out, seed):
    rng = np.random.default_rng([seed, m_out, {'er': 1, 'path': 2, 'tree': 3, 'lattice': 4}[struct]])
    G = nx.disjoint_union(block(struct, rng), block(struct, rng))
    pairs = [(i, NB + j) for i in range(NB) for j in range(NB)]
    for k in rng.choice(len(pairs), m_out, replace=False): G.add_edge(*pairs[k])
    return G, np.repeat([0, 1], NB)

def hessian_noPS(X, D):
    """per-pair block 2 u u^T only: all-pair spring network without the (1 - d/r)(I - u u^T) prestress term"""
    n, p = X.shape; U = X[:, None, :] - X[None, :, :]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1.0)
    Uh = U / R[:, :, None]; Kb = 2 * Uh[:, :, :, None] * Uh[:, :, None, :]; Kb[np.arange(n), np.arange(n)] = 0
    Hm = -Kb; idx = np.arange(n); Hm[idx, idx] = Kb.sum(1)
    return Hm.transpose(0, 2, 1, 3).reshape(n * p, n * p)

def null_complement(Q, dim):
    """orthonormal basis of the complement of span(Q) in R^dim"""
    P = np.eye(dim) - Q @ Q.T; w, V = np.linalg.eigh(P); return V[:, w > 0.5]

def curvature(Hm, X, lab):
    n, p = X.shape; r0 = p + p * (p - 1) // 2; G = rigid_basis(X)
    lam = np.linalg.eigh(Hm)[0][r0:]
    Br = block_rigid_basis(X, lab, G)                     # relative block-rigid motions (r0 dims for 2 blocks)
    Krtb = np.linalg.eigvalsh(Br.T @ Hm @ Br)
    E = null_complement(np.hstack([G, Br]), n * p)        # internal deformations
    Hcc, Hce, Hee = Br.T @ Hm @ Br, Br.T @ Hm @ E, E.T @ Hm @ E
    Keff = np.linalg.eigvalsh(Hcc - Hce @ np.linalg.solve(Hee, Hce.T))
    blk = []
    for b in (0, 1):                                      # Schur complement onto block b (other block relaxes)
        ib = np.where(np.repeat(lab == b, p))[0]; io = np.where(np.repeat(lab != b, p))[0]
        S = Hm[np.ix_(ib, ib)] - Hm[np.ix_(ib, io)] @ np.linalg.solve(Hm[np.ix_(io, io)], Hm[np.ix_(io, ib)])
        Hb = Hm[np.ix_(ib, ib)]                           # bare block (other block frozen)
        s = np.linalg.eigvalsh(S)[r0:]; h = np.linalg.eigvalsh(Hb)
        blk.append(dict(schur_min=float(s[0]), schur_gmean=float(np.exp(np.log(s).mean())), bare_min=float(h[0]), bare_gmean=float(np.exp(np.log(h).mean()))))
    return dict(lam1=float(lam[0]), lam_gmean=float(np.exp(np.log(np.clip(lam, 1e-12, None)).mean())), lam_mean=float(lam.mean()),
                rtb=Krtb.tolist(), keff=Keff.tolist(), soften=float(Keff.min() / Krtb.min()), rtb_over_lam1=float(Krtb.min() / lam[0]),
                block=blk, n_neg=int((np.linalg.eigvalsh(Hm) < -1e-8 * lam.max()).sum()))

def bisect(Xd, iu, n):
    """Potestio-style: spectral bisection on affinity exp(-x/median x) of a pairwise fluctuation matrix"""
    A = np.zeros((n, n)); A[iu] = Xd; A = A + A.T; med = np.median(Xd)
    W = np.exp(-A / med); np.fill_diagonal(W, 0); d = W.sum(1); L = np.eye(n) - W / np.sqrt(d[:, None] * d[None, :])
    v = np.linalg.eigh(L)[1][:, 1] / np.sqrt(d); return (v > np.median(v)).astype(int)

def run(struct, m_out, seed, p):
    G, lab = graph(struct, m_out, seed); n = 2 * NB
    D = shortest_path(nx.to_numpy_array(G), unweighted=True, directed=False)
    with Pool(8) as pool:
        out = pool.map(one, [(D, p, 20_000 + s) for s in range(M)])
        pol = pool.starmap(newton, [(o[0], D) for o in out])
    X = np.stack([o[0] for o in pol]); F = np.array([o[1] for o in pol]); gm = np.array([o[2] for o in pol])
    ok = gm < 1e-6; X, F = X[ok], F[ok]; Mk = len(X)
    Dm = np.zeros((Mk, Mk))
    for a in range(Mk):
        for b in range(a + 1, Mk): Dm[a, b] = Dm[b, a] = align(X[a], X[b])[1]
    pdv = squareform(Dm, checks=False); basin = fcluster(linkage(pdv, 'single'), TAU, 'distance')
    ref = int(np.argmin(F)); Xr = X[ref]; reps = [np.where(basin == b)[0][np.argmin(F[basin == b])] for b in np.unique(basin)]
    lab_rnd = np.random.default_rng(seed + 7).permutation(lab)
    bp = []
    for r in reps:
        if r == ref: continue
        Xa, dist = align(Xr, X[r]); bp.append((dist, block_procrustes(Xr, Xa, lab)[0], block_procrustes(Xr, Xa, lab_rnd)[0]))
    bp = np.array(bp) if bp else np.zeros((0, 3))
    far = bp[:, 0] >= np.median(bp[:, 0]) if len(bp) else np.zeros(0, bool)
    # census per-pair NEI over all converged terminals
    iu = np.triu_indices(n, 1); Rm = np.sqrt(((X[:, :, None, :] - X[:, None, :, :]) ** 2).sum(-1))[:, iu[0], iu[1]]
    nei = Rm.var(0) / Rm.mean(0) ** 2; same = lab[iu[0]] == lab[iu[1]]; dg = D[iu]
    match = {}
    for g in range(1, int(dg.max()) + 1):
        a, b = (dg == g) & same, (dg == g) & ~same
        if a.sum() >= 10 and b.sum() >= 10: match[g] = [float(np.median(nei[a])), float(np.median(nei[b])), int(a.sum()), int(b.sum())]
    nei_blk = [float(np.median(nei[same & (lab[iu[0]] == b)])) for b in (0, 1)]
    # curvature at ref: full and without prestress
    cur = curvature(hessian(Xr, D), Xr, lab); cur0 = curvature(hessian_noPS(Xr, D), Xr, lab)
    # Potestio-style recovery from (i) Hessian fluctuations <dr_ij^2>/r_ij^2, (ii) terminal NEI
    Hm = hessian(Xr, D); r0 = p + p * (p - 1) // 2; w, V = np.linalg.eigh(Hm); C = (V[:, r0:] / w[r0:]) @ V[:, r0:].T
    U = Xr[:, None, :] - Xr[None, :, :]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1); Uh = U / R[:, :, None]
    C4 = C.reshape(n, p, n, p); ii, jj = iu
    e = Uh[ii, jj]; cii = C4[ii, :, ii, :]; cjj = C4[jj, :, jj, :]; cij = C4[ii, :, jj, :]
    fl = np.einsum('ka,kab,kb->k', e, cii + cjj - cij - cij.transpose(0, 2, 1), e) / R[iu] ** 2
    fl_abs = fl * R[iu] ** 2; var_abs = Rm.var(0)
    ari_h = adjusted_rand_score(lab, bisect(fl, iu, n)); ari_t = adjusted_rand_score(lab, bisect(nei, iu, n))
    ari_h_abs = adjusted_rand_score(lab, bisect(fl_abs, iu, n)); ari_t_abs = adjusted_rand_score(lab, bisect(var_abs, iu, n))
    hfl = [float(np.median(fl[same])), float(np.median(fl[~same]))]
    ari_rnd = adjusted_rand_score(lab, lab_rnd)
    return dict(struct=struct, m_out=m_out, seed=seed, p=p, M=Mk, n_drop=int((~ok).sum()), E=G.number_of_edges(), diam=int(D.max()),
                n_basins=int(len(reps)), F_ref=float(F[ref]), occ_ref=int((basin == basin[ref]).sum()),
                bp_far=float(np.median(bp[far, 1])) if far.any() else None, bp_far_rnd=float(np.median(bp[far, 2])) if far.any() else None,
                dist_med=float(np.median(bp[:, 0])) if len(bp) else 0.0,
                nei_mean=float(nei.mean()), nei_intra=float(np.median(nei[same])), nei_inter=float(np.median(nei[~same])),
                nei_intra_mean=float(nei[same].mean()), nei_inter_mean=float(nei[~same].mean()), nei_blk=nei_blk, match_dG=match,
                cur=cur, cur_noPS=cur0, ari_hess=float(ari_h), ari_term=float(ari_t), ari_hess_abs=float(ari_h_abs), ari_term_abs=float(ari_t_abs), hfl_intra_inter=hfl,
                var_intra=float(np.median(var_abs[same])), var_inter=float(np.median(var_abs[~same])), ari_rnd=float(ari_rnd))

if __name__ == '__main__':
    s, m, sd, p = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(os.path.join(H, 'res'), exist_ok=True)
    r = run(s, m, sd, p); json.dump(r, open(os.path.join(H, 'res', f'{s}_m{m}_s{sd}_p{p}.json'), 'w'), indent=1)
    c = r['cur']; print(s, m, sd, p, 'basins', r['n_basins'], 'NEI intra/inter', round(r['nei_intra'], 4), round(r['nei_inter'], 4),
          'rtb/lam1', round(c['rtb_over_lam1'], 2), 'soften', round(c['soften'], 3), 'schur_g', [round(b['schur_gmean'], 2) for b in c['block']],
          'ARI h/t rel', round(r['ari_hess'], 2), round(r['ari_term'], 2), 'abs', round(r['ari_hess_abs'], 2), round(r['ari_term_abs'], 2), 'bp', r['bp_far'], flush=True)
