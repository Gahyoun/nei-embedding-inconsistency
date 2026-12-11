"""wbridge.py -- one bridge, fixed hop-distance matrix D; inter-block stress terms weighted by w in [0, 1] (2026-11-27).
F_w = sum_{i<j} W_ij (r_ij - D_ij)^2, W_ij = 1 (same block) or w (different blocks). With a single bridge D restricted to a block
equals the block's own APSP, so the intra distance targets do not depend on w. w = 0: each block is solved alone.
Pipeline as in the census: weighted Guttman SMACOF (V^+ B(X) X) -> L-BFGS -> Newton polish (rigid modes pinned).
Reads: intra NEI (census var/mean^2), per-block shape basins (block-only Procrustes) and arrival occupancy,
block-internal curvature at the lowest-F terminal, and deformation of the best block shape relative to w = 0.
usage: python3 wbridge.py <struct> <seed> <p>   -> resw/<struct>_s<seed>_p<p>.json"""
import sys, os
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import json, numpy as np, networkx as nx
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from toy2 import graph, NB
from analyze import align, rigid_basis
H = os.path.dirname(os.path.abspath(__file__)); M, TAU = 100, 1e-3; WS = [0.0, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0]

def fg(x, D, Wt, p):
    X = x.reshape(-1, p); U = X[:, None, :] - X[None, :, :]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1.0)
    C = Wt * (1 - D / R); np.fill_diagonal(C, 0.0)
    return 0.5 * (Wt * (R - D) ** 2).sum(), (2 * (C[:, :, None] * U).sum(1)).ravel()

def hess(X, D, Wt):
    n, p = X.shape; U = X[:, None, :] - X[None, :, :]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1.0)
    A = Wt * (1 - D / R); T = Wt * D / R ** 3; np.fill_diagonal(A, 0); np.fill_diagonal(T, 0)
    Kb = 2 * (A[:, :, None, None] * np.eye(p) + T[:, :, None, None] * U[:, :, :, None] * U[:, :, None, :])
    Hm = -Kb; idx = np.arange(n); Hm[idx, idx] = Kb.sum(1); return Hm.transpose(0, 2, 1, 3).reshape(n * p, n * p)

def solve(args):
    D, Wt, p, seed = args; n = len(D); rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) * D.mean()
    V = -Wt.copy(); np.fill_diagonal(V, 0); V[np.diag_indices(n)] = -V.sum(1); Vp = np.linalg.pinv(V)
    for it in range(5000):
        U = X[:, None, :] - X[None, :, :]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1.0)
        B = -Wt * D / R; np.fill_diagonal(B, 0.0); B[np.diag_indices(n)] = -B.sum(1)
        Xn = Vp @ (B @ X)
        if np.abs(Xn - X).max() < 1e-9 * D.max(): X = Xn; break
        X = Xn
    r = minimize(fg, X.ravel(), args=(D, Wt, p), jac=True, method='L-BFGS-B', options=dict(maxiter=20000, gtol=1e-11, ftol=1e-15, maxcor=30))
    X = r.x.reshape(n, p); X -= X.mean(0); F, g = fg(X.ravel(), D, Wt, p)
    for _ in range(40):                                   # Newton polish, global rigid modes pinned
        if np.abs(g).max() < 1e-9: break
        Hm = hess(X, D, Wt); G = rigid_basis(X); s = np.abs(np.diag(Hm)).mean()
        dx = np.linalg.solve(Hm + s * G @ G.T, -g); t = 1.0
        while t > 1e-6:
            Xn = X + t * dx.reshape(n, p); Fn, gn = fg(Xn.ravel(), D, Wt, p)
            if Fn <= F + 1e-9 * abs(F): break
            t /= 2
        else: break
        X, F, g = Xn - Xn.mean(0), Fn, gn
    return X, F, np.abs(g).max()

def basins(Xs, F):
    Mk = len(Xs); Dm = np.zeros((Mk, Mk))
    for a in range(Mk):
        for b in range(a + 1, Mk): Dm[a, b] = Dm[b, a] = align(Xs[a] - Xs[a].mean(0), Xs[b] - Xs[b].mean(0))[1]
    lb = fcluster(linkage(squareform(Dm, checks=False), 'single'), TAU, 'distance'); occ = np.bincount(lb)[1:]; occ = occ[occ > 0]
    q = occ / occ.sum(); return lb, len(occ), float(-(q * np.log(q)).sum()), int(occ.max())

def run(struct, seed, p):
    G, lab = graph(struct, 1, seed); n = 2 * NB; D = shortest_path(nx.to_numpy_array(G), unweighted=True, directed=False)
    same = lab[:, None] == lab[None, :]; blocks = [np.where(lab == b)[0] for b in (0, 1)]
    for b in blocks:   # single bridge: intra targets equal the block's own APSP
        Gb = G.subgraph(b); Db = shortest_path(nx.to_numpy_array(Gb, nodelist=list(b)), unweighted=True, directed=False)
        assert np.array_equal(Db, D[np.ix_(b, b)])
    res = dict(struct=struct, seed=seed, p=p, w={}); best0 = None
    with Pool(8) as pool:
        for w in WS:
            if w == 0:   # each block alone, same pipeline on its own distance matrix
                Xb = []
                for k, b in enumerate(blocks):
                    Db = D[np.ix_(b, b)]; out = pool.map(solve, [(Db, np.ones_like(Db), p, 30_000 + 1000 * k + s) for s in range(M)])
                    Xb.append(out)
                ok = np.array([o0[2] < 1e-6 and o1[2] < 1e-6 for o0, o1 in zip(*Xb)])
                X = np.zeros((M, n, p)); Fb = np.zeros((M, 2))
                for m in range(M):
                    for k, b in enumerate(blocks): X[m, b] = Xb[k][m][0] + 10 * k * D.max(); Fb[m, k] = Xb[k][m][1]
                Fall = Fb.sum(1)
            else:
                Wt = np.where(same, 1.0, w); np.fill_diagonal(Wt, 0)
                out = pool.map(solve, [(D, Wt, p, 40_000 + s) for s in range(M)])
                ok = np.array([o[2] < 1e-6 for o in out]); X = np.stack([o[0] for o in out]); Fall = np.array([o[1] for o in out])
                Fb = None
            X = X[ok]; Fk = Fall[ok]; Mk = len(X); row = dict(M=Mk, n_drop=int((~ok).sum()))
            blk = []
            for k, b in enumerate(blocks):
                iu = np.triu_indices(NB, 1); Xs = X[:, b]
                Rm = np.sqrt(((Xs[:, :, None, :] - Xs[:, None, :, :]) ** 2).sum(-1))[:, iu[0], iu[1]]; nei = Rm.var(0) / Rm.mean(0) ** 2
                Db = D[np.ix_(b, b)]; Fin = 0.5 * ((Rm - Db[iu]) ** 2).sum(1) * 2 / 2   # intra-block stress of each terminal
                lb, nb, ent, top = basins(Xs, Fin)
                i0 = int(np.argmin(Fin)); Xbest = Xs[i0] - Xs[i0].mean(0)
                # block-internal curvature at the global-lowest terminal: intra-only Hessian of block b (outside frozen) and its Schur complement
                ref = int(np.argmin(Fk)); Wt1 = np.where(same, 1.0, w); np.fill_diagonal(Wt1, 0)
                if w == 0: Hm = hess(X[ref][b], Db, np.ones_like(Db) - np.eye(NB)); S = Hm
                else:
                    Hm_full = hess(X[ref], D, Wt1); ib = np.where(np.repeat(lab == k, p))[0]; io = np.where(np.repeat(lab != k, p))[0]
                    S = Hm_full[np.ix_(ib, ib)] - Hm_full[np.ix_(ib, io)] @ np.linalg.solve(Hm_full[np.ix_(io, io)], Hm_full[np.ix_(io, ib)])
                    Hm = hess(X[ref][b], Db, np.ones_like(Db) - np.eye(NB))     # intra-only terms at the coupled shape
                r0 = p + p * (p - 1) // 2; ev = np.linalg.eigvalsh(S)[r0:]; eh = np.linalg.eigvalsh(Hm)[r0:]
                blk.append(dict(nei_med=float(np.median(nei)), nei_mean=float(nei.mean()), n_shape=nb, occ_entropy=ent, occ_top=top,
                                Fin_min=float(Fin.min()), Fin_med=float(np.median(Fin)),
                                schur_gmean=float(np.exp(np.log(np.clip(ev, 1e-12, None)).mean())), schur_min=float(ev[0]),
                                intra_gmean=float(np.exp(np.log(np.clip(eh, 1e-12, None)).mean())), intra_min=float(eh[0]), Xbest=Xbest))
            if w == 0: best0 = [bb['Xbest'] for bb in blk]
            for k, bb in enumerate(blk):
                bb['deform_vs_w0'] = float(align(best0[k], bb.pop('Xbest'))[1])   # Procrustes rms of the best block shape vs w = 0
            # inter NEI for w > 0
            if w > 0:
                Rm = np.sqrt(((X[:, blocks[0]][:, :, None, :] - X[:, blocks[1]][:, None, :, :]) ** 2).sum(-1)).reshape(Mk, -1)
                row['nei_inter_med'] = float(np.median(Rm.var(0) / Rm.mean(0) ** 2))
            row['blocks'] = blk; res['w'][str(w)] = row
            print(struct, seed, p, w, 'M', Mk, 'NEI intra', [round(b['nei_med'], 5) for b in blk], 'shapes', [b['n_shape'] for b in blk],
                  'H', [round(b['occ_entropy'], 2) for b in blk], 'deform', [round(b['deform_vs_w0'], 3) for b in blk],
                  'schur', [round(b['schur_gmean'], 1) for b in blk], flush=True)
    return res

if __name__ == '__main__':
    s, sd, p = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); os.makedirs(os.path.join(H, 'resw'), exist_ok=True)
    json.dump(run(s, sd, p), open(os.path.join(H, 'resw', f'{s}_s{sd}_p{p}.json'), 'w'), indent=1)
