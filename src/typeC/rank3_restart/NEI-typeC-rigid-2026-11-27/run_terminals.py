"""run_terminals.py -- Type C+alpha rigid-domain pilot (2026-11-27).
Planted SBM (K=4 x 50) strong / moderate mixing and an ER null with the moderate edge count.
Raw stress F = sum_{i<j} (r_ij - d_ij)^2 on hop distances, M random restarts, SMACOF (Guttman) then L-BFGS polish.
Output: terminals_<name>_p<p>.npz with graph, block labels, hop D, terminals X[M,N,p], F[M], grad norm."""
import sys, os
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import json, numpy as np, networkx as nx
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__))
N, K, M = 200, 4, 200
NETS = {'sbm_strong': (0.14, 0.004), 'sbm_mod': (0.10, 0.012), 'er': None}

def graph(name, seed=1127):
    """first connected draw; try 0 uses `seed` itself (reproduces the 11/27 pilot), later tries seed*100+t"""
    for t in range(50):
        sd = seed if t == 0 else seed * 100 + t
        rng = np.random.default_rng(sd); lab = np.repeat(np.arange(K), N // K)
        if name == 'er':
            E = graph('sbm_mod', seed)[0].number_of_edges()
            G = nx.gnm_random_graph(N, E, seed=sd); lab = rng.permutation(lab)   # null partition = random
        else:
            pin, pout = NETS[name]
            P = np.where(lab[:, None] == lab[None, :], pin, pout)
            A = np.triu(rng.random((N, N)) < P, 1); G = nx.from_numpy_array((A | A.T).astype(int))
        if nx.is_connected(G): return G, lab
    raise RuntimeError(name)

def stress_grad(x, D, p):
    X = x.reshape(-1, p); U = X[:, None, :] - X[None, :, :]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1.0)
    W = 1 - D / R; np.fill_diagonal(W, 0.0)
    F = 0.5 * ((R - D) ** 2)[~np.eye(len(X), dtype=bool)].sum()
    g = 2 * (W[:, :, None] * U).sum(1)
    return F, g.ravel()

def one(args):
    D, p, seed = args
    rng = np.random.default_rng(seed); n = len(D)
    X = rng.normal(size=(n, p)) * D.mean()
    for it in range(5000):                       # Guttman transform
        U = X[:, None, :] - X[None, :, :]; R = np.sqrt((U ** 2).sum(-1)); np.fill_diagonal(R, 1.0)
        B = -D / R; np.fill_diagonal(B, 0.0); B[np.diag_indices(n)] = -B.sum(1)
        Xn = B @ X / n
        if np.abs(Xn - X).max() < 1e-9 * D.max(): X = Xn; break
        X = Xn
    r = minimize(stress_grad, X.ravel(), args=(D, p), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=20000, gtol=1e-11, ftol=1e-15, maxcor=30))
    X = r.x.reshape(n, p); X -= X.mean(0)
    F, g = stress_grad(X.ravel(), D, p)
    return X, F, np.abs(g).max(), it

if __name__ == '__main__':
    p = int(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1127
    meta = {}
    for name in NETS:
        G, lab = graph(name, seed)
        D = shortest_path(nx.to_numpy_array(G), unweighted=True, directed=False)
        with Pool(8) as pool:
            out = pool.map(one, [(D, p, 10_000 + s) for s in range(M)])
        X = np.stack([o[0] for o in out]); F = np.array([o[1] for o in out]); g = np.array([o[2] for o in out])
        E = np.array(G.edges())
        np.savez_compressed(os.path.join(H, f'terminals_{name}_p{p}_s{seed}.npz'), X=X, F=F, gmax=g, D=D, lab=lab, E=E)
        intra = sum(lab[u] == lab[v] for u, v in E)
        meta[name] = dict(E=len(E), intra_frac=intra / len(E), mean_deg=2 * len(E) / N, diam=int(D.max()),
                          F_min=float(F.min()), F_med=float(np.median(F)), gmax_max=float(g.max()),
                          smacof_iters_med=float(np.median([o[3] for o in out])))
        print(seed, name, meta[name], flush=True)
    json.dump(meta, open(os.path.join(H, f'meta_p{p}_s{seed}.json'), 'w'), indent=1)
