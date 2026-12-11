import os, sys, json, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np, networkx as nx
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', 'braess')]
import fds, tcore as T
OUT = os.path.join(H, 'out')
NS = [32, 64, 128, 256, 512]; LS = {32: 6, 64: 8, 128: 11, 256: 16, 512: 23}; G_PER = 8

def lcc(G):
    return nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())

def make(fam, N, g):
    seed = 7919 * N + 101 * g + {'rgg2': 1, 'rgg3': 2, 'er': 3, 'grid': 4, 'tree': 5}[fam]
    rng = np.random.default_rng(seed)
    if fam == 'rgg2':
        return lcc(T.rgg_graph(rng.random((N, 2)), np.sqrt(8 / (np.pi * N))))
    if fam == 'rgg3':
        r = (7.2 * 3 / (4 * np.pi * N)) ** (1 / 3); return lcc(T.rgg_graph(rng.random((N, 3)), r))
    if fam == 'er':
        return lcc(nx.gnm_random_graph(N, int(3.6 * N), seed=int(seed)))
    if fam == 'grid':
        return nx.convert_node_labels_to_integers(nx.grid_2d_graph(LS[N], LS[N]))
    if fam == 'tree':
        return nx.convert_node_labels_to_integers(nx.random_labeled_tree(N, seed=int(seed)))

def job(a):
    fam, N, g = a
    f = f'{OUT}/{fam}_{N}_{g}.json'
    if os.path.exists(f): return f
    t = time.time(); G = make(fam, N, g); D = T.gdist(G); n = len(D)
    X, F = fds.lbfgs(fds.cmds(D, n - 1), D, gtol=1e-10)
    U, s, _ = np.linalg.svd(X, full_matrices=False); k = int((s ** 2 > 1e-10 * s[0] ** 2).sum())
    X, F = fds.lbfgs(U[:, :k] * s[:k], D, gtol=1e-12)
    L = fds.lomega(X, D); lam = np.linalg.eigvalsh(L); sc = np.abs(lam).max(); lam = lam / sc
    U, s, _ = np.linalg.svd(X, full_matrices=False); ev = s ** 2
    rank = int((ev > 1e-8 * ev[0]).sum()); null = int((lam < 1e-7).sum()) - 1
    pos = lam[lam >= 1e-7]
    rng = np.random.default_rng(1)
    F2 = min(T.relax(rng.standard_normal((n, 2)), D)[1] for _ in range(10))
    Q = float((np.triu(D, 1) ** 2).sum())
    json.dump(dict(fam=fam, N=N, g=g, n=n, m=G.number_of_edges(), Q=Q, F_inf=float(F), F2=float(F2), rank=rank, null=null,
                   lmin=float(lam[0]), dual_gap=float(pos[0]) if len(pos) else None, grad=float(np.abs(fds.fg(X.ravel(), D, X.shape[1])[1]).max()),
                   ev=(ev / ev.sum()).tolist()[:64], pr=float(ev.sum() ** 2 / (ev ** 2).sum()), diam=float(D.max()), sec=time.time() - t), open(f, 'w'))
    return f

if __name__ == '__main__':
    tasks = [(fam, N, g) for N in NS for fam in ('rgg2', 'rgg3', 'er', 'grid', 'tree') for g in range(G_PER if fam != 'grid' else 1)]
    tasks.sort(key=lambda a: -a[1])
    t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 9) as P:
        for k, f in enumerate(P.imap_unordered(job, tasks), 1):
            print(f'{k}/{len(tasks)} {os.path.basename(f)} {time.time() - t0:.0f}s', flush=True)
