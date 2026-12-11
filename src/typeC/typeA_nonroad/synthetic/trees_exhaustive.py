import os, sys, json, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np, networkx as nx
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', 'braess')]
import fds, tcore as T

def solve(D, gtol=1e-12):
    n = len(D)
    X, F = fds.lbfgs(fds.cmds(D, n - 1), D, gtol=gtol)
    U, s, _ = np.linalg.svd(X, full_matrices=False); k = int((s ** 2 > 1e-12 * s[0] ** 2).sum())
    X, F = fds.lbfgs(U[:, :k] * s[:k], D, gtol=gtol * 1e-2)
    lam = np.linalg.eigvalsh(fds.lomega(X, D)); lam = lam / np.abs(lam).max()
    s = np.linalg.svd(X, compute_uv=False)
    return float(F), int((s ** 2 > 1e-8 * s[0] ** 2).sum()), int((lam < 1e-7).sum()) - 1, float(lam[0])

def job(g6):
    G = nx.from_graph6_bytes(g6.encode()); D = T.gdist(nx.convert_node_labels_to_integers(G))
    F, r, nl, lm = solve(D)
    return dict(g6=g6, N=G.number_of_nodes(), leaves=sum(1 for v in G if G.degree(v) == 1), diam=int(D.max()), F=F, rank=r, null=nl, lmin=lm)

if __name__ == '__main__':
    Ns = [int(x) for x in sys.argv[1].split(',')]
    tasks = [nx.to_graph6_bytes(G, header=False).decode().strip() for N in Ns for G in nx.nonisomorphic_trees(N)]
    t0 = time.time()
    with Pool(9) as P: out = P.map(job, tasks, chunksize=50)
    json.dump(out, open(os.path.join(H, f'trees_{sys.argv[1].replace(",", "_")}.json'), 'w'))
    print(len(out), round(time.time() - t0))
