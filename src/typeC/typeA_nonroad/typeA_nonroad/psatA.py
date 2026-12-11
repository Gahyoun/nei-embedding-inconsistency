"""Type C on the Type A census (read-only): certified full-dimensional optimum F_inf, p_sat, and the 2d ensemble bound
evaluated on the stored census terminals (real: M=500; deg/gnm nulls r: M=50) of the non-road networks."""
import os, sys, json, time, glob
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np
from multiprocessing import Pool
from scipy.spatial.distance import pdist
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', 'fds'), os.path.join(H, '..', 'braess')]
import census_io as C, fds
OUT = os.path.join(H, 'out'); os.makedirs(OUT, exist_ok=True)
UNIT = os.path.join(H, '..', 'fds', 'real')   # unit-cost results already computed (reused only when the graph is unweighted and n, m agree)

def solve(D, p0=48, gtol=1e-11):
    n = len(D); rng = np.random.default_rng(0)
    X, F = fds.lbfgs(fds.cmds(D, min(p0, n - 1)), D, gtol=1e-8, maxiter=4000)
    for it in range(40):
        lam, V = np.linalg.eigh(fds.lomega(X, D)); sc = np.abs(lam).max()
        s = np.linalg.svd(X, compute_uv=False); ev = np.sort(s ** 2)[::-1]; r = int((ev > 1e-8 * ev[0]).sum())
        neg = np.where(lam < -1e-6 * sc)[0]
        if len(neg) == 0 and r < X.shape[1]: break
        k = max(min(len(neg), 64), 8 if r >= X.shape[1] else 0); k = min(k, n - 1 - X.shape[1])
        if k <= 0: break
        cols = neg[:k] if len(neg) >= k else np.r_[neg, np.arange(k - len(neg)) + len(lam) - k]
        X, F = fds.lbfgs(np.hstack([X, V[:, cols] * (np.sqrt(F / n) * 0.05) + 1e-4 * rng.standard_normal((n, k))]), D, gtol=1e-8, maxiter=4000)
        U_, s_, _ = np.linalg.svd(X, full_matrices=False); keep = s_ ** 2 > 1e-12 * s_[0] ** 2
        X = np.hstack([U_[:, keep] * s_[keep], 1e-6 * rng.standard_normal((n, min(4, n - 1 - int(keep.sum()))))])
    X, F = fds.lbfgs(X, D, gtol=gtol, maxiter=100000)
    lam = np.linalg.eigvalsh(fds.lomega(X, D)); lam = lam / np.abs(lam).max()
    s = np.linalg.svd(X, compute_uv=False); ev = np.sort(s ** 2)[::-1]; r = int((ev > 1e-8 * ev[0]).sum())
    return dict(F_inf=float(F), rank=r, null=int((lam < 1e-7).sum()) - 1, lmin=float(lam[0]), p=int(X.shape[1]), pr=float(ev.sum() ** 2 / (ev ** 2).sum()),
                ev=(ev / ev[0]).tolist()[:24], cert=bool(lam[0] > -1e-6 and r < X.shape[1]), reused=False)

def ens_stats(Xs, D):
    iu = np.triu_indices(len(D), 1); d = D[iu]; s1 = np.zeros_like(d); s2 = np.zeros_like(d); Fs = []; sc = []
    for X in Xs:
        r = pdist(X); s1 += r; s2 += r * r; Fs.append(((r - d) ** 2).sum()); sc.append(abs((d * r).sum() - (r * r).sum()) / (r * r).sum())
    M = len(Xs); mu = s1 / M; m2 = s2 / M; var = np.maximum(m2 - mu * mu, 0)
    return dict(M=M, F_mean=float(np.mean(Fs)), F_min=float(np.min(Fs)), Q=float((d * d).sum()), RHS=float((d * np.sqrt(m2)).sum() / (d * mu).sum()),
                NEI=float((var / mu ** 2).mean()), scale_resid_max=float(np.max(sc)))

def job(t):
    name, path, model, r = t
    f = f'{OUT}/{C.TC.stem_of(path)}__{model}__r{r:02d}.json'
    if os.path.exists(f): return f
    t0 = time.time()
    if model == 'real':
        stem, G, w, edges, Ln, D = C.real(path)
    else:
        stem, edges, Ln, D = C.null(path, model, r); w = 'w' if Ln.size else None
    n, m = len(D), len(edges)
    o = None
    if model == 'real' and w is None:
        for g in glob.glob(f'{UNIT}/*__real0.json'):
            u = json.load(open(g))
            if u.get('network') == name and u['n'] == n and u['m'] == m and u.get('cert'):
                o = {k: u[k] for k in ('rank', 'null', 'lmin', 'p', 'pr', 'ev', 'cert')}; o.update(F_inf=u['F'], reused=True)
    if o is None: o = solve(D)
    Xs = C.terminals(stem, model, r)
    if Xs is not None: o.update(ens_stats(Xs, D))
    o.update(network=name, stem=stem, model=model, r=r, n=n, m=m, weighted=bool(Ln.size), sec=time.time() - t0)
    json.dump(o, open(f, 'w')); return f

if __name__ == '__main__':
    T = C.tasks(); nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 2100
    import json as J
    size = {}
    for nm, p in T.items():
        rr = glob.glob(f'{C.S9}/res/{C.TC.stem_of(p)}__real__r00.json'); size[nm] = J.load(open(rr[0]))['N'] if rr else 10 ** 9
    tasks = []
    for nm, p in T.items():
        if size[nm] > nmax: continue
        tasks.append((nm, p, 'real', 0))
        R = 5 if size[nm] <= 500 else (3 if size[nm] <= 1100 else 0)
        tasks += [(nm, p, mdl, r) for mdl in ('deg', 'gnm') for r in range(R)]
    tasks.sort(key=lambda t: -size[t[0]])
    print(len(tasks), 'tasks', sum(1 for v in size.values() if v <= nmax), 'networks', flush=True)
    t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as P:
        for k, f in enumerate(P.imap_unordered(job, tasks), 1):
            print(f'{k}/{len(tasks)} {os.path.basename(f)} {time.time() - t0:.0f}s', flush=True)
