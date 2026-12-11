"""Exact p=1 ground states by vectorised enumeration of vertex orders (reflection removed).

For an order r, the 1D stationary point is x_i = t_i/n with t_i = sum_j D_ij sign(r_i - r_j);
it is admissible iff t is ordered like r (Defays). F = Q - |t|^2/n. We keep every admissible
order attaining the maximum |t|^2, dedupe tables, and report n_tables, I_gs (uniform weights),
and lambda_min(L_omega) over all ground-state tables.

Usage: python exact1d.py NMIN NMAX [WORKERS]   -> exact1d.json
"""
import numpy as np, itertools, json, sys, os, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, '..', 'ens2.py')).read().split("def work")[0].replace("open(__file__.replace('ens2.py','ens.py'))", "open(os.path.join(HERE,'..','ens.py'))"))
import networkx as nx


def Dmat(G):
    G = nx.convert_node_labels_to_integers(G); n = G.number_of_nodes(); D = np.zeros((n, n))
    for s, dd in nx.shortest_path_length(G):
        for t, v in dd.items(): D[s, t] = v
    return D


def chunk(args):
    D, prefix, best_in = args
    n = len(D); rest = [v for v in range(n) if v not in prefix]
    best = best_in; keep = []
    B = 200000; it = itertools.permutations(rest)
    pre = np.array(prefix, dtype=np.int16)
    while True:
        blk = list(itertools.islice(it, B))
        if not blk: break
        P = np.concatenate([np.broadcast_to(pre, (len(blk), len(pre))), np.array(blk, dtype=np.int16)], 1)
        P = P[P[:, 0] < P[:, -1]]                       # reflection
        if not len(P): continue
        r = np.empty_like(P); np.put_along_axis(r, P.astype(np.int64), np.arange(n, dtype=np.int16)[None, :].repeat(len(P), 0), 1)
        S = np.sign(r[:, :, None].astype(np.int32) - r[:, None, :])
        t = np.einsum('ij,bij->bi', D, S)
        to = np.take_along_axis(t, P.astype(np.int64), 1)
        ok = np.all(np.diff(to, axis=1) > -1e-12, axis=1)
        if not ok.any(): continue
        t = t[ok]; v = (t * t).sum(1); m = v.max()
        if m > best + 1e-9:
            best = m; keep = []
        if m >= best - 1e-9:
            sel = t[v >= best - 1e-9]
            keep.append(np.unique(np.round(sel, 9), axis=0))
    keep = np.unique(np.concatenate(keep), axis=0) if keep else np.zeros((0, n))
    return best, keep


def gs1(D, workers):
    n = len(D)
    prefixes = [p for p in itertools.permutations(range(n), 2)] if n >= 9 else [(i,) for i in range(n)]
    with Pool(workers) as P:
        out = P.map(chunk, [(D, p, -1.0) for p in prefixes])
    best = max(b for b, _ in out)
    T = np.unique(np.concatenate([k for b, k in out if b >= best - 1e-9 and len(k)]), axis=0)
    Q = (np.triu(D, 1) ** 2).sum()
    return Q - best / n, T / n


def stats(D, X, B=20000):
    n = len(D); iu = np.triu_indices(n, 1); tabs = []; lam = None; nc = 0
    for a in range(0, len(X), B):
        x = X[a:a + B]; d = np.abs(x[:, :, None] - x[:, None, :])
        tabs.append(np.unique(np.round(d[:, iu[0], iu[1]], 9), axis=0))
        coll = np.any(d[:, iu[0], iu[1]] < 1e-9, axis=1); nc += int(coll.sum())
        if (~coll).any():
            dd = d[~coll]; W = 1 - D[None] / np.where(dd > 0, dd, 1); W[:, np.arange(n), np.arange(n)] = 0
            L = -W; L[:, np.arange(n), np.arange(n)] = W.sum(2)
            l = float(np.linalg.eigvalsh(L)[:, 0].min()); lam = l if lam is None else min(lam, l)
    tabs = np.unique(np.concatenate(tabs), axis=0)
    I = float(np.mean(tabs.var(0) / tabs.mean(0) ** 2)) if len(tabs) > 1 else 0.0
    return len(tabs), I, lam, nc


if __name__ == '__main__':
    NMIN, NMAX = int(sys.argv[1]), int(sys.argv[2]); WK = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    out = []; fn = 'exact1d.json'
    if os.path.exists(fn): out = json.load(open(fn))
    done = {r['graph'] for r in out}
    C = sorted([c for c in cases() if NMIN <= c[2].number_of_nodes() <= NMAX], key=lambda c: c[2].number_of_nodes())
    for fam, nm, G in C:
        if nm in done: continue
        if fam == 'star' and G.number_of_nodes() >= 12: continue   # (m)!/2 tables; analytic limit known
        D = Dmat(G); t0 = time.time()
        F, X = gs1(D, WK); nt, I, lam, nc = stats(D, X)
        out.append(dict(family=fam, graph=nm, n=len(D), p=1, src='exact', F_p=float(F), n_orders=int(len(X)), n_tables=nt, I_gs=I, lam_min=lam, collisions=nc, sec=round(time.time() - t0, 1)))
        json.dump(out, open(fn, 'w'), indent=1)
        print(nm, len(D), out[-1]['sec'], 's', nt, round(I, 5), lam, flush=True)
    print('EXACTDONE', len(out))
