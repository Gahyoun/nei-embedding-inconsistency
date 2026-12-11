"""Matched-M check: 2d statistics of the real networks from the first 50 stored terminals (census seeds 1000..1049),
and with every terminal rescaled to exact scale stationarity (r -> c r, c = sum D r / sum r^2)."""
import os, sys, json
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np
from multiprocessing import Pool
from scipy.spatial.distance import pdist
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
import census_io as C
OUT = os.path.join(H, 'out_real50'); os.makedirs(OUT, exist_ok=True)
def stats(Xs, d, rescale):
    s1 = np.zeros_like(d); s2 = np.zeros_like(d); Fs = []
    for X in Xs:
        r = pdist(X)
        if rescale: r = r * (d @ r) / (r @ r)
        s1 += r; s2 += r * r; Fs.append(((r - d) ** 2).sum())
    M = len(Xs); mu = s1 / M; m2 = s2 / M
    return dict(M=M, F_mean=float(np.mean(Fs)), Q=float(d @ d), RHS=float((d * np.sqrt(m2)).sum() / (d * mu).sum()), NEI=float((np.maximum(m2 - mu * mu, 0) / mu ** 2).mean()))
def job(item):
    name, path = item
    f = f'{OUT}/{C.TC.stem_of(path)}.json'
    if os.path.exists(f): return f
    stem, G, w, edges, Ln, D = C.real(path); Xs = C.terminals(stem, 'real', 0)
    d = D[np.triu_indices(len(D), 1)]; del D
    o = dict(network=name, n=int(Xs.shape[1]), m50=stats(Xs[:50], d, False), m500_rescaled=stats(Xs, d, True), m50_rescaled=stats(Xs[:50], d, True))
    json.dump(o, open(f, 'w')); return f
if __name__ == '__main__':
    T = C.tasks()
    with Pool(3) as P:
        for k, f in enumerate(P.imap_unordered(job, sorted(T.items())), 1): print(k, os.path.basename(f), flush=True)
