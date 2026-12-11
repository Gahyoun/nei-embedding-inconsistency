"""Type C on the census SBM nulls (plain SBM 'psbm', DC-SBM 'sbm'): certified F_inf (N<=1100) and 2d statistics on the
stored M=50 null terminals (all N<=2100). Same conventions as psatA.py."""
import os, sys, json, time, glob
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', 'fds')]
import census_io as C
from psatA import solve, ens_stats
OUT = os.path.join(H, 'out'); OUTC = os.path.join(H, 'out_cert')

def job(t):
    name, path, model, r, n = t
    stem = C.TC.stem_of(path); Xs = C.terminals(stem, model, r)
    if Xs is None: return f'{stem}__{model}__r{r:02d} (no terminals)'
    f = f'{OUT if n <= 1100 else OUTC}/{stem}__{model}__r{r:02d}.json'
    if os.path.exists(f): return f
    t0 = time.time(); stem, edges, Ln, D = C.sbm_null(path, model, r)
    o = solve(D) if n <= 1100 else {}
    o.update(ens_stats(Xs, D)); o.update(network=name, stem=stem, model=model, r=r, n=len(D), m=len(edges), weighted=bool(Ln.size), sec=time.time() - t0)
    json.dump(o, open(f, 'w')); return f

if __name__ == '__main__':
    T = C.tasks(); size = {}
    for nm, p in T.items():
        rr = glob.glob(f'{C.S9}/res/{C.TC.stem_of(p)}__real__r00.json'); size[nm] = json.load(open(rr[0]))['N'] if rr else 10 ** 9
    tasks = []
    for nm, p in T.items():
        n = size[nm]
        if n > 2100: continue
        R = 5 if n <= 500 else (3 if n <= 1100 else 5)
        tasks += [(nm, p, m, r, n) for m in ('psbm', 'sbm') for r in range(R)]
    tasks.sort(key=lambda t: t[4])
    print(len(tasks), 'tasks', flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as P:
        for k, f in enumerate(P.imap_unordered(job, tasks), 1): print(f'{k}/{len(tasks)} {os.path.basename(f)} {time.time() - t0:.0f}s', flush=True)
