"""2d certified gap lower bound and NEI from stored census terminals, for the non-road networks with N > 2100
(no F_inf: the certified quantity needs only the terminals and D). real M=500; deg/gnm nulls r=0..4, M=50."""
import os, sys, json, time, glob
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', 'fds'), os.path.join(H, '..', 'braess')]
import census_io as C
from psatA import ens_stats
OUT = os.path.join(H, 'out_cert'); os.makedirs(OUT, exist_ok=True)

def job(t):
    name, path, model, r = t
    f = f'{OUT}/{C.TC.stem_of(path)}__{model}__r{r:02d}.json'
    if os.path.exists(f): return f
    t0 = time.time()
    if model == 'real':
        stem, G, w, edges, Ln, D = C.real(path)
    else:
        stem, edges, Ln, D = C.null(path, model, r)
    Xs = C.terminals(stem, model, r)
    if Xs is None: return f + ' (no terminals)'
    o = ens_stats(Xs, D); del D
    o.update(network=name, stem=stem, model=model, r=r, n=int(Xs.shape[1]), m=int(len(edges)), weighted=bool(Ln.size), sec=time.time() - t0)
    json.dump(o, open(f, 'w')); return f

if __name__ == '__main__':
    T = C.tasks(); size = {}
    for nm, p in T.items():
        rr = glob.glob(f'{C.S9}/res/{C.TC.stem_of(p)}__real__r00.json'); size[nm] = json.load(open(rr[0]))['N'] if rr else 10 ** 9
    tasks = [(nm, p, m, r) for nm, p in T.items() if size[nm] > 2100 for m, r in [('real', 0)] + [(mm, rr) for mm in ('deg', 'gnm') for rr in range(5)]]
    tasks.sort(key=lambda t: size[t[0]])
    print(len(tasks), 'tasks', flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as P:
        for k, f in enumerate(P.imap_unordered(job, tasks), 1):
            print(f'{k}/{len(tasks)} {os.path.basename(f)} {time.time() - t0:.0f}s', flush=True)
