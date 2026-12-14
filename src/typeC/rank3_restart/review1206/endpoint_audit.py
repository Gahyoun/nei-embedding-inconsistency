"""endpoint_audit.py -- per-endpoint convergence audit of the 196 cells (n = 75, 85, 97; 120 valid restarts in both solvers)
behind the 156 -> 69 terminal-NEI comparison. In all 196 cells the original pipeline (restarts_p2p5.run) fell back to the guarded
solver (survey_p2 'guard': True), so both records come from fix_k1_n75.solve; each cell is re-solved here with it, same seeds
50000+s, same acceptance (finite F, max|grad| < 1e-7).
For every endpoint it records
  F, gmax          stress and max |gradient|
  ratio            min_{i<j} N d_ij / (2 D_ij); < 1 means a pair is shorter than 2D/N, which rules out a local minimum
                   (unit weights, p >= 2: pushing i and j apart perpendicular to r_ij lowers the stress at second order)
  s2s1             sigma_2 / sigma_1 of the centred configuration (0 = collinear endpoint)
  hmin             smallest Hessian eigenvalue outside the rigid modes (translations, rotation); < 0 means a saddle
  at_gs            F < F_min + 1e-7 within the cell (the share_gs convention)
Output endpoint_audit.json (resumable). Usage: python endpoint_audit.py [workers] [n ...]"""
import os, sys, json, time
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
R0 = os.path.join(HERE, '..', 'NEI-typeC-p1p5-review-2026-11-27')
sys.path.insert(0, R0); os.chdir(R0)
import numpy as np
from multiprocessing import Pool
import restarts_p2p5 as R
from wbridge import solve as osolve, hess
from fix_k1_n75 import solve as gsolve
from analyze import rigid_basis
OUT = os.path.join(HERE, 'endpoint_audit.json')


def diag(X, D):
    n = len(D); Wt = np.ones_like(D) - np.eye(n)
    if not np.isfinite(X).all(): return dict(ratio=None, s2s1=None, hmin=None)
    X = X - X.mean(0); iu = np.triu_indices(n, 1)
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))[iu]
    sv = np.linalg.svd(X, compute_uv=False)
    G = rigid_basis(X); Q = np.linalg.svd(np.eye(G.shape[0]) - G @ G.T)[0][:, :G.shape[0] - G.shape[1]]
    with np.errstate(divide='ignore', invalid='ignore'):
        Hm = hess(X, D, Wt)
    hmin = float(np.linalg.eigvalsh(Q.T @ Hm @ Q)[0]) if np.isfinite(Hm).all() else None
    return dict(ratio=float((n * d / (2 * D[iu])).min()), s2s1=float(sv[1] / sv[0]), hmin=hmin)


def one(args):
    D, which, seed = args; n = len(D); Wt = np.ones_like(D) - np.eye(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        X, F, g = (osolve if which == 'old' else gsolve)((D, Wt, 2, seed))
    r = dict(F=float(F), gmax=float(g)); r.update(diag(X, D)); return r


def cell(D, pool, M=120):
    res = {}
    for which in ('new',):
        E = pool.map(one, [(D, which, 50_000 + s) for s in range(M)])
        ok = [np.isfinite(e['F']) and np.isfinite(e['gmax']) and e['gmax'] < 1e-7 for e in E]
        Fmin = min(e['F'] for e, o in zip(E, ok) if o) if any(ok) else None
        for e, o in zip(E, ok): e['valid'] = bool(o); e['at_gs'] = bool(o and e['F'] < Fmin + 1e-7)
        res[which] = dict(M=int(sum(ok)), F_min=Fmin, endpoints=E)
    return res


if __name__ == '__main__':
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    sizes = [int(a) for a in sys.argv[2:]] or [75, 85, 97]
    p0 = {**json.load(open(os.path.join(R0, 'survey_p2.json'))), **json.load(open(os.path.join(R0, 'restarts_p2p5.json')))['survey']}
    gs = json.load(open(os.path.join(HERE, 'rerun_sizes.json')))
    keys = sorted([k for k in gs if p0[k]['M'] == 120 and int(k.split(',')[0]) in sizes], key=lambda s: tuple(map(int, s.split(','))))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    print(len(keys), 'cells,', len([k for k in keys if k in res]), 'done', flush=True)
    with Pool(W) as pool:
        for key in keys:
            if key in res: continue
            n, k = map(int, key.split(',')); t = time.time()
            res[key] = cell(R.Dmat(n, k), pool)
            json.dump(res, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
            s = {w: (res[key][w]['M'], sum(e['valid'] and e['hmin'] is not None and e['hmin'] < -1e-8 for e in res[key][w]['endpoints']),
                     sum(e['valid'] and e['ratio'] is not None and e['ratio'] < 1 for e in res[key][w]['endpoints'])) for w in ('new',)}
            print(key, 'valid/saddle/ratio<1', s, f'{time.time() - t:.0f}s', flush=True)
