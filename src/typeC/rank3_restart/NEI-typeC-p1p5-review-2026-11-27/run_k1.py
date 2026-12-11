"""run_k1.py -- k = 1 column: P_n+(0,1) = the plain path P_n (n = 2..100). Global minimum is the straight line (stress 0, rank 1,
exact). Records the p=2 arrival share (M=120) -> survey_k1.json. (2026-11-27)"""
import os, json, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
import restarts_p2p5 as R
if __name__ == '__main__':
    path = os.path.join(R.H, 'survey_k1.json'); res = json.load(open(path)) if os.path.exists(path) else {}
    with Pool(4) as pool:
        for n in range(2, 101):
            key = f'{n},1'
            if key in res: continue
            try:
                r = R.run(R.Dmat(n, 1), 2, 120, pool); r.pop('levels', None)
            except ValueError:   # every restart above the gradient filter: the straight line has a quartic flat direction (L_omega = 0)
                D = R.Dmat(n, 1); Wt = np.ones_like(D) - np.eye(n); out = pool.map(R.solve, [(D, Wt, 2, 50_000 + s) for s in range(120)])
                F = np.array([o[1] for o in out]); g = np.array([o[2] for o in out])
                r = dict(M=120, drop=None, F_min=float(F.min()), share_gs=float(np.mean(F < 1e-6)), n_minima=None, nei_terminal=None,
                         cert_lmin=0.0, rank=1, gmax_median=float(np.median(g)), note='share = F < 1e-6 (no gradient filter)')
            r['rank_exact'] = 1; res[key] = r
            json.dump(res, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
            print('k1', n, round(r['F_min'], 9), 'share', round(r['share_gs'], 3), 'minima', r['n_minima'], flush=True)
