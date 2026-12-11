"""add_small_n.py -- add n=3,4 to the P_n+(0,k) survey so fig_survey is a square n=3..16 x k=2..15 grid (2026-11-27)."""
import os, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
import restarts_p2p5 as R

if __name__ == '__main__':
    path = os.path.join(R.H, 'restarts_p2p5.json'); res = json.load(open(path))
    with Pool(8) as pool:
        for n in (3, 4):
            for k in range(2, n):
                D = R.Dmat(n, k); r = R.run(D, 2, 120, pool)
                if r['cert_lmin'] < 1e-8:
                    r3 = R.run(D, 3, 120, pool); r['F_min_p3'] = r3['F_min']; r['rank_p3'] = r3['rank']; r['cert_p3'] = r3['cert_lmin']
                res['survey'][f'{n},{k}'] = r
                print('survey', n, k, round(r['F_min'], 6), 'cert', r['cert_lmin'], 'share', r['share_gs'], r.get('F_min_p3'), flush=True)
    json.dump(res, open(path, 'w'), indent=1)
