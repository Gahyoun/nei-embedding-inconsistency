"""rerun_sizes.py -- all p=2 cells at n = 75, 85, 97 with the guarded solver (one solver for the whole size), to compare
hit fraction / terminal NEI with the original solver cell by cell. Output rerun_sizes.json."""
import os, sys, json, time
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rerun55 import cell, R0
if __name__ == '__main__':
    os.chdir(R0); sys.path.insert(0, R0)
    import restarts_p2p5 as R
    from multiprocessing import Pool
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rerun_sizes.json')
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old55 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rerun55.json')))
    with Pool(3) as pool:
        for n in (75, 85, 97):
            for k in range(2, n):
                key = f'{n},{k}'
                if key in res: continue
                if key in old55: res[key] = {a: old55[key][a] for a in ('M', 'n_nan', 'n_grad', 'F_min', 'share_gs', 'n_minima', 'nei_terminal', 'cert_lmin', 'rank')}
                else:
                    t = time.time(); r = cell(R.Dmat(n, k), pool); r.pop('grad_rejected', None); res[key] = r
                    print(key, r['M'], round(r['share_gs'], 4), f'{time.time()-t:.0f}s', flush=True)
                json.dump(res, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
