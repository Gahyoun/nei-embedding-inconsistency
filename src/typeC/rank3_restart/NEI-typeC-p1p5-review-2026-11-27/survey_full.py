"""survey_full.py MODE N1 N2 [workers] -- P_n+(0,k), k=2..n-1, one json per mode (safe to run modes concurrently). (2026-11-27)

MODE = rank : global-minimum rank over all dimensions. M=24 restarts at p=5; the lowest terminal is certified
               (lambda_cert >= 0 on the complement of span(1,X)) -> it is the global minimum over all p, its rank is recorded.
               If it is not certified, or its rank is 5 (no room left), retry at p=7 (M=24). -> survey_rank.json
               Also stores F_global (the certified stress) so that F_{p=2} - F_global can be read against survey_p2.
MODE = pP   : (P = 2..5) M=120 restarts at p=P: F_min, share reaching F_min (+1e-7), number of basins, terminal NEI,
               certificate of the lowest terminal. -> survey_pP.json
Saves after every graph; graphs already present are skipped."""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
import restarts_p2p5 as R

def rank_one(D, pool):
    out = {}
    for p in (5, 7):
        r = R.run(D, p, 24, pool); out[str(p)] = dict(F_min=r['F_min'], rank=r['rank'], cert=r['cert_lmin'], share_gs=r['share_gs'])
        if r['cert_lmin'] >= 1e-8 and r['rank'] < p: return dict(rank=r['rank'], F_global=r['F_min'], cert=r['cert_lmin'], p_used=p, tries=out)
    return dict(rank=None, F_global=min(v['F_min'] for v in out.values()), cert=None, p_used=None, tries=out)

if __name__ == '__main__':
    mode, n1, n2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); W = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    path = os.path.join(R.H, f'survey_{mode}.json')
    res = json.load(open(path)) if os.path.exists(path) else {}
    with Pool(W) as pool:
        for n in range(n1, n2 + 1):
            for k in range(2, n):
                key = f'{n},{k}'
                if key in res: continue
                t = time.time(); D = R.Dmat(n, k)
                if mode == 'rank': r = rank_one(D, pool)
                else:
                    r = R.run(D, int(mode[1:]), 120, pool); r.pop('levels', None)
                res[key] = r; json.dump(res, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
                print(mode, n, k, {a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items() if a != 'tries'}, f'{time.time() - t:.0f}s', flush=True)
