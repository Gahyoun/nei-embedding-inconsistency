"""extend_survey.py N1 N2 [workers] -- add P_n+(0,k), n=N1..N2, k=2..n-1 to the survey.
p=2 with M=120 restarts; if the lowest planar terminal is not certified (lambda_cert < 1e-8), raise p = 3, 4, 5, 6 until
the lowest terminal is certified (global minimum over all dimensions). Fields for p=3 keep the old names (F_min_p3, rank_p3,
cert_p3); every raised p is stored under 'escalate'. Skips graphs already present (re-checks old entries whose p=3 failed);
saves after every graph. (2026-11-27)"""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
import restarts_p2p5 as R

def escalate(D, pool, r):
    out = r.get('escalate', {})
    for p in (3, 4, 5, 6):
        if str(p) not in out:
            q = R.run(D, p, 120, pool); out[str(p)] = dict(F_min=q['F_min'], rank=q['rank'], cert=q['cert_lmin'], share_gs=q['share_gs'])
        if p == 3: r['F_min_p3'], r['rank_p3'], r['cert_p3'] = out['3']['F_min'], out['3']['rank'], out['3']['cert']
        if out[str(p)]['cert'] >= 1e-8: break
    r['escalate'] = out; best = min(out, key=lambda x: out[x]['F_min'])
    r['rank_global'] = out[best]['rank'] if out[best]['cert'] >= 1e-8 else None   # None: not certified up to p=6
    return r

if __name__ == '__main__':
    n1, n2 = int(sys.argv[1]), int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    path = os.path.join(R.H, 'restarts_p2p5.json')
    with Pool(W) as pool:
        for n in range(n1, n2 + 1):
            for k in range(2, n):
                res = json.load(open(path)); key = f'{n},{k}'; old = res['survey'].get(key)
                if old is not None and (old['cert_lmin'] >= 1e-8 or old.get('rank_global') is not None): continue
                t = time.time(); D = R.Dmat(n, k)
                r = old if old is not None else R.run(D, 2, 120, pool)
                if r['cert_lmin'] < 1e-8: r = escalate(D, pool, r)
                else: r['rank_global'] = 2
                res['survey'][key] = r; json.dump(res, open(path + '.tmp', 'w'), indent=1); os.replace(path + '.tmp', path)
                print('survey', n, k, round(r['F_min'], 6), 'cert', round(r['cert_lmin'], 5), 'share', round(r['share_gs'], 3),
                      'rank', r['rank_global'], f'{time.time() - t:.0f}s', flush=True)
