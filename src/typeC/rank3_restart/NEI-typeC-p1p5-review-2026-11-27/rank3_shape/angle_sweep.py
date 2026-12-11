"""angle_sweep.py N1 [N2 ...] -- order parameter of the rank-3 phase along whole k rows (2026-11-29).
For each n and k=2..n-1 with survey rank 3 (plus 3 rank-2 cells past the upper edge): lowest of 16 restarts at p=3,
certificate, Delta F = F_{p=2} (survey) - F_3, tilt angle between the (straight) tail and the ring's best-fit plane,
ring non-planarity s3/s2. -> angle_sweep.json"""
import os, sys, json, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
from shape import Dmat, best, cert, H, R

def tilt(X, k):
    cyc = X[:k + 1] - X[:k + 1].mean(0); tl = X[k:] - X[k:].mean(0)
    _, sr, Vr = np.linalg.svd(cyc); _, st, Vt = np.linalg.svd(tl)
    return float(np.degrees(np.arcsin(min(1.0, abs(Vt[0] @ Vr[2]))))), float(sr[2] / sr[1])

if __name__ == '__main__':
    ld = lambda f: json.load(open(os.path.join(R, f)))
    rk = ld('survey_rank.json'); p2 = {**ld('survey_p2.json'), **ld('restarts_p2p5.json')['survey']}
    path = os.path.join(H, 'angle_sweep.json'); out = json.load(open(path)) if os.path.exists(path) else {}
    with Pool(8) as pool:
        for n in map(int, sys.argv[1:]):
            ks = [k for k in range(2, n) if rk[f'{n},{k}']['rank'] == 3]; ks += [k for k in range(max(ks) + 1, min(n, max(ks) + 4))]
            for k in ks:
                key = f'{n},{k}'
                if key in out: continue
                D = Dmat(n, k); X, F = best(D, 3, 16, pool)
                rank = int((np.linalg.svd(X, compute_uv=False) > 1e-6).sum())
                a, npl = tilt(X, k) if rank == 3 else (0.0, 0.0)
                out[key] = dict(n=n, k=k, L=n - 1 - k, F3=F, cert=cert(X, D), rank=rank, dF=p2[key]['F_min'] - F, tilt_deg=a, ring_nonplanar=npl)
                json.dump(out, open(path, 'w'), indent=1); print(key, {x: round(v, 6) if isinstance(v, float) else v for x, v in out[key].items()}, flush=True)
