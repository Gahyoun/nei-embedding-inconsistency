"""Geometric-mean (log-entropy) contrast of pair-distance scatter, real vs degree-preserving / G(n,m) nulls.

For each labeled pair, r_ij = Var_m(d_ij) / mean_m(d_ij)^2 over one block of M=50 terminals (population variance).
Per block we record
  I   = mean_ij r_ij                      (arithmetic NEI)
  L   = mean_ij ln max(r_ij, FLOOR)       (log-geometric mean; Gaussian entropy of ln d_ij is 0.5 ln(2 pi e r_ij))
  q50 = median_ij r_ij
  f0  = fraction of pairs with r_ij < FLOOR
Real: ten disjoint blocks of 50 from the stored M=500 terminals. Nulls: one block per stored realization (M=50).
Usage: python geo_contrast.py OUTDIR stem [stem ...]
"""
import os, sys, json, glob
import numpy as np
from scipy.spatial.distance import pdist

X = os.environ["NEI_X"]
FLOOR = 1e-14


def block_stats(T):
    T = np.asarray(T, dtype=np.float64)
    s = s2 = None
    for t in T:
        d = pdist(t)
        if s is None:
            s = d.copy(); s2 = d * d
        else:
            s += d; s2 += d * d
    m = s / len(T); v = np.maximum(s2 / len(T) - m * m, 0.0)
    r = v / (m * m)
    return dict(I=float(r.mean()), L=float(np.log(np.maximum(r, FLOOR)).mean()),
                q50=float(np.median(r)), f0=float((r < FLOOR).mean()), npairs=int(r.size))


def run(stem, out):
    fn = f"{out}/{stem}.json"
    if os.path.exists(fn):
        return
    res = dict(stem=stem)
    R = np.load(f"{X}/{stem}__real__r00.npy", mmap_mode="r")
    res["real_M"] = int(R.shape[0]); res["N"] = int(R.shape[1])
    res["real"] = [block_stats(R[b * 50:(b + 1) * 50]) for b in range(R.shape[0] // 50)]
    for mod in ("deg", "gnm"):
        res[mod] = [block_stats(np.load(f, mmap_mode="r")[:50]) for f in sorted(glob.glob(f"{X}/{stem}__{mod}__r*.npy"))]
    json.dump(res, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)
    print(stem, res["N"], len(res["deg"]), len(res["gnm"]), flush=True)


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    from multiprocessing import Pool
    with Pool(int(os.environ.get("WORKERS", "6"))) as p:
        p.starmap(run, [(s, out) for s in sys.argv[2:]], chunksize=1)
