#!/usr/bin/env python3
"""3-way decomposition of NEI from stored terminal ensembles.

For a stress threshold tau, split accepted runs into
  L = { m : stress_m <= (1+tau) * min stress }   (low-stress group)
  H = complement                                  (high-stress group)
and report, over the fixed pair set P,

  I         = <sigma^2 / dbar^2>                 (total, Eq. 8)
  I_within  = < sum_g P_g Var_g[d] / dbar^2 >    (Eq. 15 within)
  I_between = < sum_g P_g (mu_g - dbar)^2 / dbar^2 >  (Eq. 15 between)
  beta      = I_between / I
  P_H       = |H| / M                            (rare-basin occupancy)
  sep       = < (mu_H - mu_L)^2 / dbar^2 >       (geometric separation)

Memory is O(N) beyond the stored coordinates: the pair sums are
accumulated row by row, vectorised over runs.
"""
import numpy as np, glob, os, sys, json

TAUS = [1e-6, 1e-4, 1e-2, 1e-1]

def decompose(f):
    z = np.load(f, allow_pickle=True)
    X = z["X"].astype(np.float64)           # (M,N,p)
    sp = np.asarray(z["stress_pol"], float)
    M, N, _ = X.shape
    smin = sp.min()
    out = {"file": os.path.basename(f).replace("__b0.npz", ""),
           "N": int(N), "M": int(M),
           "stress_min": float(smin), "stress_med": float(np.median(sp)),
           "stress_max": float(sp.max()), "taus": []}
    groups = []
    for tau in TAUS:
        L = np.flatnonzero(sp <= (1.0 + tau) * smin)
        H = np.flatnonzero(sp > (1.0 + tau) * smin)
        groups.append((tau, L, H))
    # scalar accumulators per tau
    acc = {t: dict(I=0.0, W=0.0, B=0.0, SEP=0.0) for t, _, _ in groups}
    Itot = 0.0; npair = 0
    for i in range(N - 1):
        # d: (M, K) distances from node i to all j>i, all runs at once
        diff = X[:, i, :][:, None, :] - X[:, i + 1:, :]
        d = np.sqrt(np.einsum("mkp,mkp->mk", diff, diff))
        dbar = d.mean(0)
        good = dbar > 0
        if not good.any():
            continue
        d = d[:, good]; dbar = dbar[good]
        inv = 1.0 / (dbar * dbar)
        Itot += float((d.var(0) * inv).sum()); npair += int(good.sum())
        for tau, L, H in groups:
            a = acc[tau]
            PL = len(L) / M; PH = len(H) / M
            muL = d[L].mean(0) if len(L) else np.zeros_like(dbar)
            vaL = d[L].var(0) if len(L) else np.zeros_like(dbar)
            if len(H):
                muH = d[H].mean(0); vaH = d[H].var(0)
            else:
                muH = np.zeros_like(dbar); vaH = np.zeros_like(dbar)
            a["W"] += float(((PL * vaL + PH * vaH) * inv).sum())
            a["B"] += float(((PL * (muL - dbar) ** 2 + PH * (muH - dbar) ** 2) * inv).sum())
            if len(H) and len(L):
                a["SEP"] += float((((muH - muL) ** 2) * inv).sum())
    out["I_total"] = Itot / npair
    out["n_pair"] = npair
    for tau, L, H in groups:
        a = acc[tau]
        W = a["W"] / npair; B = a["B"] / npair
        out["taus"].append(dict(
            tau=tau, n_low=int(len(L)), n_high=int(len(H)),
            P_high=len(H) / M,
            I_within=W, I_between=B, I_sum=W + B,
            beta=(B / (W + B)) if (W + B) > 0 else float("nan"),
            sep=(a["SEP"] / npair) if (len(H) and len(L)) else float("nan")))
    return out

if __name__ == "__main__":
    files = sorted(glob.glob(os.path.expanduser(sys.argv[1])))
    res = []
    for f in files:
        try:
            r = decompose(f); res.append(r)
            print("done %-44s N=%-5d I=%.4e" % (r["file"], r["N"], r["I_total"]), flush=True)
        except Exception as e:
            print("FAIL %-44s %s" % (os.path.basename(f), e), flush=True)
    with open(sys.argv[2], "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", sys.argv[2])
