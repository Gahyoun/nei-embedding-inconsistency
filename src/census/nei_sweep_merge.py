#!/usr/bin/env python3
"""nei_sweep_merge.py — nei_sweep_chunk 의 part npz 를 seed 순으로 모아
nei_sweep_v2.analyze 와 같은 필드의 npz 와 CSV 행을 만듦.

쌍별 모먼트 (mu_pair, var_pair → I, S) 는 저장된 X (float32) 에서 float64 로 다시 계산.
원본은 float64 좌표에서 누적 — 차이는 좌표 반올림 (상대 ~1e-7) 만큼.
사용: nei_sweep_merge.py [--check] [이름 ...]   (이름을 비우면 M 개 seed 가 다 모인 망 전부)
"""
from __future__ import annotations

import argparse, glob, os, re, time
from collections import defaultdict

import numpy as np
import pandas as pd

KEYS = ("N", "E", "M", "p", "batch", "max_iter", "eps", "gtol", "S_Delta", "s_Delta")


def load_parts(part_dir, batch):
    by = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(part_dir, f"*__b{batch}__m*.npz"))):
        mm = re.search(r"^(.*)__b\d+__m(\d+)-(\d+)\.npz$", os.path.basename(f))
        if mm:
            by[mm.group(1)].append(f)
    return by


def merge(name, files, a):
    P = [dict(np.load(f, allow_pickle=False)) for f in files]
    ref = P[0]
    for q, f in zip(P[1:], files[1:]):
        for k in KEYS:
            if not np.array_equal(q[k], ref[k]):
                raise ValueError(f"{os.path.basename(f)}: {k} 불일치 {q[k]} vs {ref[k]}")
    M = int(ref["M"]); N = int(ref["N"])
    rows = {}
    for q in P:
        for i, m in enumerate(q["m"]):
            rows.setdefault(int(m), (q, i))
    missing = sorted(set(range(M)) - set(rows))
    if missing:
        return None, f"{len(missing)} seed 미완 (예: m={missing[:5]})"
    if a.check:
        return None, "완성"
    ms = list(range(M))
    get = lambda k: np.array([rows[m][0][k][rows[m][1]] for m in ms])
    X = np.stack([rows[m][0]["X"][rows[m][1]] for m in ms])
    F0, F1, g0, g1, nits, dmin = (get(k) for k in ("stress_raw", "stress_pol", "g_raw", "g_pol", "n_iter", "dmin"))
    seeds = get("seeds")

    iu = np.triu_indices(N, 1)
    s1 = np.zeros(iu[0].size); s2 = np.zeros(iu[0].size)
    for Xm in X:
        Y = Xm.astype(np.float64)
        dv = np.sqrt(((Y[iu[0]] - Y[iu[1]]) ** 2).sum(-1))
        s1 += dv; s2 += dv * dv
    mu = s1 / M
    var = np.maximum(s2 / M - mu * mu, 0.0)
    ok = mu > 0
    r = var[ok] / (mu[ok] ** 2)
    I = float(r.mean()); Svar = float(r.var())
    S_Delta = float(ref["S_Delta"]); s_Delta = float(ref["s_Delta"])
    eta0 = g0 / np.sqrt(S_Delta); eta1 = g1 / np.sqrt(S_Delta); chi = dmin / s_Delta
    hosts = sorted({str(q["host"]) for q in P})

    fn = os.path.join(a.art_dir, f"{name}__b{int(ref['batch'])}.npz")
    if os.path.exists(fn) and not a.force:
        raise FileExistsError(f"{fn} 이미 있음 (--force 로 덮어씀)")
    np.savez_compressed(
        fn, X=X, stress_raw=F0, stress_pol=F1, eta_raw=eta0, eta_pol=eta1,
        n_iter=nits, chi_coll=chi, mu_pair=mu.astype(np.float32),
        var_pair=var.astype(np.float32), S_Delta=S_Delta, s_Delta=s_Delta,
        N=N, E=int(ref["E"]), M=M, p=int(ref["p"]), batch=int(ref["batch"]), seeds=seeds,
        max_iter=int(ref["max_iter"]), eps=float(ref["eps"]), gtol=float(ref["gtol"]),
        path=str(ref["path"]), chunked=True, pair_moments_from="X_float32", hosts=",".join(hosts))
    row = dict(path=str(ref["path"]), N=N, E=int(ref["E"]), M=M, p=int(ref["p"]),
               batch=int(ref["batch"]), max_iter=int(ref["max_iter"]), eps=float(ref["eps"]),
               gtol=float(ref["gtol"]), status="ok", weighted=bool(ref["weighted"]),
               I=I, S=Svar, n_pair=int(ok.sum()), n_pair_excluded=int(ok.size - ok.sum()),
               S_Delta=S_Delta, s_Delta=s_Delta,
               eta_raw_med=float(np.median(eta0)), eta_pol_med=float(np.median(eta1)),
               eta_pol_max=float(eta1.max()),
               stress_drop_med=float(np.median((F0 - F1) / np.maximum(F0, 1e-300))),
               frac_maxiter=float((nits >= int(ref["max_iter"])).mean()),
               chi_min=float(chi.min()), chi_med=float(np.median(chi)),
               workers=int(max(int(q["workers"]) for q in P)),
               secs=round(float(sum(float(q["secs"]) for q in P)), 1),
               chunked=True, parts=len(P), hosts="+".join(hosts))
    return row, f"I={I:.4e} ({len(P)} parts, {'+'.join(hosts)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--part-dir", default="artifacts_v2/parts")
    ap.add_argument("--art-dir", default="artifacts_v2")
    ap.add_argument("--out", default="out/v2_chunk.csv")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="모인 정도만 보고")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    by = load_parts(a.part_dir, a.batch)
    names = a.names or sorted(by)
    new = []
    for n in names:
        if n not in by:
            print(f"{n}: part 없음"); continue
        row, msg = merge(n, by[n], a)
        print(f"{n}: {msg}", flush=True)
        if row:
            new.append(row)
    if new:
        prev = pd.read_csv(a.out) if os.path.exists(a.out) else pd.DataFrame()
        if len(prev):
            prev = prev[~prev["path"].isin([r["path"] for r in new])]
        pd.concat([prev, pd.DataFrame(new)], ignore_index=True).to_csv(a.out, index=False)
        print(f"→ {a.out}")


if __name__ == "__main__":
    main()
