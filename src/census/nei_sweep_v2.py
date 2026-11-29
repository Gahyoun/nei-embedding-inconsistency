#!/usr/bin/env python3
"""nei_sweep_v2.py — 논문용 corrected rerun.

legacy sweep 과 무엇이 다른가
-----------------------------
1. polish. SMACOF 는 상대 stress 개선량으로 멈추므로 stationary point 가 아니다.
   각 terminal 을 L-BFGS 로 밀어 넣고 거기서 측정한다. SMACOF 의 max_iter 를
   키우는 대신 polish 가 수렴을 마무리하므로 전체 비용이 싸다.
2. 쌍별 표준화. NEI = mean_a Var_m[d_a] / dbar_a^2 를 스트리밍 누적으로 계산한다.
   (M,N,N) 을 메모리에 올리지 않는다.
3. gate. eta_g = ||g||/sqrt(S_Delta), chi_coll = min d_ij / s_Delta, iteration cap.
   무차원이며 사후 계산 가능하도록 S_Delta, s_Delta 를 저장한다.
4. 좌표 저장. X^(m) 을 float32 로 남긴다. D 는 X 에서 재계산되므로 (M,N,N) 을
   저장할 이유가 없다.
5. run 병렬. run 은 서로 독립이므로 코어로 나눈다. 이것이 M=500 을 가능하게 한다.
6. 독립 batch. seed 블록을 분리해 두 번 돌리면 class 재현성을 물을 수 있다.
"""
from __future__ import annotations

import argparse, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import run_nei_unified as U
from nei_core import shortest_path_matrix
from census_observables import force_unweighted
from sklearn.manifold import smacof
from scipy.optimize import minimize

_G = {}


def _stress_grad(x, Delta, n, p):
    X = x.reshape(n, p)
    diff = X[:, None, :] - X[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    np.fill_diagonal(d, 1.0)
    r = d - Delta
    np.fill_diagonal(r, 0.0)
    F = 0.5 * float((r ** 2).sum())
    w = r / d
    np.fill_diagonal(w, 0.0)
    return F, ((w[:, :, None] * diff).sum(1)).ravel()


def _init(Delta, p, max_iter, eps, gtol):
    _G.update(Delta=Delta, p=p, max_iter=max_iter, eps=eps, gtol=gtol,
              n=Delta.shape[0])


def _one_run(seed):
    """한 run: SMACOF -> polish. 좌표, stress, gradient norm, 최소쌍거리를 돌려준다."""
    Delta, p, n = _G["Delta"], _G["p"], _G["n"]
    Y, st, nit = smacof(Delta, n_components=p, n_init=1, max_iter=_G["max_iter"],
                        eps=_G["eps"], random_state=seed, normalized_stress=False,
                        n_jobs=1, return_n_iter=True)
    F0, g0 = _stress_grad(Y.ravel(), Delta, n, p)
    res = minimize(_stress_grad, Y.ravel(), args=(Delta, n, p), jac=True,
                   method="L-BFGS-B",
                   options=dict(maxiter=100000, ftol=1e-18, gtol=_G["gtol"]))
    X = res.x.reshape(n, p)
    X -= X.mean(0, keepdims=True)
    F1, g1 = _stress_grad(res.x, Delta, n, p)
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(n, 1)
    dv = d[iu]
    return (X.astype(np.float32), float(F0), float(F1),
            float(np.linalg.norm(g0)), float(np.linalg.norm(g1)),
            int(nit), float(dv.min()), dv)


def analyze(path, M, p, batch, max_iter, eps, gtol, workers, art_dir, n_max):
    t0 = time.time()
    G_raw, meta = U.load_network(path)
    G = U.get_gcc(G_raw)
    N, E = G.number_of_nodes(), G.number_of_edges()
    base = dict(path=str(path), N=N, E=E, M=M, p=p, batch=batch,
                max_iter=max_iter, eps=eps, gtol=gtol)
    if N < 20:
        return {**base, "status": f"skipped: N={N} < 20"}
    if N > n_max:
        return {**base, "status": f"skipped: N={N} > n_max={n_max}"}

    w = meta.get("weight_for_nei", None)
    if w is not None and meta.get("dataset_type") == "generic" and force_unweighted(path):
        w = None
    Delta = shortest_path_matrix(G, weight=w)
    if not np.all(np.isfinite(Delta)):
        return {**base, "status": "FAIL: 비연결"}

    iu = np.triu_indices(N, 1)
    dv = Delta[iu]
    S_Delta = float((dv ** 2).sum())            # eta_g 의 분모
    s_Delta = float(np.sqrt((dv ** 2).mean()))  # chi_coll 의 분모
    npair = dv.size

    # 각 worker 가 Delta, d, diff 를 들고 있으므로 N^2 에 비례해 메모리를 먹는다.
    per_worker = 4.0 * N * N * 8
    wk = max(1, min(workers, int(60e9 / per_worker)))
    seeds = [10_000_000 * batch + 1000 + m for m in range(M)]
    # 쌍별 1·2차 모먼트를 스트리밍으로 누적한다. (M,N,N) 을 올리지 않는다.
    s1 = np.zeros(npair); s2 = np.zeros(npair)
    Xs = np.empty((M, N, p), dtype=np.float32)
    F0s = np.empty(M); F1s = np.empty(M)
    g0s = np.empty(M); g1s = np.empty(M); nits = np.empty(M, int); dmin = np.empty(M)

    with ProcessPoolExecutor(max_workers=wk,
                             initializer=_init,
                             initargs=(Delta, p, max_iter, eps, gtol)) as ex:
        for m, out in enumerate(ex.map(_one_run, seeds, chunksize=1)):
            X, F0, F1, g0, g1, nit, dm, dvec = out
            Xs[m] = X; F0s[m] = F0; F1s[m] = F1
            g0s[m] = g0; g1s[m] = g1; nits[m] = nit; dmin[m] = dm
            s1 += dvec; s2 += dvec * dvec

    mu = s1 / M
    var = np.maximum(s2 / M - mu * mu, 0.0)
    ok = mu > 0
    r = var[ok] / (mu[ok] ** 2)
    I = float(r.mean()); Svar = float(r.var())
    # M-level bootstrap 은 좌표에서 다시 뽑아야 하므로 여기서는 쌍별 CI 대신
    # run 재표본 부트스트랩을 별도 단계로 미룬다. 대신 표준오차 대용을 남긴다.
    eta0 = g0s / np.sqrt(S_Delta); eta1 = g1s / np.sqrt(S_Delta)
    chi = dmin / s_Delta

    name = os.path.basename(str(path)).rsplit(".", 1)[0]
    os.makedirs(art_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(art_dir, f"{name}__b{batch}.npz"),
        X=Xs, stress_raw=F0s, stress_pol=F1s, eta_raw=eta0, eta_pol=eta1,
        n_iter=nits, chi_coll=chi, mu_pair=mu.astype(np.float32),
        var_pair=var.astype(np.float32), S_Delta=S_Delta, s_Delta=s_Delta,
        N=N, E=E, M=M, p=p, batch=batch, seeds=np.array(seeds),
        max_iter=max_iter, eps=eps, gtol=gtol, path=str(path))

    return {**base, "status": "ok",
            "weighted": w is not None,
            "I": I, "S": Svar,
            "n_pair": int(ok.sum()), "n_pair_excluded": int(npair - ok.sum()),
            "S_Delta": S_Delta, "s_Delta": s_Delta,
            "eta_raw_med": float(np.median(eta0)), "eta_pol_med": float(np.median(eta1)),
            "eta_pol_max": float(eta1.max()),
            "stress_drop_med": float(np.median((F0s - F1s) / np.maximum(F0s, 1e-300))),
            "frac_maxiter": float((nits >= max_iter).mean()),
            "chi_min": float(chi.min()), "chi_med": float(np.median(chi)),
            "workers": wk, "secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--art-dir", default="artifacts_v2")
    ap.add_argument("-M", type=int, default=500)
    ap.add_argument("-p", type=int, default=2)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--eps", type=float, default=1e-10)
    ap.add_argument("--gtol", type=float, default=1e-12)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--n-max", type=int, default=8000)
    ap.add_argument("--n-cap", type=int, default=None, help="이 크기 이하만 처리")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    paths = [l.strip() for l in open(a.paths_file) if l.strip()]
    paths = sorted(paths, key=lambda x: os.path.getsize(x) if os.path.exists(x) else 0)
    paths = paths[a.shard_index::a.num_shards]

    rows, done = [], set()
    if a.resume and os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        for _, r in prev.iterrows():
            if str(r.get("status", "")).startswith(("ok", "skipped")):
                rows.append(r.to_dict()); done.add(str(r["path"]))
    todo = [x for x in paths if x not in done]
    print(f"shard {a.shard_index}/{a.num_shards} | {len(todo)} to do | M={a.M} "
          f"batch={a.batch} workers={a.workers}", flush=True)
    for i, pth in enumerate(todo, 1):
        try:
            r = analyze(pth, a.M, a.p, a.batch, a.max_iter, a.eps, a.gtol,
                        a.workers, a.art_dir, a.n_max)
        except Exception as e:
            r = dict(path=str(pth), status=f"FAIL: {type(e).__name__}: {e}")
            traceback.print_exc()
        rows.append(r); pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"[{i}/{len(todo)}] {os.path.basename(str(pth))[:40]:<42} "
              f"N={r.get('N','?'):>5} I={r.get('I',float('nan')):.4e} "
              f"eta {r.get('eta_raw_med',float('nan')):.1e}->{r.get('eta_pol_med',float('nan')):.1e} "
              f"{r.get('secs',0)}s {r.get('status','?')[:24]}", flush=True)
    print(f"done -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
