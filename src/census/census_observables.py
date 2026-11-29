"""
census_observables.py — 84개 실제망의 관측량을 한 번에 뽑는다.

기존 run_nei_unified.py 의 로더(load_network, get_gcc)를 그대로 재사용하므로
망별 특수 규칙(가중치 정의, 좌표 기반 도로망, matrix-market 등)이 보존된다.

망마다 내는 것:
  I, S                    기존 관측량 (SMACOF 경로)
  I_lo, I_hi              M-부트스트랩 95% CI   <- 원고에 없는 유일한 불확실성
  n_basins, N_eff         basin 분할 (M 에서 포화하면 하한)
  between_fraction        sigma^2 중 basin-간 몫. 1.0 이면 순수 multistability
  lam_min, lam_zero_max   stress Hessian. lam_zero_max 는 수렴 진단
  ipr_min                 최저 soft mode 의 국소성
  frac_nonmin             종점 중 local minimum 이 아닌 비율

사용:
  python census_observables.py --roots "network repository" "icon Networks" \
      --out census_observables_node0.csv --num-shards 4 --shard-index 0
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_nei_unified as U                                   # 기존 로더 재사용

from nei_core import embed_ensemble, nei_bootstrap, nei_moments, shortest_path_matrix
from hessian_spectrum import soft_modes, stress_gradient
from basin_stats import run_dissimilarity

HESS_SUBSAMPLE = 8    # run 당 Hessian 은 비싸다. 부분표본으로 분포를 본다.

HESSIAN_N_MAX = 2500          # 그 위는 저모드만, 그것도 비싸면 건너뛴다

# 2026하반기 세트는 디렉터리 이름이 달라 detect_dataset_type 이 'generic' 으로 떨어진다.
# generic 로더는 숫자 세번째 열을 무조건 weight 로 읽는데, 원고 Methods 는 그 열이
# 간선 길이가 아닌 경우(retweet/email 의 unix timestamp, food web 의 탄소 flux)를
# 명시적으로 unweighted 로 처리한다. Table VI 의 l_uv 열이 그 판정 결과다.
# 여기서 그 판정을 그대로 복원한다: 2026H2 세트는 아래 예외만 가중, 나머지는 unweighted.
H2_WEIGHTED_KEEP = ("bio-SC-LC", "bio-DM-CX", "ia-primary-school",
                    "econ-mbeacxc", "econ-psmigr1")


def force_unweighted(path: str) -> bool:
    """2026하반기 세트에서 Table VI 가 l_uv = 1 로 표기한 망인가."""
    s = str(path)
    if "2026" not in s and "networks/" not in s.replace("\\", "/"):
        return False
    return not any(k in s for k in H2_WEIGHTED_KEEP)


def analyze(path, M=100, p=2, eps=1e-10, seed=42, hess_n_max=HESSIAN_N_MAX,
            n_max=6000, artifact_dir=None, max_iter=300):
    """
    한 망을 재고, **군집 판정은 하지 않는다.**

    이전 판은 cutoff = 10*sqrt(eps/lambda_min) 로 곧바로 군집을 지어 basin 수와
    between/total 을 냈다. 그 설계에는 두 가지 결함이 있었다.

      (1) cutoff 가 lambda_min 의 함수라 '곡률' 축과 '군집' 축이 독립이 아니다.
          Bangkok(lambda_min~6e-13) 의 cutoff 는 Delhi 보다 5.6e6 배 크다.
      (2) 모든 run 이 singleton 이면 within=0 이라 between/total=1 이 데이터와
          무관하게 성립한다. 반대로 전부 한 군집이면 0 이 성립한다. 두 극단 모두
          항등식이고, 이전 모형망 결과는 정확히 그 두 극단에 놓여 있었다.

    또한 sklearn 의 eps 는 F(X_hat)-F(X*) 의 상한이 아니라 상대 stress 개선량의
    정지 허용오차다. 따라서 sqrt(eps/lambda_min) 을 좌표 오차 반경으로 읽을 수 없다.

    그래서 여기서는 판정 대신 **재분석 재료**만 남긴다:
      Delta (M x M)  run 사이 상대 Frobenius 거리 — 어떤 cutoff 로든 나중에 군집화 가능
      stress, n_iter, max_iter 도달 여부, 투영 gradient norm — 정상성/수렴 진단
      부분표본의 lambda_min, lambda_min_rel, lam_zero_max
    군집화·안정성 plateau·재현성 검사는 별도 분석 단계에서 수행한다.
    """
    t0 = time.time()
    G_raw, meta = U.load_network(path)
    G = U.get_gcc(G_raw)
    N, E = G.number_of_nodes(), G.number_of_edges()
    if N > n_max:
        need = M * N * N * 8 / 2**30
        return dict(path=str(path), N=N, E=E,
                    status=f"skipped: N={N} > n_max={n_max} (앙상블 {need:.0f} GiB 필요)")

    w = meta.get("weight_for_nei", None)
    if w is not None and meta.get("dataset_type") == "generic" and force_unweighted(path):
        w = None
        meta["weight_definition"] = "unweighted (Table VI l_uv=1, 세번째 열이 간선 길이가 아님)"

    D = shortest_path_matrix(G, weight=w)
    dists, stress, coords = embed_ensemble(D, M=M, p=p, eps=eps, seed=seed,
                                           max_iter=max_iter, return_coords=True)
    n_iter = np.asarray(embed_ensemble.last_n_iter)
    max_iter = int(embed_ensemble.last_max_iter)
    I, S = nei_moments(dists)
    boot = nei_bootstrap(dists, B=1000, seed=seed)

    # run 사이 거리 — 군집화의 유일한 입력. 이것만 있으면 cutoff 를 나중에 바꿔 볼 수 있다.
    Delta = run_dissimilarity(dists)

    # 정상성 진단: 투영 gradient 는 모든 run 에서 싸게 잰다.
    pg = np.array([stress_gradient(coords[m], D)["proj_grad_norm"] for m in range(M)])

    # Hessian 은 부분표본에서만
    ss = np.linspace(0, M - 1, min(HESS_SUBSAMPLE, M)).astype(int)
    lam_min = np.full(ss.size, np.nan); lam_rel = np.full(ss.size, np.nan)
    lam_zero = np.full(ss.size, np.nan); ipr0 = np.full(ss.size, np.nan)
    if N <= hess_n_max:
        for a, m in enumerate(ss):
            r = soft_modes(coords[m], D, k_low=40)
            lam_min[a] = r["lam_min"]; lam_rel[a] = r["lam_min_rel"]
            lam_zero[a] = r["lam_zero_max"]; ipr0[a] = r["ipr"][0]

    if artifact_dir:
        os.makedirs(artifact_dir, exist_ok=True)
        tag = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(path).stem)[:80]
        np.savez_compressed(
            os.path.join(artifact_dir, f"{tag}.npz"),
            Delta=Delta.astype(np.float32), stress=stress, n_iter=n_iter,
            proj_grad=pg, hess_idx=ss, lam_min=lam_min, lam_min_rel=lam_rel,
            lam_zero_max=lam_zero, ipr0=ipr0,
            seed=seed, M=M, p=p, eps=eps, max_iter=max_iter, N=N, E=E,
            path=str(path),
        )

    off = Delta[np.triu_indices(M, 1)]
    return dict(
        path=str(path), N=N, E=E, weighted=bool(meta["weighted"]),
        weight_def=meta.get("weight_definition", "unweighted"),
        I=I, S=S, I_lo=boot["I_lo"], I_hi=boot["I_hi"],
        S_lo=boot["S_lo"], S_hi=boot["S_hi"],
        stress_mean=float(np.mean(stress)), stress_std=float(np.std(stress)),
        n_iter_med=float(np.median(n_iter)),
        frac_maxiter=float((n_iter >= max_iter).mean()),      # 예산 소진 비율
        proj_grad_med=float(np.median(pg)), proj_grad_max=float(pg.max()),
        lam_min_med=float(np.nanmedian(lam_min)),
        lam_min_rel_med=float(np.nanmedian(lam_rel)),
        lam_zero_max_med=float(np.nanmedian(lam_zero)),
        frac_negcurv=float(np.nanmean(lam_min < -1e-8)) if np.isfinite(lam_min).any() else np.nan,
        ipr0_med=float(np.nanmedian(ipr0)),
        delta_med=float(np.median(off)), delta_min=float(off.min()),
        delta_max=float(off.max()),
        elapsed=round(time.time() - t0, 1), status="ok",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="*", default=U.DEFAULT_ROOTS)
    ap.add_argument("--paths-file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ensemble-size", type=int, default=100)
    ap.add_argument("--dim", type=int, default=2)
    ap.add_argument("--eps", type=float, default=1e-10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--hess-n-max", type=int, default=HESSIAN_N_MAX)
    ap.add_argument("--n-max", type=int, default=6000)
    ap.add_argument("--resume", action="store_true",
                    help="기존 --out CSV 에 성공(ok/skipped)으로 기록된 망은 건너뛴다. "
                         "FAIL 은 다시 시도한다.")
    ap.add_argument("--artifact-dir", default="artifacts")
    ap.add_argument("--max-iter", type=int, default=300,
                    help="원고 프로토콜은 sklearn 기본값 300. 100%%가 예산소진이면 "
                         "'수렴' 주장이 성립하지 않으므로 늘려서 재측정할 것.")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    if a.paths_file:
        paths = [l.strip() for l in open(a.paths_file) if l.strip()]
    else:
        paths = U.filter_paths(U.scan_network_files(a.roots))
    # 파일 크기를 N 의 대리변수로 삼아 오름차순 정렬. 라운드로빈 샤딩과 합쳐지면
    # 4개 노드에 크기가 고르게 분배되고, 각 노드는 작은 망부터 끝낸다.
    paths = sorted(paths, key=lambda x: (os.path.getsize(x) if os.path.exists(x) else 0))
    paths = U.shard_list(paths, a.shard_index, a.num_shards)
    if a.limit:
        paths = paths[: a.limit]

    # ---- 이어받기 --------------------------------------------------------
    rows, done = [], set()
    if a.resume and os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        for _, r in prev.iterrows():
            st = str(r.get("status", ""))
            if st.startswith("skipped"):
                rows.append(r.to_dict()); done.add(str(r["path"])); continue
            if st == "ok":
                # 아티팩트(npz)가 있어야 나중에 군집화를 다시 할 수 있다.
                # 구버전 결과는 아티팩트가 없으므로 다시 계산한다.
                tag = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(str(r["path"])).stem)[:80]
                if os.path.exists(os.path.join(a.artifact_dir, tag + ".npz")):
                    rows.append(r.to_dict()); done.add(str(r["path"]))
        print(f"resume: {len(done)} networks already done in {a.out}", flush=True)

    todo = [x for x in paths if x not in done]
    print(f"{len(paths)} networks in shard {a.shard_index}/{a.num_shards} | "
          f"{len(todo)} to do -> {a.out}", flush=True)
    paths = todo
    for i, pth in enumerate(paths, 1):
        try:
            r = analyze(pth, M=a.ensemble_size, p=a.dim, eps=a.eps, seed=a.seed,
                        hess_n_max=a.hess_n_max, n_max=a.n_max,
                        artifact_dir=a.artifact_dir, max_iter=a.max_iter)
            if r.get("status", "").startswith("skipped"):
                print(f"[{i}/{len(paths)}] {Path(pth).name} {r['status']}", flush=True)
                rows.append(r); pd.DataFrame(rows).to_csv(a.out, index=False); continue
            print(f"[{i}/{len(paths)}] {Path(pth).name} N={r['N']} "
                  f"I={r['I']:.4e} lam_min={r['lam_min_med']:.2e} "
                  f"pgrad={r['proj_grad_med']:.1e} maxiter={r['frac_maxiter']:.0%} "
                  f"{r['elapsed']}s", flush=True)
        except Exception as e:
            r = dict(path=str(pth), status=f"FAIL: {e}")
            print(f"[{i}/{len(paths)}] {Path(pth).name} FAILED: {e}", flush=True)
            traceback.print_exc()
        rows.append(r)
        pd.DataFrame(rows).to_csv(a.out, index=False)      # 매 망마다 저장
    print("done ->", a.out, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
