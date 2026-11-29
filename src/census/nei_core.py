"""
nei_core.py — 공용 커널.

원고의 프로토콜을 그대로 재현한다: sklearn SMACOF, n_init=1(단일 uniform start),
eps 명시, M개 독립 초기화. 반환은 (M, N, N) 쌍거리 텐서 — 이게 SE(p) 불변량이라
이후 basin 분석에서 Procrustes 정렬이 필요 없다.

run_nei_unified.py 의 torch/Adam 경로와 달리 여기는 논문 본문이 기술한 SMACOF 경로다.
두 경로의 초기화 분포가 다르다는 점에 주의:
  - sklearn SMACOF : uniform on [0,1]^{N x p}   <- 논문 Eq.(16)의 Omega_0 와 일치
  - run_nei_unified: torch.randn (Gaussian)      <- Omega_0 정의와 불일치
Eq.(16)의 occupancy measure는 초기화 분포에 대해 정의되므로, basin 통계는
반드시 SMACOF 경로에서 뽑아야 한다.
"""
from __future__ import annotations

import numpy as np
from sklearn.manifold import smacof

P_ZERO_MODES = lambda p: p * (p + 1) // 2   # 병진 p개 + 회전 p(p-1)/2개


# --------------------------------------------------------------------------
# 임베딩 앙상블
# --------------------------------------------------------------------------
def embed_ensemble(D, M=100, p=2, eps=1e-10, max_iter=300, seed=42,
                   return_coords=False):
    """M개의 독립 단일-start SMACOF. (M,N,N) 쌍거리, 필요시 (M,N,p) 좌표도 반환."""
    D = np.asarray(D, dtype=np.float64)
    N = D.shape[0]
    dists = np.empty((M, N, N), dtype=np.float64)
    coords = np.empty((M, N, p), dtype=np.float64) if return_coords else None
    stresses = np.empty(M)
    n_iters = np.empty(M, dtype=int)

    for m in range(M):
        X, stress, nit = smacof(
            D, n_components=p, n_init=1, max_iter=max_iter,
            eps=eps, random_state=seed + m, normalized_stress=False, n_jobs=1,
            return_n_iter=True,
        )
        n_iters[m] = nit
        X = X - X.mean(axis=0, keepdims=True)
        dists[m] = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
        stresses[m] = stress
        if return_coords:
            coords[m] = X

    # n_iter 가 max_iter 에 닿았으면 수렴이 아니라 예산 소진이다. 반드시 기록한다.
    embed_ensemble.last_n_iter = n_iters
    embed_ensemble.last_max_iter = max_iter
    return (dists, stresses, coords) if return_coords else (dists, stresses)


# --------------------------------------------------------------------------
# NEI 1차/2차 모멘트  (run_nei_unified.compute_nei_summary 와 동일 정의)
# --------------------------------------------------------------------------
def nei_moments(dists, eps=1e-12, return_pairs=False):
    """I = <r_ij>, S = <(r_ij - I)^2>, r_ij = sigma_ij^2 / dbar_ij^2, dbar_ij>0 인 쌍만."""
    dbar = dists.mean(axis=0)
    sig2 = dists.var(axis=0, ddof=0)
    iu = np.triu_indices(dbar.shape[0], k=1)
    dbar_p, sig2_p = dbar[iu], sig2[iu]
    keep = dbar_p > eps                       # 논문의 admissible set P_+
    r = sig2_p[keep] / dbar_p[keep] ** 2
    I = float(r.mean())
    S = float(((r - I) ** 2).mean())
    if return_pairs:
        return I, S, r, keep, iu
    return I, S


# --------------------------------------------------------------------------
# M-앙상블 부트스트랩 — 이게 원고에 빠진 유일한 불확실성이다
# --------------------------------------------------------------------------
def nei_bootstrap(dists, B=2000, eps=1e-12, seed=0, ci=95):
    """
    M개 임베딩을 재표집해 I, S 의 CI를 낸다.

    영모형 앙상블에 대한 z-score가 아니다. '한 네트워크 안에서 초기조건을 바꿨을 때
    결과가 얼마나 일관적인가' 라는 관측량 자체의 표집오차다 — M=100 이 유한하기
    때문에 생기는 오차이고, 논문이 보고하는 모든 I 값이 이걸 달고 있어야 한다.
    """
    rng = np.random.default_rng(seed)
    M = dists.shape[0]
    Ib = np.empty(B); Sb = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, M, size=M)
        Ib[b], Sb[b] = nei_moments(dists[idx], eps=eps)
    lo, hi = (100 - ci) / 2, 100 - (100 - ci) / 2
    return {
        "I_lo": float(np.percentile(Ib, lo)), "I_hi": float(np.percentile(Ib, hi)),
        "S_lo": float(np.percentile(Sb, lo)), "S_hi": float(np.percentile(Sb, hi)),
        "I_boot": Ib, "S_boot": Sb,
    }


def shortest_path_matrix(G, weight=None):
    import networkx as nx
    D = np.asarray(nx.floyd_warshall_numpy(G, weight=weight), dtype=np.float64)
    if not np.isfinite(D).all():
        raise ValueError("shortest-path matrix has inf; graph is disconnected")
    return D
