"""
basin_stats.py — Eq.(16)-(19) 를 실측한다. 제목의 'multistability' 가 여기 걸려 있다.

원고는 P_gamma, N_eff, Delta 를 정의만 해놓고 M=100 run 에서 한 번도 추정하지 않는다.
그래서 p.1 에 "NEI alone is not a count of minima" 라고 스스로 못박아 두고도 제목은
structural multistability 를 주장하는 모순이 남아 있다. 아래를 돌리면 그 모순이 없어진다.

핵심 관찰: 쌍거리 행렬 D^(m) 은 이미 SE(p) 불변량이다. Procrustes 정렬이 필요 없고,
run 사이 거리를 그냥 Frobenius 로 재면 된다.

임계값을 임의로 잡지 않는다. 원고 자신의 오차한계

        ||X_hat - X*|| = O( sqrt(eps / lambda_min) )

가 intra-basin 반경이므로, 이걸 그대로 clustering cutoff 로 쓴다. 물리에서 유도된
cutoff 라 'threshold 를 왜 그렇게 잡았나' 라는 질문이 사라진다.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


# --------------------------------------------------------------------------
def run_dissimilarity(dists, chunk=200_000):
    """
    run m, m' 사이의 상대 Frobenius 거리. (M,M) 대칭행렬.

    소박하게 V[:,None,:] - V[None,:,:] 를 쓰면 (M,M,npairs) 를 잡는다.
    N=2640 이면 그것만 260 GiB 다. Gram 항등식

        ||v_m - v_m'||^2 = |v_m|^2 + |v_m'|^2 - 2 <v_m, v_m'>

    으로 바꾸고 쌍을 청크로 흘리면 메모리가 (M, chunk) 로 떨어진다.
    """
    M, N, _ = dists.shape
    iu = np.triu_indices(N, k=1)
    n_pairs = iu[0].size

    sq = np.zeros(M)
    gram = np.zeros((M, M))
    scale2 = 0.0
    for a in range(0, n_pairs, chunk):
        b = min(a + chunk, n_pairs)
        Vc = np.asarray(dists[:, iu[0][a:b], iu[1][a:b]], dtype=np.float64)
        sq += np.einsum("mp,mp->m", Vc, Vc)
        gram += Vc @ Vc.T
        scale2 += float((Vc.mean(axis=0) ** 2).sum())
        del Vc

    d2 = sq[:, None] + sq[None, :] - 2.0 * gram
    np.maximum(d2, 0.0, out=d2)
    G = np.sqrt(d2) / max(np.sqrt(scale2), 1e-300)
    np.fill_diagonal(G, 0.0)
    return G


def intra_basin_radius(eps, lam_min, n_pairs, fallback=1e-6):
    """
    원고의 O(sqrt(eps/lambda_min)) 를 run_dissimilarity 와 같은 스케일로 환산한 cutoff.
    보수적으로 안전계수 10 (같은 basin 을 쪼개는 쪽보다 합치는 쪽이 안전).

    lam_min <= 0 이면 그 배치는 local minimum 이 아니다 (saddle 또는 미수렴).
    그 경우 물리 cutoff 가 정의되지 않으므로 fallback 을 쓰고 반드시 플래그를 세운다.
    """
    if not np.isfinite(lam_min) or lam_min <= 0:
        return fallback, False
    return 10.0 * np.sqrt(max(eps, 0.0) / lam_min) * np.sqrt(n_pairs), True


def nonminimum_fraction(coords, Delta, n_check=None, tol=-1e-8):
    """
    M개 종점 중 몇 개가 실제로 local minimum 이 아닌가 (Hessian 에 음의 고유값).

    논문은 basin 언어를 쓰는데, 종점이 saddle 이면 'basin representative' 라는 말이
    성립하지 않는다. 먼저 재야 하는 숫자다.
    """
    from hessian_spectrum import soft_modes
    M = coords.shape[0] if n_check is None else min(n_check, coords.shape[0])
    bad = 0
    lams = []
    for m in range(M):
        r = soft_modes(coords[m], Delta, k_low=4)
        lams.append(r["lam_min"])
        if r["lam_min"] < tol:
            bad += 1
    return {"frac_nonmin": bad / M, "lam_min_all": np.array(lams), "n_checked": M}


def basin_partition(dists, cutoff, lam_min=None, lam_floppy=1e-8):
    """
    average-linkage 로 basin 라벨. 반환 (labels, P_gamma, N_eff, info).

    cutoff 는 물리 cutoff 10*sqrt(eps/lambda_min) 를 그대로 쓴다. 격자처럼 진짜로
    단일 basin 인 경우 run 간 dissimilarity 자체가 cutoff 보다 훨씬 작아서
    올바르게 하나로 합쳐지므로, 여기에 손을 대면 안 된다.

    다만 lambda_min -> 0 인 floppy 배치에서는 cutoff 가 발산해 '한 basin' 이
    자명하게 나온다. 그건 basin 이 하나라는 뜻이 아니라 cutoff 가 무의미해졌다는
    뜻이므로 플래그만 세우고, 판정은 lam_min 과 함께 사후에 한다.
    """
    G = run_dissimilarity(dists)
    iu = np.triu_indices(G.shape[0], k=1)
    off = G[iu] if G.shape[0] > 1 else np.array([0.0])

    Z = linkage(squareform(G, checks=False), method="average")
    labels = fcluster(Z, t=cutoff, criterion="distance")
    _, counts = np.unique(labels, return_counts=True)
    P = counts / counts.sum()
    H = -np.sum(P * np.log(P))

    floppy = (lam_min is not None) and np.isfinite(lam_min) and (0 < lam_min < lam_floppy)
    info = {
        "cutoff_used": float(cutoff),
        "median_dissim": float(np.median(off)),
        "max_dissim": float(off.max()),
        # cutoff 가 모든 run 간 거리를 덮어버렸는가 = 단일 basin 판정이 자명해졌는가
        "cutoff_covers_all": bool(cutoff > off.max()),
        # 그 자명함이 floppy mode 때문인가 (진짜 강체성 때문이 아니라)
        "floppy": bool(floppy),
    }
    return labels, P, float(np.exp(H)), info


# --------------------------------------------------------------------------
def variance_decomposition(dists, labels, eps=1e-12):
    """
    sigma^2_ij 를 basin-간 / basin-내로 정확히 쪼갠다.

        sigma^2_ij = sum_gamma P_gamma (mu_ij^gamma - mu_ij)^2   <- between, 진짜 multistability
                   + sum_gamma P_gamma  var_ij^gamma             <- within,  수렴 잔차

    between/total 이 1에 가까우면 NEI 는 순수하게 다중 basin 구조를 재고 있는 것이고,
    그때 비로소 제목의 multistability 가 근거를 갖는다. 0.5 근처면 절반은 수렴 잔차다.
    """
    M, N, _ = dists.shape
    iu = np.triu_indices(N, k=1)
    V = dists[:, iu[0], iu[1]]
    mu = V.mean(axis=0)
    tot = V.var(axis=0, ddof=0)

    between = np.zeros_like(mu); within = np.zeros_like(mu)
    for g in np.unique(labels):
        sel = labels == g
        Pg = sel.mean()
        mug = V[sel].mean(axis=0)
        between += Pg * (mug - mu) ** 2
        within += Pg * V[sel].var(axis=0, ddof=0)

    keep = mu > eps
    r_tot = tot[keep] / mu[keep] ** 2
    return {
        "I_total": float(r_tot.mean()),
        "I_between": float((between[keep] / mu[keep] ** 2).mean()),
        "I_within": float((within[keep] / mu[keep] ** 2).mean()),
        "between_fraction": float(between[keep].sum() / max(tot[keep].sum(), 1e-300)),
        "mu": mu, "tot": tot, "between": between, "keep": keep,
    }


def check_eq19(dists, labels, eps=1e-12):
    """
    2-basin 인 망에서 Eq.(19)  sigma^2_ij = P(1-P) Delta_ij^2  를 직접 검증.
    반환 R^2 가 1에 가까우면 해석식이 장식이 아니라 예측이 된다.
    """
    g = np.unique(labels)
    if g.size != 2:
        return None
    M, N, _ = dists.shape
    iu = np.triu_indices(N, k=1)
    V = dists[:, iu[0], iu[1]]
    a, b = labels == g[0], labels == g[1]
    P = a.mean()
    mu_a, mu_b = V[a].mean(axis=0), V[b].mean(axis=0)
    pred = P * (1 - P) * (mu_a - mu_b) ** 2
    obs = V.var(axis=0, ddof=0)
    ss_res = np.sum((obs - pred) ** 2)
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    return {"P": float(P), "R2": float(1 - ss_res / max(ss_tot, 1e-300)),
            "pred": pred, "obs": obs}


# --------------------------------------------------------------------------
def solidity_report(dists, labels, P, N_eff):
    """
    'solidity' 가 이름값을 하게 만드는 분해.

    Sigma = 1/I 는 격자에서 I->0 이라 발산한다 — 역수 하나로는 제목을 못 버틴다.
    대신 I 를 두 인자로 쪼개서 보고하면 Sigma 가 무엇의 연속 대리변수인지가 확정된다:

        I  ~  (occupancy factor)  x  (geometric separation)^2 / dbar^2

    그리고 다음 두 극한을 실측으로 보이면 된다:
        N_eff -> 1  <=>  I -> 0  <=>  Sigma -> inf   (유일 임베딩, 격자)
        N_eff  >> 1                                   (거친 landscape, ER)

    발산이 싫으면 유계 변형 Sigma_tilde = 1/(1+I) in (0,1] 을 같이 보고할 것.
    """
    occ = float(1.0 - np.sum(P ** 2))               # 1 - sum P^2, 2-basin 에서 2P(1-P)
    dec = variance_decomposition(dists, labels)
    I = dec["I_total"]
    return {
        "n_basins": int(len(P)),
        "N_eff": N_eff,
        "occupancy_factor": occ,
        "I": I,
        "Sigma": float(1.0 / I) if I > 0 else np.inf,
        "Sigma_bounded": float(1.0 / (1.0 + I)),
        "between_fraction": dec["between_fraction"],
        # I 중 basin 다중성이 설명하는 몫. 제목이 요구하는 바로 그 숫자다.
        "I_between": dec["I_between"],
    }


# --------------------------------------------------------------------------
if __name__ == "__main__":
    import networkx as nx
    from nei_core import embed_ensemble, nei_moments, shortest_path_matrix
    from hessian_spectrum import soft_modes

    EPS = 1e-10
    for name, G in [("1D ring (k=8)", nx.circulant_graph(60, [1, 2, 3, 4])),
                    ("2D grid 8x8",   nx.grid_2d_graph(8, 8)),
                    ("ER <k>=8",      nx.gnm_random_graph(60, 240, seed=1)),
                    ("BA m=4",        nx.barabasi_albert_graph(60, 4, seed=1))]:
        G = nx.convert_node_labels_to_integers(G)
        D = shortest_path_matrix(G)
        dists, stress, coords = embed_ensemble(D, M=60, p=2, eps=EPS, return_coords=True)
        I, S = nei_moments(dists)
        sm = soft_modes(coords[0], D)
        n_pairs = D.shape[0] * (D.shape[0] - 1) // 2
        nm = nonminimum_fraction(coords, D, n_check=10)
        cut, physical = intra_basin_radius(EPS, sm["lam_min"], n_pairs)
        labels, P, N_eff, cinfo = basin_partition(dists, cutoff=cut, lam_min=sm["lam_min"])
        rep = solidity_report(dists, labels, P, N_eff)
        eq19 = check_eq19(dists, labels)
        sat = "= M (포화)" if rep["n_basins"] == dists.shape[0] else ""
        print(f"{name:16s} I={I:.3e}  lam_min={sm['lam_min']:+.2e}"
              f"{'' if physical else ' (!최소점아님)'}  "
              f"nonmin={nm['frac_nonmin']:.0%}  "
              f"basins={rep['n_basins']:3d}{sat:9s}  "
              f"between/total={rep['between_fraction']:.3f}"
              + (f"  Eq19 R2={eq19['R2']:.4f}" if eq19 else ""))
