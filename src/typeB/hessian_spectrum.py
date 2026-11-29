"""
hessian_spectrum.py — stress Hessian 의 soft-mode 스펙트럼.

원고에 이미 ||X_hat - X*|| = O(sqrt(eps/lambda_min)) 이라고 써놓고 lambda_min 을
재지 않는다. 그걸 재면 rigidity 인용(Maxwell, Whiteley, Streinu)이 은유에서
정량으로 승격되고, Stillinger/Debenedetti landscape 인용도 장식이 아니게 된다.

--------------------------------------------------------------------------
유도
--------------------------------------------------------------------------
    F(X) = sum_{i<j} w_ij (delta_ij - d_ij)^2 ,   d_ij = |x_i - x_j| ,  u_ij = (x_i-x_j)/d_ij

    B_ij = 2 w_ij [ u u^T + (1 - delta_ij/d_ij) (I_p - u u^T) ]        (p x p)

    H_ii = sum_{j != i} B_ij ,   H_ij = -B_ij   (i != j)

즉 H 는 p x p 블록을 weight 로 갖는 그래프 Laplacian 이다. 두 가지가 따라온다.

1) 잔차가 0인 극한 (delta_ij = d_ij) 에서 B_ij = 2 w u u^T 이므로

        H = 2 R^T W R ,    R = rigidity matrix

   가 성립한다. 다만 여기서 R 은 **원래 네트워크 간선이 아니라 모든 노드쌍**의
   rigidity matrix 다. stress 가 shortest-path dissimilarity 를 전 쌍에 걸어놓기
   때문이다. 따라서 '원 네트워크가 sparse 하니 Maxwell-underconstrained' 라는
   추론은 성립하지 않는다 — complete framework 는 N > p+1 에서 generically rigid 다.
   유한 잔차에서는 prestress / geometric-stiffness 항이 추가되고, soft 또는 음의
   모드는 그 항과 기하학적 퇴화에서 나올 수 있다 (Connelly-Whiteley, 2nd-order
   rigidity and prestress stability). 그러므로 lambda_min ~ 0 은
   'near-zero projected curvature mode' 까지만 말하고, floppy manifold 주장은
   soft eigenvector 방향 continuation 으로 실제 저에너지 경로를 확인한 뒤에 한다.

2) 병진 p 개는 어느 배치에서나 정확한 zero mode 다 (F 가 좌표 차이에만 의존).
   회전 p(p-1)/2 개는 **정상점에서만** zero mode 다: 궤도를 따라 F 는 상수지만
   v^T H v = -grad F . X''(0) 이므로 grad F != 0 이면 0 이 아니다.
   그래서 투영 gradient norm 을 따로 기록하고, 그게 충분히 작을 때만 정상점으로 본다.

--------------------------------------------------------------------------
측정할 것
--------------------------------------------------------------------------
  * lambda_min      : 원고의 오차한계에 직접 들어가는 양. eps=1e-10 에서 intra-basin
                      반경 sqrt(eps/lambda_min) 이 실제로 얼마인지 확정된다.
  * D(lambda)       : 저주파 모드 밀도. I 와의 상관이 이 논문의 물리다.
  * 참여율 (IPR)    : soft mode 가 국소적인가 확장되어 있는가.
                      국소적이면 NEI-node/edge (Appendix A) 와 직접 연결된다.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigsh


# --------------------------------------------------------------------------
def stress_hessian_dense(X, Delta, W=None):
    """(N*p, N*p) 밀집 Hessian. N <= ~2000 (p=2 기준 4000^2) 까지 현실적."""
    X = np.asarray(X, float); Delta = np.asarray(Delta, float)
    N, p = X.shape
    if W is None:
        W = np.ones((N, N)); np.fill_diagonal(W, 0.0)

    diff = X[:, None, :] - X[None, :, :]                # (N,N,p)
    d = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(d, 1.0)                            # 0나눗셈 방지, 대각은 뒤에서 제외
    U = diff / d[..., None]                             # (N,N,p) 단위벡터
    c = 1.0 - Delta / d                                 # (1 - delta/d)
    np.fill_diagonal(c, 0.0)

    H = np.zeros((N, p, N, p))
    # B_ij = 2 w [ (1-c) uu^T + c I ]   <- uu^T 계수는 1-c 가 아니라 1, 재정리하면 아래
    #   uu^T + c (I - uu^T) = c I + (1-c) uu^T
    uu = U[..., :, None] * U[..., None, :]              # (N,N,p,p)
    B = 2.0 * W[..., None, None] * (
        c[..., None, None] * np.eye(p) + (1.0 - c)[..., None, None] * uu
    )
    iu = np.arange(N)
    B[iu, iu] = 0.0

    for a in range(p):
        for b in range(p):
            H[:, a, :, b] = -B[:, :, a, b]
            H[iu, a, iu, b] = B[:, :, a, b].sum(axis=1)
    return H.reshape(N * p, N * p)


def _hessian_matvec_factory(X, Delta, W=None):
    """H @ v 를 O(N^2 p) 로. 밀집 H 를 만들지 않아 큰 망에서도 저모드만 뽑을 수 있다."""
    X = np.asarray(X, float); Delta = np.asarray(Delta, float)
    N, p = X.shape
    if W is None:
        W = np.ones((N, N)); np.fill_diagonal(W, 0.0)
    diff = X[:, None, :] - X[None, :, :]
    d = np.linalg.norm(diff, axis=-1); np.fill_diagonal(d, 1.0)
    U = diff / d[..., None]
    c = 1.0 - Delta / d; np.fill_diagonal(c, 0.0)
    two_w = 2.0 * W; np.fill_diagonal(two_w, 0.0)

    def mv(v):
        V = v.reshape(N, p)
        Z = V[:, None, :] - V[None, :, :]               # (N,N,p)
        s = np.einsum("ijk,ijk->ij", U, Z)              # u . z
        BZ = two_w[..., None] * (c[..., None] * Z + (1.0 - c)[..., None] * s[..., None] * U)
        return BZ.sum(axis=1).ravel()

    return LinearOperator((N * p, N * p), matvec=mv, dtype=float)


# --------------------------------------------------------------------------
def rigid_motion_basis(X):
    """
    강체 운동 접선공간의 정규직교 기저. 병진 p 개 + 회전 p(p-1)/2 개.

    병진은 어느 배치에서나 정확한 zero mode 다 (F 가 좌표 차이에만 의존).
    회전은 F 가 SE(p) 불변이라 궤도를 따라 F 가 상수지만, Hessian 의 zero mode 가
    되는 것은 정상점에서다. 비정상점에서는 v^T H v = -grad F . X''(0) 이 남는다.
    그래서 이 기저는 '투영해서 빼는 방향' 이지 '0 이라고 가정하는 방향' 이 아니다.
    """
    N, p = X.shape
    cols = []
    for a in range(p):                                  # 병진
        T = np.zeros((N, p)); T[:, a] = 1.0
        cols.append(T.ravel())
    for a in range(p):                                  # 회전 (생성자 A_ab)
        for b in range(a + 1, p):
            R = np.zeros((N, p))
            R[:, a] = -X[:, b]; R[:, b] = X[:, a]
            cols.append(R.ravel())
    B = np.stack(cols, axis=1)
    Q, _ = np.linalg.qr(B)
    return Q


def stress_gradient(X, Delta, W=None):
    """grad F. 강체 방향을 투영해 뺀 norm 이 정상성 진단이다."""
    X = np.asarray(X, float); Delta = np.asarray(Delta, float)
    N, p = X.shape
    if W is None:
        W = np.ones((N, N)); np.fill_diagonal(W, 0.0)
    diff = X[:, None, :] - X[None, :, :]
    d = np.linalg.norm(diff, axis=-1); np.fill_diagonal(d, 1.0)
    U = diff / d[..., None]
    c = d - Delta; np.fill_diagonal(c, 0.0)
    g = 2.0 * np.einsum("ij,ij,ijk->ik", W, c, U)
    Q = rigid_motion_basis(X)
    gv = g.ravel()
    gp = gv - Q @ (Q.T @ gv)
    return {"grad_norm": float(np.linalg.norm(gv)),
            "proj_grad_norm": float(np.linalg.norm(gp))}


def soft_modes(X, Delta, W=None, k_low=40, dense_cutoff=1500):
    """
    저주파 스펙트럼. 반환:
      lam_all  : zero mode 를 제외한 오름차순 고유값 (dense 일 때 전체, 아니면 k_low개)
      lam_min  : 첫 비영 고유값
      ipr      : 각 저모드의 inverse participation ratio (1/N ~ 확장, ~1 이면 국소)
    """
    N, p = X.shape
    nz = p * (p + 1) // 2                                # zero mode 개수

    if N <= dense_cutoff:
        H = stress_hessian_dense(X, Delta, W)
        lam, vec = eigh(H)
    else:
        op = _hessian_matvec_factory(X, Delta, W)
        lam, vec = eigsh(op, k=nz + k_low, which="SA", tol=1e-8)
        order = np.argsort(lam); lam, vec = lam[order], vec[:, order]

    lam_nz, vec_nz = lam[nz:], vec[:, nz:]
    # 무차원 상대 spectral gap: lambda_min 은 N 과 Hessian 전체 스케일에 의존하므로
    # 망 사이 비교에는 평균 곡률로 나눈 값을 함께 봐야 한다.
    pos = lam_nz[lam_nz > 0]
    lam_scale = float(pos.mean()) if pos.size else np.nan
    # 모드별 IPR: 노드 단위 진폭^2 을 정규화해 4승합
    amp = (vec_nz.reshape(N, p, -1) ** 2).sum(axis=1)    # (N, nmodes)
    amp = amp / amp.sum(axis=0, keepdims=True)
    ipr = (amp ** 2).sum(axis=0)

    return {
        "lam": lam_nz,
        "lam_min": float(lam_nz[0]),
        "lam_scale": lam_scale,
        "lam_min_rel": float(lam_nz[0] / lam_scale) if lam_scale == lam_scale else np.nan,
        "ipr": ipr,
        "n_zero_expected": nz,
        "lam_zero_max": float(np.abs(lam[:nz]).max()),   # 0에 얼마나 가까운지 = 수렴 진단
    }


def dos_lowfreq(lam, n_bins=40, lam_max=None):
    """저주파 상태밀도 D(lambda). I 와 상관시킬 요약통계도 같이 낸다."""
    lam = np.asarray(lam); lam = lam[lam > 0]
    lam_max = lam_max if lam_max is not None else np.percentile(lam, 10)
    sel = lam[lam <= lam_max]
    hist, edges = np.histogram(sel, bins=n_bins, range=(0, lam_max), density=True)
    return {
        "edges": edges, "dos": hist,
        "n_below": int(sel.size),
        "frac_below": float(sel.size / lam.size),
        "lam_median": float(np.median(lam)),
        # 저모드가 얼마나 '쌓여' 있는가 — I 와 붙일 1차 후보
        "soft_weight": float(np.sum(1.0 / lam[lam > 0]) / lam.size),
    }


# --------------------------------------------------------------------------
if __name__ == "__main__":
    # 자기검증: 링 격자는 고유 minimizer 를 가지므로 zero mode 정확히 3개,
    # lambda_min 이 뚜렷하게 떨어져 있어야 한다. ER 은 그렇지 않아야 한다.
    import networkx as nx
    from nei_core import shortest_path_matrix, embed_ensemble

    for name, G in [("1D ring (k=8)", nx.circulant_graph(60, [1, 2, 3, 4])),
                    ("ER <k>=8",      nx.gnm_random_graph(60, 240, seed=1))]:
        D = shortest_path_matrix(G)
        dists, stress, coords = embed_ensemble(D, M=4, p=2, eps=1e-10, return_coords=True)
        r = soft_modes(coords[0], D)
        print(f"{name:16s} zero-mode 잔차 {r['lam_zero_max']:.2e} | "
              f"lambda_min = {r['lam_min']:.4e} | "
              f"IPR(최저모드) = {r['ipr'][0]:.4f}")
