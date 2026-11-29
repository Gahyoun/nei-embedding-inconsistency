#!/usr/bin/env python3
"""nei_gpu.py — nei_sweep_v2 protocol 의 polish 평가를 GPU 로 옮긴 backend.

protocol 에서 바뀌지 않는 것
  * seed 규칙 (seed_m = 10_000_000*batch + 1000 + m) 과 M, p, max_iter, eps, gtol
  * SMACOF. sklearn.manifold.smacof 를 CPU 에서 그대로 부른다. 따라서 polish 의
    시작점 Y 와 F0, g0 는 CPU 판과 같은 수를 본다.
  * L-BFGS-B. scipy.optimize.minimize 를 CPU 에서 그대로 쓴다. 최적화 궤적의 논리,
    ftol/gtol/maxiter 가 모두 같다.

바뀌는 것은 stress 와 gradient 를 **평가하는 방식** 하나뿐이다.

  원본  diff = X[:,None,:] - X[None,:,:]     # (N,N,p) — N=7974, p=2 에서 1.0 GB
        d    = sqrt((diff**2).sum(-1))
        g    = (w[:,:,None] * diff).sum(1)   # (N,N,p) 를 한 번 더
  여기  성분별 (N,N) 로 풀어 같은 산술을 하되 (N,N,p) 를 만들지 않는다.
        w = r/d 에서 r 을 제자리에서 나누므로 buffer 는 D_0..D_{p-1}, d, r 넷이면 된다.

산술식이 같으므로 두 판의 차이는 reduction 순서에서 오는 relative 1e-16 수준이다.
gtol=1e-12 로 수렴한 terminal 이 이 때문에 바뀌지 않는다는 것은 validate_gpu.py 로
망 하나에서 직접 확인한다 (가늠자: dmin, F1, ||g1||, 쌍거리 벡터).

왜 GPU 가 듣는가
  평가 한 번의 메모리 트래픽은 N^2 에 비례하는데 원소당 FLOP 은 십여 번뿐이다.
  arithmetic intensity 가 약 0.4 flop/byte 로, RTX 4090 의 FP64 균형점 약 1.3
  (1.29 TFLOPS / 1008 GB/s) 보다 한참 아래 — 즉 FP64 라도 bandwidth bound 다.
  그래서 FP64 처리율이 1/64 로 깎인 consumer GPU 에서도 코어당 ~10 GB/s 대
  GPU ~1 TB/s 의 격차가 거의 그대로 이득이 된다.

  같은 이유로 CPU 에서도 (N,N,p) 를 없애는 것만으로 트래픽이 약 6 GB → 2.5 GB 로
  준다. GPU 가 없는 node 를 위해 StressCPU 로 같은 식을 둔다.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.manifold import smacof

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]

_G = {}


# ---------------------------------------------------------------- 평가기

class StressCPU:
    """성분별 (N,N) 로 푼 stress/gradient. (N,N,p) 를 만들지 않는다."""

    backend = "cpu"

    def __init__(self, Delta, p):
        self.Delta = np.ascontiguousarray(Delta, dtype=np.float64)
        self.n, self.p = Delta.shape[0], p
        self.D = [np.empty((self.n, self.n)) for _ in range(p)]
        self.A = np.empty((self.n, self.n))
        self.R = np.empty((self.n, self.n))

    def fg(self, x, grad=True):
        n, p, A, R, D = self.n, self.p, self.A, self.R, self.D
        X = x.reshape(n, p)
        for k in range(p):
            np.subtract(X[:, k][:, None], X[:, k][None, :], out=D[k])
        np.multiply(D[0], D[0], out=A)
        for k in range(1, p):
            A += D[k] * D[k]
        np.sqrt(A, out=A)
        np.fill_diagonal(A, 1.0)                 # 원본의 fill_diagonal(d, 1.0)
        np.subtract(A, self.Delta, out=R)
        np.fill_diagonal(R, 0.0)
        F = 0.5 * float(R.ravel() @ R.ravel())
        if not grad:
            return F, None
        R /= A                                   # R 이 w 가 된다 (w_ii = 0/1 = 0)
        g = np.empty((n, p))
        for k in range(p):
            D[k] *= R
            np.sum(D[k], axis=1, out=g[:, k])
        return F, g.ravel()

    def dist_min(self, X):
        """i != j 최소 쌍거리. Delta 가 대칭이므로 상삼각 최소와 같다."""
        n, p, A, D = self.n, self.p, self.A, self.D
        for k in range(p):
            np.subtract(X[:, k][:, None], X[:, k][None, :], out=D[k])
        np.multiply(D[0], D[0], out=A)
        for k in range(1, p):
            A += D[k] * D[k]
        np.sqrt(A, out=A)
        np.fill_diagonal(A, np.inf)
        return float(A.min())

    def smacof(self, seed, max_iter, eps):
        """CPU 평가기는 sklearn 을 그대로 부른다."""
        X, st, nit = smacof(self.Delta, n_components=self.p, n_init=1,
                            max_iter=max_iter, eps=eps, random_state=seed,
                            normalized_stress=False, n_jobs=1, return_n_iter=True)
        return X, st, nit

    def close(self):
        self.D = self.A = self.R = None


class StressGPU:
    """같은 식을 GPU 에서. buffer 를 재사용해 N^2 할당을 반복하지 않는다."""

    backend = "gpu"

    def __init__(self, Delta, p, device="cuda:0"):
        import torch
        self.torch = torch
        self.dev = torch.device(device)
        self.n, self.p = Delta.shape[0], p
        dt = torch.float64                       # gtol=1e-12 은 FP32 로 못 간다
        self.Delta = torch.as_tensor(np.ascontiguousarray(Delta, dtype=np.float64),
                                     dtype=dt).to(self.dev)
        self.D = [torch.empty((self.n, self.n), dtype=dt, device=self.dev)
                  for _ in range(p)]
        self.A = torch.empty((self.n, self.n), dtype=dt, device=self.dev)
        self.R = torch.empty((self.n, self.n), dtype=dt, device=self.dev)
        self.Xb = torch.empty((self.n, p), dtype=dt, device=self.dev)

    def _pair(self, X):
        """D[k] <- x_k[i] - x_k[j], A <- sqrt(sum_k D[k]^2)."""
        torch = self.torch
        self.Xb.copy_(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float64)))
        for k in range(self.p):
            xk = self.Xb[:, k]
            torch.sub(xk.unsqueeze(1), xk.unsqueeze(0), out=self.D[k])
        torch.mul(self.D[0], self.D[0], out=self.A)
        for k in range(1, self.p):
            self.A.addcmul_(self.D[k], self.D[k])
        self.A.sqrt_()

    def fg(self, x, grad=True):
        torch = self.torch
        n, p, A, R = self.n, self.p, self.A, self.R
        self._pair(x.reshape(n, p))
        A.diagonal().fill_(1.0)                  # 원본의 fill_diagonal(d, 1.0)
        torch.sub(A, self.Delta, out=R)
        R.diagonal().fill_(0.0)
        Rv = R.view(-1)
        F = 0.5 * float(torch.dot(Rv, Rv).item())
        if not grad:
            return F, None
        R.div_(A)                                # R 이 w 가 된다 (w_ii = 0/1 = 0)
        g = torch.empty((n, p), dtype=R.dtype, device=self.dev)
        for k in range(p):
            self.D[k].mul_(R)
            torch.sum(self.D[k], dim=1, out=g[:, k])
        return F, g.reshape(-1).cpu().numpy()

    def dist_min(self, X):
        self._pair(X)
        self.A.diagonal().fill_(float("inf"))
        return float(self.A.min().item())

    # -------- SMACOF. sklearn._smacof_single (metric=True) 을 그대로 옮긴 것

    def _euclid(self, X, out):
        """sklearn.metrics.pairwise.euclidean_distances 와 같은 순서로 계산한다.

        gram trick 이라 작은 거리에서 자리수가 깎이지만, 원본이 그렇게 구하므로
        여기서도 똑같이 한다 — 목적은 더 정확한 값이 아니라 같은 값이다.
        """
        torch = self.torch
        xx = (X * X).sum(dim=1)
        torch.mm(X, X.t(), out=out)
        out.mul_(-2.0)
        out.add_(xx.unsqueeze(1))
        out.add_(xx.unsqueeze(0))
        out.clamp_(min=0.0)
        out.diagonal().fill_(0.0)
        out.sqrt_()

    def smacof(self, seed, max_iter, eps):
        """(X, stress, n_iter). metric=True, n_init=1, normalized_stress=False.

        초기값은 numpy 의 RandomState 로 CPU 에서 뽑는다 — sklearn 이
        check_random_state(seed).uniform(size=n*p) 을 쓰므로 seed 규칙이 그대로 유지된다.
        buffer 는 평가기 것을 재사용한다 (A=distances, R=B, D[0]=stress 임시).
        """
        torch = self.torch
        n, p = self.n, self.p
        X0 = np.random.RandomState(seed).uniform(size=n * p).reshape(n, p)
        X = torch.from_numpy(np.ascontiguousarray(X0, dtype=np.float64)).to(self.dev)
        dis, B, tmp = self.A, self.R, self.D[0]
        self._euclid(X, out=dis)
        old = None
        stress = float("nan")
        it = 0
        for it in range(max_iter):
            dis.masked_fill_(dis == 0, 1e-5)
            torch.div(self.Delta, dis, out=B)        # ratio = disparities / distances
            rowsum = B.sum(dim=1)                    # 부호를 뒤집기 전에 더해 둔다
            B.neg_()
            B.diagonal().add_(rowsum)                # ratio_ii = 0 이라 B_ii = rowsum
            X = torch.mm(B, X).mul_(1.0 / n)         # Guttman transform
            self._euclid(X, out=dis)
            torch.sub(dis, self.Delta, out=tmp)
            tv = tmp.view(-1)
            stress = 0.5 * float(torch.dot(tv, tv).item())
            if old is not None:
                dv = dis.view(-1)
                ssd = float(torch.dot(dv, dv).item())
                if (old - stress) / (ssd / 2) < eps:
                    break
            old = stress
        return X.cpu().numpy(), stress, it + 1

    def close(self):
        self.D = self.A = self.R = self.Xb = None
        self.torch.cuda.empty_cache()


# ---------------------------------------------------------------- run

def _init(Delta, p, max_iter, eps, gtol, device=None, gpu_smacof=True):
    """worker 초기화. device 가 None 이면 CPU 평가기를 쓴다.

    gpu_smacof=False 면 GPU 평가기라도 SMACOF 는 sklearn(CPU) 을 쓴다 — 두 경로를
    비교할 때 쓰는 스위치다.
    """
    ev = StressCPU(Delta, p) if device in (None, "cpu") else StressGPU(Delta, p, device)
    _G.update(Delta=Delta, p=p, max_iter=max_iter, eps=eps, gtol=gtol,
              n=Delta.shape[0], ev=ev, device=device,
              gpu_smacof=bool(gpu_smacof) and ev.backend == "gpu")


def one_run(seed):
    """nei_sweep_v2._one_run 과 같은 순서 · 같은 반환 (쌍거리 벡터는 빼고 dmin 만).

    chunk 실행기는 dv 를 쓰지 않는다 (병합 때 X 에서 다시 계산). N=7974 에서
    triu_indices 만 0.5 GB 라 여기서는 만들지 않는다.
    """
    Delta, p, n, ev = _G["Delta"], _G["p"], _G["n"], _G["ev"]
    if _G.get("gpu_smacof"):
        Y, st, nit = ev.smacof(seed, _G["max_iter"], _G["eps"])
    else:
        Y, st, nit = smacof(Delta, n_components=p, n_init=1, max_iter=_G["max_iter"],
                            eps=_G["eps"], random_state=seed, normalized_stress=False,
                            n_jobs=1, return_n_iter=True)
    F0, g0 = ev.fg(Y.ravel())
    res = minimize(ev.fg, Y.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=100000, ftol=1e-18, gtol=_G["gtol"]))
    X = res.x.reshape(n, p)
    X -= X.mean(0, keepdims=True)
    F1, g1 = ev.fg(res.x)
    dm = ev.dist_min(X)
    return (X.astype(np.float32), float(F0), float(F1),
            float(np.linalg.norm(g0)), float(np.linalg.norm(g1)), int(nit), dm)


def pick_devices(spec, n_gpu_hint=None):
    """'auto' | 'cpu' | 'cuda:0,cuda:2' -> device 문자열 목록."""
    if spec == "cpu":
        return ["cpu"]
    if spec != "auto":
        return [s.strip() for s in spec.split(",") if s.strip()]
    try:
        import torch
        k = torch.cuda.device_count()
    except Exception:
        k = 0
    if not k:
        return ["cpu"]
    return [f"cuda:{i}" for i in range(k if n_gpu_hint is None else min(k, n_gpu_hint))]


# ---------------------------------------------------------------- Delta

def shortest_path_matrix_fast(G, weight=None):
    """가중치가 없으면 BFS 로 Delta 를 만든다.

    원본은 nx.floyd_warshall_numpy — O(N^3) 이라 N=8000 에서 30분 가까이 걸린다.
    run 이 GPU 로 분 단위가 된 지금은 이 고정비가 그냥 넘길 크기가 아니다.

    unweighted 이면 거리가 작은 정수라 float64 에 정확히 담기므로 BFS 결과는
    Floyd-Warshall 과 bit-identical 하다. 노드 순서도 맞춰야 한다 — 저장된 X 의
    행 순서가 기존 part 와 달라지면 병합 때 쌍별 모먼트가 어긋난다. 둘 다 기본
    nodelist(=list(G)) 를 쓰므로 같은 순서이고, verify_spm() 로 직접 확인한다.

    가중치가 있으면 합산 순서에 따라 마지막 자리가 달라질 수 있으므로 원본을 쓴다.
    """
    import networkx as nx
    from nei_core import shortest_path_matrix as _slow
    if weight is not None:
        return _slow(G, weight=weight)
    from scipy.sparse.csgraph import shortest_path
    A = nx.to_scipy_sparse_array(G, nodelist=list(G), format="csr", weight=None)
    D = shortest_path(A, method="D", directed=False, unweighted=True)
    D = np.asarray(D, dtype=np.float64)
    if not np.isfinite(D).all():
        raise ValueError("shortest-path matrix has inf; graph is disconnected")
    return D


def verify_spm(G, weight=None):
    """두 경로가 정확히 같은 행렬을 주는지 (순서 포함) 확인."""
    from nei_core import shortest_path_matrix as _slow
    A = _slow(G, weight=weight)
    B = shortest_path_matrix_fast(G, weight=weight)
    return bool(np.array_equal(A, B)), float(np.abs(A - B).max())
