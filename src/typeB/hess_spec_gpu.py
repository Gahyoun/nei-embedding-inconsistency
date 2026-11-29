#!/usr/bin/env python3
"""Projected stress Hessian — GPU (torch, fp64). hess_spec.py 와 동일한 양을 낸다.

CPU 판과 두 가지가 다르다. 둘 다 고유값을 바꾸지 않는다는 것을 --selftest 로 확인한다.

 1) 강체 접공간 제거를 완전 QR 의 여공간 기저 Z (n x n-q 조밀행렬) 대신 deflation 으로
    한다.  P = Q Q^T (Q: n x q 정규직교),
        H_def = (I-P) H (I-P) + sigma P
    이면 spec(H_def) = spec(H_perp) U {sigma}^q 이므로 위쪽 q 개를 떼면 된다.
    완전 QR 과 두 번의 n^3 곱셈이 사라져 flops 가 7n^3 -> 3n^3, 메모리가 1/3 이 된다.
 2) terminal 선택이 stress 양끝 2*(runs/2) 개가 아니라 --m0:--m1 구간 전부다.
    CPU 판의 두 꼬리 표집을 재현하려면 --tails 를 준다.

사용
    python hess_spec_gpu.py TERM.npz --delta D.npz --out O.npz [--m0 0 --m1 500]
                            [--soft-k 12] [--no-vecs] [--device cuda:0] [--selftest]
"""
import argparse, os, time
import numpy as np
import torch


def build_H(X, Delta, dev):
    """H (n,n) fp64 on dev.  X:(N,2) Delta:(N,N).  블록으로 만들어 (N,N,p,p) 를 피한다."""
    N, p = X.shape
    n = N * p
    dif = X[:, None, :] - X[None, :, :]                  # (N,N,2)
    D = torch.linalg.norm(dif, dim=2)
    D.fill_diagonal_(1.0)
    U = dif / D[:, :, None]
    S = Delta / D                                        # delta_ij / d_ij
    del dif
    off = 1.0 - torch.eye(N, dtype=X.dtype, device=dev)
    W2 = 2.0 * off                                       # w_ij = 1
    H = torch.zeros((N, p, N, p), dtype=X.dtype, device=dev)
    oneS = (1.0 - S)
    for a in range(p):
        for b in range(p):
            blk = W2 * (S * U[:, :, a] * U[:, :, b] + (oneS if a == b else 0.0))
            H[:, a, :, b] = -blk
            del blk
    del oneS, S, U, D, off, W2
    H = H.reshape(n, n)
    dg = -H.reshape(N, p, N, p).sum(dim=2)               # (N,p,p);  H_ii = sum_j B_ij
    idx = torch.arange(N, device=dev)
    Hv = H.view(N, p, N, p)
    for a in range(p):
        for b in range(p):
            Hv[idx, a, idx, b] = dg[:, a, b]
    return H


def rigid_tangents(X, dev):
    N, p = X.shape
    cols = []
    for k in range(p):
        v = torch.zeros((N, p), dtype=X.dtype, device=dev); v[:, k] = 1.0
        cols.append(v.reshape(-1))
    Xc = X - X.mean(0)
    for a in range(p):
        for b in range(a + 1, p):
            v = torch.zeros((N, p), dtype=X.dtype, device=dev)
            v[:, a] = -Xc[:, b]; v[:, b] = Xc[:, a]
            cols.append(v.reshape(-1))
    return torch.stack(cols, dim=1)


def spectrum(X, Delta, soft_k, want_vecs, dev):
    """(lam, Vsoft, n, q).  lam 은 H_perp 의 전체 고유값 오름차순 (길이 n-q)."""
    N, p = X.shape
    n = N * p
    H = build_H(X, Delta, dev)
    T = rigid_tangents(X, dev)
    Q, _ = torch.linalg.qr(T, mode='reduced')            # (n,q)
    q = Q.shape[1]
    sigma = float(torch.diagonal(H).sum().item()) / n * 1e3 + 1.0
    HQ = H @ Q                                           # (n,q)
    QHQ = Q.T @ HQ                                       # (q,q)
    H -= HQ @ Q.T
    H -= Q @ HQ.T
    H += Q @ (QHQ + sigma * torch.eye(q, dtype=H.dtype, device=dev)) @ Q.T
    H = 0.5 * (H + H.T)
    del HQ, QHQ, T
    if want_vecs:
        lam, V = torch.linalg.eigh(H)
    else:
        lam = torch.linalg.eigvalsh(H); V = None
    del H
    top = lam[-q:]
    assert torch.all((top - sigma).abs() < 1e-6 * abs(sigma)), \
        f"deflation 실패: top={top.tolist()} sigma={sigma}"
    lam = lam[:n - q]
    Vs = None
    if want_vecs and soft_k > 0:
        Vs = V[:, :soft_k].clone()
    del V
    return lam, Vs, n, q


def analyse(Xn, Dn, soft_k, want_vecs, dev):
    X = torch.as_tensor(Xn, dtype=torch.float64, device=dev)
    Delta = torch.as_tensor(Dn, dtype=torch.float64, device=dev)
    N, p = X.shape
    lam, Vs, n, q = spectrum(X, Delta, soft_k, want_vecs, dev)
    pos = lam[lam > 0]
    scale = (pos.sum() / (n - q)).item() if pos.numel() else float('nan')
    mean_pos = pos.mean().item() if pos.numel() else float('nan')
    Dm = torch.cdist(X, X)
    iu = torch.triu_indices(N, N, 1, device=dev)
    frac_short = (Delta[iu[0], iu[1]] > Dm[iu[0], iu[1]]).double().mean().item()
    mx = lam.abs().max().item()
    out = dict(q=q, dim=int(n - q), lam_min=lam[0].item(), frac_short=frac_short,
               lam_tilde_min=lam[0].item() / scale,
               n_neg=int((lam < 0).sum().item()),
               n_neg_rel=int((lam < -1e-10 * mx).sum().item()),
               scale=scale, mean_pos=mean_pos,
               soft_frac=(lam < 0.1 * mean_pos).double().mean().item(),
               lam_low=lam[:256].cpu().numpy().copy(),
               lam_q=torch.quantile(lam, torch.linspace(0, 1, 65, dtype=torch.float64,
                                                        device=dev)).cpu().numpy(),
               tr_pos=pos.sum().item())
    if Vs is not None:
        per = (Vs.reshape(N, p, -1) ** 2).sum(dim=1)     # (N,k)
        out['leverage'] = per.sum(dim=1).cpu().numpy()
        num = per.sum(0) ** 2
        den = (per ** 2).sum(0)
        out['pr'] = (num / torch.where(den > 0, den, torch.nan)).cpu().numpy()
    del X, Delta, lam, Vs, Dm
    torch.cuda.empty_cache() if dev.startswith('cuda') else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz'); ap.add_argument('--delta', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--m0', type=int, default=0)
    ap.add_argument('--m1', type=int, default=-1)
    ap.add_argument('--soft-k', type=int, default=12)
    ap.add_argument('--no-vecs', action='store_true')
    ap.add_argument('--tails', type=int, default=0, help='CPU 판 재현: stress 양끝 n개')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    dev = a.device if (a.device == 'cpu' or torch.cuda.is_available()) else 'cpu'

    Delta = np.load(a.delta)['Delta'].astype(np.float64)
    z = np.load(a.npz, allow_pickle=True)
    Xs = z['X'].astype(np.float64)
    M, N, p = Xs.shape
    assert N == Delta.shape[0], f'N mismatch {N} vs {Delta.shape[0]}'
    sp = np.asarray(z['stress_pol'], float)

    if a.selftest:
        import numpy.linalg as nla
        Xt = Xs[int(np.argsort(sp)[0])]
        r = analyse(Xt, Delta, 12, True, dev)
        # 기준: 완전 QR 여공간 (CPU, hess_spec.py 와 동일)
        Nn, pp = Xt.shape; nn = Nn * pp
        dif = Xt[:, None, :] - Xt[None, :, :]; Dd = nla.norm(dif, axis=2)
        np.fill_diagonal(Dd, 1.0); Uu = dif / Dd[:, :, None]; Ss = Delta / Dd
        Ww = (1 - np.eye(Nn))
        B = 2.0 * Ww[:, :, None, None] * ((1 - Ss)[:, :, None, None] * np.eye(pp)
                                          + Ss[:, :, None, None] * (Uu[:, :, :, None] * Uu[:, :, None, :]))
        Hc = -B.transpose(0, 2, 1, 3).reshape(nn, nn); dgb = B.sum(1)
        for i in range(Nn): Hc[i*pp:(i+1)*pp, i*pp:(i+1)*pp] = dgb[i]
        Tt = rigid_tangents(torch.as_tensor(Xt), 'cpu').numpy()
        Qf, _ = nla.qr(Tt, mode='complete'); Zc = Qf[:, Tt.shape[1]:]
        Hp = Zc.T @ Hc @ Zc; Hp = .5 * (Hp + Hp.T)
        lref = nla.eigvalsh(Hp)
        lg = r['lam_low'][:len(lref)]
        d = np.abs(lg - lref[:len(lg)]) / max(abs(lref).max(), 1e-300)
        print(f'[selftest] N={Nn} dim={r["dim"]} (기준 {Hp.shape[0]})')
        print(f'[selftest] lam_low 최대 상대차 {d.max():.3e}  lam_min {r["lam_min"]:.6e} vs {lref[0]:.6e}')
        print(f'[selftest] {"OK" if d.max() < 1e-9 else "FAIL"}')
        return

    if a.tails:
        o = np.argsort(sp); k = a.tails
        pick = np.concatenate([o[:k//2], o[-(k-k//2):]])
    else:
        m1 = M if a.m1 < 0 else min(a.m1, M)
        pick = np.arange(a.m0, m1)
    print(f'# {os.path.basename(a.npz)} N={N} M={M} dev={dev} terminals={len(pick)} '
          f'[{pick[0]}..{pick[-1]}] vecs={not a.no_vecs}', flush=True)
    recs = []
    t0 = time.time()
    for c, m in enumerate(pick):
        r = analyse(Xs[m], Delta, a.soft_k, not a.no_vecs, dev)
        r['run'] = int(m); r['stress'] = float(sp[m]); recs.append(r)
        if c % 10 == 0 or c == len(pick) - 1:
            el = time.time() - t0
            print(f'  {c+1}/{len(pick)} m={m} lam~min={r["lam_tilde_min"]:.4e} '
                  f'neg={r["n_neg_rel"]} {el:.1f}s ({el/(c+1):.2f}s/it)', flush=True)
    if a.out:
        K = min(256, recs[0]['dim'])
        d = dict(runs=np.array([r['run'] for r in recs]),
                 stress=np.array([r['stress'] for r in recs]),
                 lam_min=np.array([r['lam_min'] for r in recs]),
                 lam_tilde_min=np.array([r['lam_tilde_min'] for r in recs]),
                 n_neg=np.array([r['n_neg_rel'] for r in recs]),
                 n_neg_raw=np.array([r['n_neg'] for r in recs]),
                 frac_short=np.array([r['frac_short'] for r in recs]),
                 soft_frac=np.array([r['soft_frac'] for r in recs]),
                 lam_low=np.array([r['lam_low'][:K] for r in recs]),
                 lam_q=np.array([r['lam_q'] for r in recs]),
                 mean_pos=np.array([r['mean_pos'] for r in recs]),
                 tr_pos=np.array([r['tr_pos'] for r in recs]),
                 dim=np.array([r['dim'] for r in recs]), N=N, p=p)
        if 'leverage' in recs[0]:
            d['leverage'] = np.array([r['leverage'] for r in recs], dtype=np.float32)
            d['pr'] = np.array([r['pr'] for r in recs])
        np.savez_compressed(a.out, **d)
        print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
