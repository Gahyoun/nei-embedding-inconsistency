#!/usr/bin/env python3
"""종단 앙상블의 쌍거리 moment — I (평균 상대 분산) 과 S (쌍 사이 분산).

  r_ij = Var_m(d_ij) / [E_m d_ij]^2   (모분산, 1/M)
  I = mean_{i<j} r_ij,   S = mean_{i<j} (r_ij - I)^2

X (M, N, p) 를 행 묶음으로 나눠 흘려 보내 N^2 M 배열을 만들지 않는다.
사용: ens_moments.py OUT.jsonl FILE.npz [FILE.npz ...]   (--sub K 면 앞 K 개 종단만도 함께)
"""
import json, os, sys
import numpy as np


def moments(X, budget=4e7):
    M, N, _ = X.shape
    X = X.astype(np.float64)
    s1 = s2 = 0.0; q = 0
    bs = max(1, int(budget // (M * N)))
    for a in range(0, N - 1, bs):
        b = min(N - 1, a + bs)
        D = np.linalg.norm(X[:, a:b, None, :] - X[:, None, :, :], axis=-1)   # (M, bs, N)
        mu = D.mean(0); var = D.var(0)
        for k, i in enumerate(range(a, b)):
            m = mu[k, i + 1:]; v = var[k, i + 1:]
            ok = m > 0
            r = v[ok] / m[ok] ** 2
            s1 += r.sum(); s2 += (r * r).sum(); q += r.size
    I = s1 / q
    return I, s2 / q - I * I, q


def main():
    out = sys.argv[1]; args = sys.argv[2:]
    sub = None
    if args and args[0] == '--sub':
        sub = int(args[1]); args = args[2:]
    with open(out, 'a') as fo:
        for f in args:
            X = np.load(f, allow_pickle=True)['X']
            I, S, q = moments(X)
            rec = dict(file=os.path.basename(f), M=int(X.shape[0]), N=int(X.shape[1]), I=I, S=S, Q=q)
            if sub and X.shape[0] > sub:
                I2, S2, _ = moments(X[:sub]); rec.update(I_sub=I2, S_sub=S2, M_sub=sub)
            fo.write(json.dumps(rec) + '\n'); fo.flush()


if __name__ == '__main__':
    main()
