"""dec_lib.py -- decisive test of the scale-separation reading (2026-10-25).
Same embedding protocol as t3_common.nei (archived SMACOF <=500, eps 1e-10, seeds 1000..1000+M-1, then L-BFGS-B with the
archived F/2 convention), but the M terminal configurations are kept, and r_ij is split into intra- and inter-module pairs
under the partition of the REAL network (DC-SBM labels 'dc' and plain-SBM labels 'pl'), plus a split matched by the
shortest-path distance Delta_ij (shells with >=5 pairs of each kind).
"""
import os, json, time
import numpy as np
from t3_common import HERE, arch_mds, minimize, _grad

def labels_for(stem, N, Nn=None, seed=0):
    out = {}
    for key, d in (('dc', 'part'), ('pl', 'part_plain')):
        lab = np.load(os.path.join(HERE, d, f'{stem}.npz'))['lab'].astype(int)
        assert lab.size == N
        if Nn is not None and Nn != N:          # ER-derived GCC with a different node count: nodes are exchangeable, so
            rg = np.random.default_rng(seed)    # draw labels with the empirical block proportions
            lab = rg.choice(lab, Nn, replace=True) if Nn > N else rg.permutation(lab)[:Nn]
        out[key] = lab
    return out

def nei_dec(D, labs, xfile, M=50, p=2):
    n = D.shape[0]; iu = np.triu_indices(n, 1); Xs = np.zeros((M, n, p), np.float32); s1 = np.zeros(iu[0].size); s2 = np.zeros_like(s1); cap = 0
    for m in range(M):
        Y, _, nit = arch_mds.smacof(D, n_components=p, n_init=1, max_iter=500, eps=1e-10, random_state=1000 + m,
                                    normalized_stress=False, n_jobs=1, return_n_iter=True)
        cap += nit >= 500
        res = minimize(_grad, Y.ravel(), args=(D, n, p), jac=True, method='L-BFGS-B', options=dict(maxiter=100000, ftol=1e-18, gtol=1e-12))
        X = res.x.reshape(n, p); Xs[m] = X; d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))[iu]
        s1 += d; s2 += d * d
    np.save(xfile, Xs)
    mu = s1 / M; var = np.maximum(s2 / M - mu * mu, 0.0); ok = mu > 0; r = np.zeros_like(mu); r[ok] = var[ok] / mu[ok] ** 2
    I = float(r[ok].mean()); S = float(r[ok].var()); dl = np.round(D[iu], 9)
    out = dict(I=I, S=S, frac_smacof_cap=cap / M, n_pair=int(ok.sum()))
    for key, lab in labs.items():
        intra = (lab[iu[0]] == lab[iu[1]]) & ok; inter = (lab[iu[0]] != lab[iu[1]]) & ok
        Ii = float(r[intra].mean()) if intra.any() else float('nan'); Io = float(r[inter].mean()) if inter.any() else float('nan')
        fi = intra.sum() / ok.sum()
        assert abs(fi * (0 if np.isnan(Ii) else Ii) + (1 - fi) * (0 if np.isnan(Io) else Io) - I) <= 1e-10 * I + 1e-18
        sh = []
        for dv in np.unique(dl[ok]):
            m_ = dl == dv; a, b = r[m_ & intra], r[m_ & inter]
            if a.size >= 5 and b.size >= 5:
                sh.append([float(dv), int(a.size), int(b.size), float(a.mean()), float(b.mean()), float(np.median(a)), float(np.median(b))])
        out[key] = dict(B=int(lab.max() + 1), f_intra=float(fi), I_intra=Ii, I_inter=Io, shells=sh)
    return out
