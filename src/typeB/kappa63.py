"""kappa63.py LISTFILE OUTJSONL -- local residual bound B of type B (Eq. compliance) for the non-road census (2026-11-14).

Definition copied from Hessian-basin measure/kappa_gpu.py (which produced typeB_kappa_bound_97.csv), fp64:
  per terminal a:  F = sum_{i<j}(d_ij - Delta_ij)^2 (w=1), g = grad F, H = Eq.(10)-(11) (kappa_np.hessian),
                   sigma = 1e3 * mean|diag H|, Hdef = (I-P) H (I-P) + sigma P  (P = projector on the 3 rigid modes),
                   dF_a = 1/2 g_perp^T Hdef^{-1} g_perp  (Newton decrement),
                   kappa_ij^a = b_ij^T Hdef^{-1} b_ij     (pair compliance),
  B = (1/Q) sum_{i<j} <2 dF_a kappa_ij^a>_a / m_ij^2,  m_ij = mean distance over the 500 terminals,
  terminals whose Hdef is not positive definite (Cholesky fails) are dropped and counted (n_fail).
Because B is linear in the terminal average, B = < b_a >_a with b_a = (2 dF_a / Q) sum_{i<j} kappa_ij^a / m_ij^2.
Only the memory layout differs from kappa_gpu.py: H is built and deflated in row blocks, Hdef^{-1} by LAPACK
potrf/potrs/potri (lower triangle), kappa summed in row blocks -- the same quantities.
Terminals: S9 real terminals nei_s9/X/<stem>__real__r00.npy (seeds 1000..1499, float32 -> float64).
Line format of LISTFILE:  name<TAB>NTERM  (NTERM = 500: all terminals; 20: terminals 0,25,...,475).
"""
import os, sys, json, time
import numpy as np
import scipy.linalg.lapack as LP

P = os.environ.get('HONE', 'data')  # project data root
S9 = f'{P}/nei_s9'; HA = f'{P}/NEI-trackA-2026-11-10/hess_pdim_nonroad'
os.environ.setdefault('NEI_ARCH', f'{S9}/arch')
sys.path[:0] = [S9, f'{HA}/code']
import hd_lib as HD
from t3_common import stem_of

TLIM = 3600.0
man = {m['name']: m for m in json.load(open(f'{HA}/manifest63.json'))}


def load_X(m):
    s = stem_of(m['path'])
    f = f'{S9}/X/{s}__real__r00.npy'
    if os.path.exists(f):
        return np.load(f).astype(np.float64), 'nei_s9/X'
    parts = [f'{HA}/X_pdim/{m["stem"]}__real__p2__b{b:02d}.npy' for b in range(10)]
    return np.concatenate([np.load(x) for x in parts]).astype(np.float64), 'X_pdim'


def mean_dist(Xs, rb=64):
    M, N, _ = Xs.shape
    m = np.zeros((N, N)); s2 = np.zeros((N, N))
    for a in range(M):
        X = Xs[a]
        for i0 in range(0, N, rb):
            d = np.sqrt(((X[i0:i0 + rb, None, :] - X[None, :, :]) ** 2).sum(-1))
            m[i0:i0 + rb] += d; s2[i0:i0 + rb] += d * d
    m /= M; s2 /= M
    iu = np.triu_indices(N, 1)
    mu = m[iu]; I_chk = float(((s2[iu] - mu * mu) / mu ** 2).mean())
    return m, I_chk


def build(X, Delta, rb=256):
    N, p = X.shape; n = N * p
    H = np.zeros((n, n)); g = np.zeros((N, p)); F = 0.0
    eye2 = np.eye(p)
    for i0 in range(0, N, rb):
        I = np.arange(i0, min(N, i0 + rb)); c = I.size
        Dv = X[I, None, :] - X[None, :, :]
        d = np.sqrt((Dv ** 2).sum(-1)); d[np.arange(c), I] = 1.0
        e = d - Delta[I]; e[np.arange(c), I] = 0.0
        F += 0.5 * float((e * e).sum())
        t = 2 * e; u = Dv / d[..., None]
        g[I] = (t[..., None] * u).sum(1)
        om = t / d; om[np.arange(c), I] = 0.0
        uu = u[..., :, None] * u[..., None, :]
        K = 2 * uu + om[..., None, None] * (eye2 - uu)
        K[np.arange(c), I] = 0.0
        H4 = H[i0 * p:(i0 + c) * p].reshape(c, p, N, p)
        H4[:] = -K.transpose(0, 2, 1, 3)
        H4[np.arange(c), :, I, :] = K.sum(1)
    return F, g.ravel(), H


def rigid_Q(X):
    N, p = X.shape; Xc = X - X.mean(0)
    B = np.zeros((N * p, 3)); B[0::2, 0] = 1; B[1::2, 1] = 1; B[0::2, 2] = -Xc[:, 1]; B[1::2, 2] = Xc[:, 0]
    Q, _ = np.linalg.qr(B)
    return Q


def terminal(X, Delta, minv2, rb=256):
    N, p = X.shape; n = N * p
    F, g, H = build(X, Delta)
    sig = 1e3 * float(np.abs(np.diag(H)).mean())
    Q = rigid_Q(X); HQ = H @ Q; C = Q.T @ HQ + sig * np.eye(3)
    for r0 in range(0, n, 512):   # small row blocks: keeps the deflation temporaries small
        r1 = min(n, r0 + 512)
        H[r0:r1] += -HQ[r0:r1] @ Q.T - Q[r0:r1] @ HQ.T + Q[r0:r1] @ C @ Q.T
    gp = g - Q @ (Q.T @ g)
    if n > 16000:   # multithreaded OpenBLAS dpotrf dies with SIGBUS at n ~ 2e4 on this machine; factor single-threaded
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            Lc, info = LP.dpotrf(H.T, lower=1, clean=0, overwrite_a=1)
    else:
        Lc, info = LP.dpotrf(H.T, lower=1, clean=0, overwrite_a=1)   # H symmetric: the F-ordered view avoids a copy
    del H
    if info != 0:
        return None
    y, info2 = LP.dpotrs(Lc, gp, lower=1); assert info2 == 0
    dF = 0.5 * float(gp @ y)
    Hi, info3 = LP.dpotri(Lc, lower=1, overwrite_c=1); assert info3 == 0
    # diagonal 2x2 blocks (lower triangle: [2i,2i], [2i+1,2i], [2i+1,2i+1])
    ii = np.arange(N)
    a00 = Hi[2 * ii, 2 * ii].copy(); a10 = Hi[2 * ii + 1, 2 * ii].copy(); a11 = Hi[2 * ii + 1, 2 * ii + 1].copy()
    S = 0.0
    for j0 in range(1, N, rb):
        J = np.arange(j0, min(N, j0 + rb)); c = J.size; j1 = J[-1] + 1
        Dv = X[J, None, :] - X[None, :j1, :]
        d = np.sqrt((Dv ** 2).sum(-1)); mask = J[:, None] > np.arange(j1)[None, :]
        d[~mask] = 1.0
        u0 = Dv[..., 0] / d; u1 = Dv[..., 1] / d
        q_jj = a00[J, None] * u0 * u0 + 2 * a10[J, None] * u0 * u1 + a11[J, None] * u1 * u1
        q_ii = a00[None, :j1] * u0 * u0 + 2 * a10[None, :j1] * u0 * u1 + a11[None, :j1] * u1 * u1
        Bk = Hi[2 * J[0]:2 * j1, :2 * j1].reshape(c, 2, j1, 2)   # lower-triangle rows of nodes J, columns of nodes < j1
        q_x = u0 * u0 * Bk[:, 0, :, 0] + u0 * u1 * (Bk[:, 0, :, 1] + Bk[:, 1, :, 0]) + u1 * u1 * Bk[:, 1, :, 1]
        kap = q_ii + q_jj - 2 * q_x
        S += float((kap * minv2[J, :j1])[mask].sum())
    return dict(F=F, dF=dF, S=S)


def run(name, nterm, log):
    m = man[name]; t0 = time.time()
    G, w, stem, Delta = HD.real_graph(m['path'])
    Xs, src = load_X(m); M, N, p = Xs.shape
    assert N == Delta.shape[0] == m['N'], (N, Delta.shape, m['N'])
    log(f'{name} N={N} loaded, mean distances ...')
    mm, I_chk = mean_dist(Xs)
    log(f'{name} mean distances done {time.time() - t0:.0f}s')
    np.fill_diagonal(mm, 1.0); minv2 = 1.0 / mm ** 2; del mm
    Q = N * (N - 1) / 2
    idx = list(range(500)) if nterm >= 500 else list(range(0, 500, 500 // nterm))[:nterm]
    rec = []; nfail = 0; t1 = time.time(); status = 'done'
    for k, a in enumerate(idx):
        r = terminal(Xs[a], Delta, minv2)
        if r is None:
            nfail += 1; rec.append(dict(a=a, fail=True))
        else:
            rec.append(dict(a=a, F=r['F'], dF=r['dF'], b=2 * r['dF'] * r['S'] / Q))
        el = time.time() - t0
        if k == 0:
            proj = (time.time() - t1) * len(idx) + (t1 - t0)
            log(f'{name} N={N} first terminal {time.time() - t1:.1f}s projected {proj:.0f}s')
            if proj > TLIM:
                status = 'skipped_projected_over_1h'; break
        if el > TLIM:
            status = 'stopped_at_1h'; break
    ok = [x for x in rec if not x.get('fail')]
    bs = np.array([x['b'] for x in ok]); dFs = np.array([x['dF'] for x in ok])
    out = dict(name=name, stem=stem, N=N, M=M, X_source=src, n_term=len(idx), terminals=idx, n_ok=len(ok), n_fail=nfail,
               status=status, I_chk=I_chk, B=float(bs.mean()) if (status == 'done' and ok) else None,
               B_partial=float(bs.mean()) if ok else None, n_done=len(rec),
               dF_med=float(np.median(dFs)) if ok else None, dF_max=float(dFs.max()) if ok else None,
               F_med=float(np.median([x['F'] for x in ok])) if ok else None, per_terminal=rec, secs=round(time.time() - t0, 1))
    if nterm >= 500 and ok and status == 'done':
        sub = [x['b'] for x in ok if x['a'] % 25 == 0]
        out['B_sub20'] = float(np.mean(sub)); out['n_sub20'] = len(sub)
    return out


if __name__ == '__main__':
    lst, fo = sys.argv[1], sys.argv[2]
    done = set()
    if os.path.exists(fo):
        done = {json.loads(l)['name'] for l in open(fo) if l.strip()}
    log = lambda s: print(time.strftime('%H:%M:%S'), s, flush=True)
    for line in open(lst):
        if not line.strip():
            continue
        name, nt = line.rstrip('\n').split('\t')
        if name in done:
            continue
        try:
            o = run(name, int(nt), log)
        except Exception as ex:
            o = dict(name=name, error=f'{type(ex).__name__}: {ex}'[:400])
        with open(fo, 'a') as f:
            f.write(json.dumps(o) + '\n')
        log(f"{name} B={o.get('B')} status={o.get('status')} secs={o.get('secs')} err={o.get('error')}")
    log('KAPPA63_DONE')
