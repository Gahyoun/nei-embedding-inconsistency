"""interval_rank3.py N K [P] -- interval (Krawczyk) certificate that the global minimum of P_n+(0,k) over ALL dimensions has rank 3,
for the first rank-3 case of the survey, (n,k) = (12,5). (2026-11-27)
Raw all-pair stress, weights 1, hop distances. Numerical centre: lowest of 24 restarts at p=3, Newton-polished, put in the gauge
point 0 = origin, point 1 on the x axis (x>0), point 2 in the xy plane (y>0); the 3n-6 remaining coordinates are free.
On the box (centre +- rad) we check with mpmath interval arithmetic (dps 45):
 (1) Krawczyk: q = ||I - R H(box)||_inf < 1 and |R g(centre)| + q rad < rad  -> a unique stationary point X* in the box;
 (2) interval LDL of the gauge Hessian H(box): every pivot > 0           -> X* is a strict local minimum modulo rigid motions in R^3;
 (3) interval LDL of A = L_w + 1 1^T + X X^T on the box: every pivot > 0  -> L_w is positive definite on the complement of span(1, X),
     i.e. X* is the global minimum over all dimensions (Gram convexity), and with (2) the minimum is strict in R^5 modulo rigid
     motions, so the optimal distances are unique;
 (4) the third singular value of the centred X* is bounded away from 0 on the box -> rank 3 exactly.
From (3)+(4): no planar configuration reaches F_global, so the p=2 minimum is strictly higher (F_{p=2} - F_global from the survey)."""
import sys, os, json, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
from multiprocessing import Pool
from mpmath import iv
import restarts_p2p5 as R
iv.dps = 45

def centre(n, k, p):
    D = R.Dmat(n, k); Wt = np.ones_like(D) - np.eye(n)
    with Pool(4) as pool: out = pool.map(R.solve, [(D, Wt, p, 50_000 + s) for s in range(24)])
    X = min((o for o in out if o[2] < 1e-7), key=lambda o: o[1])[0]
    X = X - X[0]; e1 = X[1] / np.linalg.norm(X[1]); v = X[2] - (X[2] @ e1) * e1; e2 = v / np.linalg.norm(v); e3 = np.cross(e1, e2)
    Y = X @ np.column_stack([e1, e2, e3]); Y[1, 1:] = 0; Y[2, 2] = 0
    return Y, R.cert(Y, D), min(o[1] for o in out if o[2] < 1e-7)

def ldl_pos(A, m):
    piv = []
    for z in range(m):
        if not A[z][z].a > 0: return None
        piv.append(float(A[z][z].a))
        for u in range(z + 1, m):
            for v in range(z + 1, m): A[u][v] -= A[u][z] * A[z][v] / A[z][z]
    return min(piv)

def verify(n, k, p=3, rad='1e-8'):
    Y, lc, Fnum = centre(n, k, p); i, j = np.triu_indices(n, 1); D = R.Dmat(n, k)[i, j]
    free = [3, 6, 7] + list(range(9, 3 * n))
    def fgH(t):
        a = [iv.mpf(0) for _ in range(3 * n)]
        for u, v in zip(free, t): a[u] = v
        g = [iv.mpf(0) for _ in a]; H = [[iv.mpf(0) for _ in a] for _ in a]; S = [[iv.mpf(0) for _ in range(n)] for _ in range(n)]; E = iv.mpf(0)
        for u, v, d in zip(i, j, D):
            d = int(d); b = [a[3 * u + t] - a[3 * v + t] for t in range(3)]; r = iv.sqrt(sum(z ** 2 for z in b)); w = 1 - d / r; E += (r - d) ** 2
            S[u][u] += w; S[v][v] += w; S[u][v] -= w; S[v][u] -= w
            for t in range(3):
                g[3 * u + t] += 2 * w * b[t]; g[3 * v + t] -= 2 * w * b[t]
                for q in range(3):
                    val = 2 * (w * (t == q) + d * b[t] * b[q] / r ** 3)
                    H[3 * u + t][3 * u + q] += val; H[3 * v + t][3 * v + q] += val; H[3 * u + t][3 * v + q] -= val; H[3 * v + t][3 * u + q] -= val
        A = [[S[u][v] + 1 + sum(a[3 * u + t] * a[3 * v + t] for t in range(3)) for v in range(n)] for u in range(n)]
        return iv.matrix([g[u] for u in free]), [[H[u][v] for v in free] for u in free], A, E, a
    t = [iv.mpf(format(Y.ravel()[u], '.17g')) for u in free]; m = len(t)
    g, H, _, E, _ = fgH(t)
    h = np.array([[float(H[u][v].mid) for v in range(m)] for u in range(m)])
    Rm = iv.matrix([[iv.mpf(format(w, '.17g')) for w in row] for row in np.linalg.inv(h)])
    rad = iv.mpf(rad); box = [x + iv.mpf([-1, 1]) * rad for x in t]
    assert box[0].a > 0 and box[2].a > 0                     # point 1 at x>0, point 2 at y>0 (gauge well defined)
    _, HB, A, EB, aB = fgH(box)
    M = iv.eye(m) - Rm * iv.matrix(HB); q = max(sum(abs(M[u, v]) for v in range(m)).b for u in range(m)); e = max(abs(w).b for w in Rm * g)
    ok1 = bool(q < 1 and e + q * rad < rad)
    hpiv = ldl_pos([row[:] for row in HB], m)
    apiv = ldl_pos(A, n)
    # rank 3: smallest eigenvalue of the centred 3x3 second-moment matrix, bounded below via Gershgorin on the box
    Xc = [[aB[3 * u + c] for c in range(3)] for u in range(n)]; mu = [sum(Xc[u][c] for u in range(n)) / n for c in range(3)]
    C = [[sum((Xc[u][a1] - mu[a1]) * (Xc[u][b1] - mu[b1]) for u in range(n)) for b1 in range(3)] for a1 in range(3)]
    s3 = np.linalg.svd(Y - Y.mean(0), compute_uv=False)
    cp = ldl_pos([row[:] for row in C], 3)                   # C positive definite on the box <=> rank 3 everywhere in the box
    res = dict(n=n, k=k, p=p, rad=float(rad.a if hasattr(rad, 'a') else rad), krawczyk_q=float(q), krawczyk_e=float(e), stationary_unique=ok1,
               hess_min_pivot=hpiv, cert_min_pivot=apiv, cov_min_pivot=cp, F_box=[float(EB.a), float(EB.b)], F_float=Fnum,
               lambda_cert_float=lc, sv_float=[float(x) for x in s3])
    print(json.dumps(res), flush=True); return res

if __name__ == '__main__':
    n, k = int(sys.argv[1]), int(sys.argv[2]); r = verify(n, k)
    json.dump(r, open(os.path.join(R.H, f'interval_rank3_n{n}_k{k}.json'), 'w'), indent=1)
