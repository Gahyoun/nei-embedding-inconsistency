import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize, root
from scipy.sparse.csgraph import shortest_path
from mpmath import iv

def data(n, k):
    adjacency = np.zeros((n, n))
    for a, b in [(j, j + 1) for j in range(n - 1)] + [(0, k)]:
        adjacency[a, b] = adjacency[b, a] = 1
    Delta = shortest_path(adjacency, directed=False, unweighted=True)
    pairs = np.triu_indices(n, 1)
    incidence = np.eye(n)[pairs[0]] - np.eye(n)[pairs[1]]
    return incidence, Delta[pairs]

def derivatives(x, incidence, delta, second=False):
    v = incidence @ x
    r = np.linalg.norm(v, axis=1)
    w = 1 - delta / np.maximum(r, 1e-20)
    f = np.sum((r - delta)**2)
    g = 2 * incidence.T @ (w[:, None] * v)
    if not second:
        return f, g.ravel()
    vx = v / r[:, None]
    blocks = 2 * (w[:, None, None] * np.eye(x.shape[1])
                  + (delta/r)[:, None, None] * vx[:, :, None] * vx[:, None, :])
    n, p = x.shape
    h = np.einsum('ma,mb,mij->aibj', incidence, incidence, blocks).reshape(n*p,n*p)
    return f, g.ravel(), h, incidence.T @ (w[:,None] * incidence)

def fix_gauge(x):
    x = x - x[0]
    n, p = x.shape
    axes = []
    pins = [0]
    for j in range(p):
        residual = x.copy()
        for axis in axes:
            residual -= np.outer(residual @ axis, axis)
        pin = np.argmax(np.linalg.norm(residual, axis=1))
        pins.append(pin)
        axes.append(residual[pin]/np.linalg.norm(residual[pin]))
    x = x @ np.asarray(axes).T
    mask = np.ones_like(x, dtype=bool)
    for j, pin in enumerate(pins):
        mask[pin, j:] = False
    return np.where(mask, x, 0), mask

def search(n, k, p, starts):
    incidence, delta = data(n, k)
    rng = np.random.default_rng(20261130)
    candidates = []
    for _ in range(starts):
        x = rng.normal(size=(n,p))
        for _ in range(450):
            v = incidence @ x
            x = incidence.T @ ((delta / np.linalg.norm(v, axis=1))[:, None] * v) / n
        res = minimize(lambda z: derivatives(z.reshape(n,p), incidence, delta),
                       x.ravel(), jac=True, method='L-BFGS-B',
                       options={'ftol':1e-15,'gtol':1e-10,'maxiter':3000})
        candidates.append((res.fun, res.x.reshape(n,p)))
    x, mask = fix_gauge(min(candidates, key=lambda y:y[0])[1])
    free = mask.ravel()
    def eq(z):
        x[mask] = z
        _, g, h, _ = derivatives(x, incidence, delta, True)
        return g[free], h[np.ix_(free, free)]
    res = root(eq, x[mask], jac=True, tol=3e-11)
    x[mask] = res.x
    e,g,h,lap = derivatives(x,incidence,delta,True)
    sv = np.linalg.svd(x-x.mean(axis=0), compute_uv=False)
    complement = null_space(np.c_[np.ones(n),x].T)
    eig = np.linalg.eigvalsh(complement.T @ lap @ complement)
    print(n,k,p,'stress',f'{e:.12f}','rank_eig',sv**2,'cert',eig[0],
          'gradmax', np.abs(g).max(), flush=True)
    return x, mask, incidence, delta, h[np.ix_(free,free)]

def positive_pivots(M):
    N = [row.copy() for row in M]
    for k in range(len(N)):
        assert N[k][k].a > 0, (k,N[k][k])
        for i in range(k+1,len(N)):
            for j in range(i,len(N)):
                N[j][i] = N[i][j] = N[i][j] - N[k][i] * N[k][j] / N[k][k]
    return min(float(N[k][k].a) for k in range(len(N)))

def intervals(x_float, mask, incidence, delta, radius):
    n,p = x_float.shape
    pairs = [(int(np.argmax(a)),int(np.argmin(a))) for a in incidence]
    x = [[iv.mpf(repr(float(x_float[i,k]))) + (radius if mask[i,k] else 0)
          for k in range(p)] for i in range(n)]
    free = list(zip(*np.where(mask)))
    index = {pair: i for i,pair in enumerate(free)}
    g = [iv.mpf(0) for _ in free]
    h = [[iv.mpf(0) for _ in free] for _ in free]
    lap = [[iv.mpf(0) for _ in range(n)] for _ in range(n)]
    stress = iv.mpf(0)
    maxr = 0
    min_ratio = 10
    for (i,j), d in zip(pairs,delta):
        d = int(d)
        v = [x[i][k]-x[j][k] for k in range(p)]
        r = iv.sqrt(sum(a**2 for a in v))
        w = 1-d/r
        stress += (r-d)**2
        maxr = max(maxr, float(r.b))
        min_ratio = min(min_ratio, float((d/r).a))
        lap[i][i] += w
        lap[j][j] += w
        lap[i][j] -= w
        lap[j][i] -= w
        free_edge = [(index[u,k],k,s) for u,s in [(i,1),(j,-1)]
                     for k in range(p) if (u,k) in index]
        for a,k,s in free_edge:
            g[a] += 2*s*w*v[k]
            for b,l,t in free_edge:
                h[a][b] += 2*s*t*((w if k==l else 0) + d*v[k]*v[l]/r**3)
    for i in range(n):
        for j in range(n):
            lap[i][j] += 1 + sum(a*b for a,b in zip(x[i],x[j]))
    return x,g,h,lap,stress,maxr,min_ratio

def certify(x, mask, incidence, delta, hessian, min_gram_bound=None):
    iv.dps = 45
    rad = '0.0000000001'
    box = iv.mpf(['-'+rad,rad])
    xx,_,h,lap,energy,maxr,minratio = intervals(x,mask,incidence,delta,box)
    for j in range(p := x.shape[1]):
        pinned = np.where((mask.sum(axis=1) == j+1) & (~mask[:, -1]))[0]
        if j < p-1:
            assert len(pinned) == 1 and xx[pinned[0]][j].a > 0
        else:
            assert any(row[j].a > 0 for row in xx)
    _,g0,_,_,_,_,_ = intervals(x,mask,incidence,delta,0)
    inverse = np.linalg.inv(hessian)
    R = [[iv.mpf(repr(float(v))) for v in row] for row in inverse]
    def abs_upper(y):
        return abs(y).b
    u = len(R)
    contraction = [sum(abs_upper((int(i==j)-sum(R[i][k]*h[k][j] for k in range(u))))
                       for j in range(u)) for i in range(u)]
    drift = [abs_upper(sum(R[i][k]*g0[k] for k in range(u))) for i in range(u)]
    assert max(contraction) * iv.mpf(rad) + max(drift) < iv.mpf(rad)
    pivot = positive_pivots(lap)
    n,p = x.shape
    center = [sum(row[k] for row in xx)/n for k in range(p)]
    covariance = [[sum((row[i]-center[i])*(row[j]-center[j]) for row in xx)
                   for j in range(p)] for i in range(p)]
    for j in range(p):
        covariance[j][j] -= iv.mpf(min_gram_bound or 0)
    cpiv = positive_pivots(covariance)
    if min_gram_bound is not None:
        assert maxr < 8.88 and minratio > .71
        assert energy.a > iv.mpf('1.79699972519')
    print('verified', 'energy',energy,'contraction',float(max(contraction).b),
          'pivot',pivot,'covariance pivot',cpiv,
          'max distance/min ratio',maxr,minratio,flush=True)

if __name__=='__main__':
    for k in range(2,8):
        certify(*search(9,k,2,38))
    for p in range(2,6):
        result = search(12,5,p,65)
        if p == 2:
            iv.dps = 45
            trial = intervals(*result[:4],0)[4]
            assert trial.b < iv.mpf('1.79713570')
            bound = (iv.mpf('1.79699972519') + 2 * iv.mpf('.71') * iv.mpf('.025')**2
                     / (9 + iv.sqrt(iv.mpf('1.79713570')) + iv.mpf('8.88'))**2)
            assert bound.a > iv.mpf('1.79700212')
            print('planar feasible upper',trial,'planar minimum lower',bound,flush=True)
        if p == 3:
            certify(*result,min_gram_bound='0.025')
