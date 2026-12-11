"""bridge.py -- apply the C 2c/2d ensemble bounds to the ca-netscience 2D census endpoints (raw stress, w=1)."""
import numpy as np, json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
z = np.load('ca-netscience_real.npz')
X = z['X_real'].astype(np.float64); E = z['edges_real']; n = X.shape[1]
A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)); D = shortest_path(A, directed=False, unweighted=True)
assert np.isfinite(D).all() and E.max() == n - 1
iu = np.triu_indices(n, 1); d = D[iu]; Q = float((d ** 2).sum())
def dist(Y): return np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1))[iu]
R, F = [], []
for Y in X:
    r = dist(Y); a = (d @ r) / (r @ r); r *= a       # optimal rescale -> scale-stationary
    R.append(r); F.append(float(((r - d) ** 2).sum()))
R = np.array(R); F = np.array(F)
def bounds(idx):
    Rs, Fs = R[idx], F[idx]
    mu = Rs.mean(0); rho = np.sqrt((Rs ** 2).mean(0)); Fbar = Fs.mean()
    Frho = float(((rho - d) ** 2).sum())
    gain = 2 * float(d @ (rho - mu))                      # Fbar - F(rho), no stationarity needed
    ratio = float((d * rho).sum() / (d * mu).sum())       # <sqrt(1+kappa^2)>_{d mu}
    Fresc = Q - (Q - Fbar) * ratio ** 2                   # F after optimal rescale of rho (bound on F_infty, F_p')
    # distinct tables: NEI proxy = fraction of distinct distance tables
    return dict(m=len(idx), Fbar=Fbar, Fmin=float(Fs.min()), Frho=Frho, gain=gain, check=Fbar - Frho,
                ratio=ratio, F_upper=Fresc, frac_gain=(Fbar - Fresc) / Fbar, rank_cap=int(min(n - 1, 2 * len(idx))))
out = dict(N=n, edges=len(E), Q=Q, F_sorted=sorted(F)[:10], all=bounds(np.arange(len(F))))
tol = 1e-6 * F.min(); gs = np.where(F <= F.min() * (1 + 1e-6))[0]
out['gs'] = bounds(gs) if len(gs) > 1 else dict(m=int(len(gs)))
# distinct distance tables among the best-F endpoints
out['gs_distinct'] = int(len({tuple(np.round(R[i] / R[i].max(), 4)) for i in gs}))
for q in (1e-4, 1e-3, 1e-2):
    s = np.where(F <= F.min() * (1 + q))[0]; out[f'within_{q}'] = bounds(s) if len(s) > 1 else dict(m=int(len(s)))
json.dump(out, open('bridge_netscience.json', 'w'), indent=1); print(json.dumps(out, indent=1))
