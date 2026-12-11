"""decay_decomposition.py -- split the ground-state NEI of p=1 raw stress into
   (1) phi   = fraction of vertex pairs whose distance varies among ground states
   (2) kappa = mean relative variance over those varying pairs,      I = phi * kappa.
Graphs: P_n+(0,k) = path 0..n-1 plus edge (0,k)  (cycle of k+1 vertices, tail of n-1-k vertices).
  A  tail fixed  : L = n-1-k in {1,2,4}, cycle grows        (n I -> pi^2/12 for L=1)
  B  cycle fixed : k in {2,3,4,5}, tail grows               (n^4 I -> C_k, C_2 = 2 pi^2/3)
  C  weighted P_n+(0,2), weight d^-gamma, gamma = 0,1,2,3   (closed form, L = n-2 targets r = 1..L)
Exact group sums (typec Sec.2): pair between groups g<h has relative variance (b_g^2+b_h^2)/(M_h-M_g)^2,
within-group pairs are fixed.  A pair varies iff b_g^2+b_h^2 > 0.  (2026-11-27)"""
import os, json, numpy as np
from fractions import Fraction
from math import comb
H = os.path.dirname(os.path.abspath(__file__))

def dist_row(n, k, u):
    """graph distance from u to every vertex of P_n+(0,k)"""
    v = np.arange(n); m = k + 1
    cyc = lambda a, b: np.minimum(np.abs(a - b), m - np.abs(a - b))
    if u <= k:
        d = np.where(v <= k, cyc(u, v), (v - k) + cyc(u, k))
    else:
        d = np.where(v <= k, (u - k) + cyc(k, v), np.abs(u - v))
    return d.astype(np.int64)

def groups_of(n, k):
    dk = dist_row(n, k, k)
    gs = [[i] for i in range(n - 1, k, -1)]
    for depth in range((k + 1) // 2 + 1):
        gs.append([i for i in range(k + 1) if dk[i] == depth])
    return gs

def decompose(n, k):
    gs = groups_of(n, k); G = len(gs)
    lab = np.empty(n, int)
    for g, grp in enumerate(gs): lab[grp] = g
    size = np.array([len(g) for g in gs], np.int64); M = np.zeros(G); b = np.zeros(G)
    for g, grp in enumerate(gs):
        row = dist_row(n, k, grp[0])
        M[g] = row[lab < g].sum() - row[lab > g].sum()
        b[g] = row[grp[1]] if len(grp) == 2 else 0
    gi, hi = np.triu_indices(G, 1)
    w = size[gi] * size[hi]; num = b[gi]**2 + b[hi]**2
    rv = num / (M[hi] - M[gi])**2
    N2 = comb(n, 2); var = num > 0
    I = float((w * rv).sum()) / N2; phi = float(w[var].sum()) / N2
    return dict(n=n, k=k, I=I, phi=phi, kappa=I / phi)

def check_exact():
    """float group sums against the Fraction shell_prediction of check_typec_shortcut.py"""
    import sys; sys.path.insert(0, os.environ.get('WT_CODE', H))
    from check_typec_shortcut import graph_distances, shell_prediction
    worst = 0
    for n in range(5, 31):
        for k in range(2, n - 1):
            _, _, ex = shell_prediction(graph_distances(n, k), k)
            worst = max(worst, abs(decompose(n, k)['I'] - float(ex)) / float(ex))
    return worst

def weighted(n, gamma):
    L = n - 2; r = np.arange(1, L + 1, dtype=float); W = (r**-gamma).sum(); H2 = (r**-2).sum()
    I = 2 * H2 / (comb(n, 2) * (2 + W)**2); phi = 2 * L / comb(n, 2)
    return dict(n=n, gamma=gamma, I=I, phi=phi, kappa=I / phi, barrier=2 / (2 + W))

def slope(rows, key, n_lo):
    x = np.log([r['n'] for r in rows if r['n'] >= n_lo]); y = np.log([r[key] for r in rows if r['n'] >= n_lo])
    return float(np.polyfit(x, y, 1)[0])

if __name__ == '__main__':
    out = dict(check_max_rel_err=check_exact())
    ns = sorted({int(round(x)) for x in np.geomspace(8, 4096, 28)})
    out['A'] = {L: [decompose(n, n - 1 - L) for n in ns if n - 1 - L >= 2] for L in (1, 2, 4)}
    out['B'] = {k: [decompose(n, k) for n in ns if n - 1 - k >= 1] for k in (2, 3, 4, 5)}
    nw = sorted({int(round(x)) for x in np.geomspace(8, 2**17, 36)})
    out['C'] = {g: [weighted(n, g) for n in nw] for g in (0, 1, 2, 3)}
    sl = {}
    for fam, lo in (('A', 512), ('B', 512), ('C', 8192)):
        for key, rows in out[fam].items():
            sl[f'{fam}{key}'] = {q: round(slope(rows, q, lo), 4) for q in ('I', 'phi', 'kappa')}
    out['slopes'] = sl
    a1 = out['A'][1][-1]; b2 = out['B'][2][-1]
    out['limits'] = dict(A1_nI=a1['n'] * a1['I'], pi2_12=np.pi**2 / 12, A1_phi=a1['phi'], A1_nkappa=a1['n'] * a1['kappa'],
                         B2_n4I=b2['n']**4 * b2['I'], two_pi2_3=2 * np.pi**2 / 3, B2_nphi=b2['n'] * b2['phi'], B2_n3kappa=b2['n']**3 * b2['kappa'])
    json.dump(out, open(os.path.join(H, 'decay_decomposition.json'), 'w'), indent=1)
    print('check', out['check_max_rel_err']); print(json.dumps(out['slopes'], indent=0)); print(out['limits'])
