"""fig_survey.py -- P_n+(0,k) on a square grid n=3..n_max x k=2..n_max-1 (k>=n does not exist -> NaN, grey):
(a) rank of the full-dimensional global minimum: the lowest terminal at p=2 is certified (lambda_cert >= 0) -> 2; otherwise p is
raised (3, 4, 5, 6) until the lowest terminal is certified -> that rank; dark = not certified up to p=6.
(b) share of p=2 restarts reaching the lowest p=2 stress (M=120). k=n-1 is the cycle C_n.
n_max = largest n whose whole row is done (the survey is written row by row). (2026-11-27)"""
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
H = os.path.dirname(os.path.abspath(__file__)); s = json.load(open(os.path.join(H, 'restarts_p2p5.json')))['survey']
def rank(v):
    if v['cert_lmin'] >= 1e-8: return 2
    if 'rank_global' in v: return v['rank_global'] if v['rank_global'] is not None else 9
    return 3 if v.get('cert_p3', -1) >= 1e-8 else 9
N0, K0 = 3, 2; nmax = N0
while all(f'{nmax + 1},{k}' in s for k in range(2, nmax + 1)): nmax += 1
G = nmax - N0 + 1; ns = range(N0, nmax + 1)
A = np.full((G, G), np.nan); B = np.full((G, G), np.nan); C = np.full((G, G), np.nan)
for key, v in s.items():
    n, k = map(int, key.split(','))
    if n > nmax: continue
    A[n - N0, k - K0] = rank(v); B[n - N0, k - K0] = v['share_gs']
    if v['cert_lmin'] < 1e-8 and 'F_min_p3' in v: C[n - N0, k - K0] = v['F_min'] - v['F_min_p3']
EXT = [K0 - .5, K0 + G - .5, N0 - .5, N0 + G - .5]
cm1 = ListedColormap(['#2b6cb0', '#c05621', '#9b2c2c', '#2d3748']); cm1.set_bad('#bdbdbd'); nm1 = BoundaryNorm([1.5, 2.5, 3.5, 4.5, 9.5], 4)
cm2 = plt.get_cmap('viridis').copy(); cm2.set_bad('#bdbdbd')
fig, ax = plt.subplots(1, 2, figsize=(13, 6.4))
ax[0].imshow(np.ma.masked_invalid(A), origin='lower', cmap=cm1, norm=nm1, alpha=.55, extent=EXT, aspect='equal', interpolation='nearest')
if G <= 20:
    for (i, j), d in np.ndenumerate(C):
        if np.isfinite(d): ax[0].text(j + K0, i + N0, f'{d:.0e}'.replace('e-0', 'e-'), ha='center', va='center', fontsize=5.5 * 14 / G, alpha=.8)
used = sorted({int(x) for x in A[np.isfinite(A)]}); lab = {2: '2 (planar, certified)', 3: '3', 4: '4', 9: 'not certified up to p=6'}
ax[0].legend(handles=[Patch(color=cm1(nm1(r)), alpha=.55, label=lab[r]) for r in used] + [Patch(color='#bdbdbd', label='k ≥ n: no graph')],
             loc='lower right', fontsize=8, frameon=False)
ax[0].set_title('(a) rank of the global minimum over all $p$' + ('\n(label: $F_{p=2}-F_{p=3}$)' if G <= 20 else ''), fontsize=9.5)
im2 = ax[1].imshow(np.ma.masked_invalid(B), origin='lower', cmap=cm2, alpha=.6, vmin=0 if G > 20 else .4, vmax=1, extent=EXT, aspect='equal', interpolation='nearest')
plt.colorbar(im2, ax=ax[1], fraction=.046, pad=.03).set_label('share of $p=2$ restarts at lowest stress')
ax[1].set_title('(b) $p=2$: restarts reaching the lowest stress (M=120)', fontsize=9.5)
step = 1 if G <= 20 else 5
for a in ax:
    a.set_xlim(EXT[0], EXT[1]); a.set_ylim(EXT[2], EXT[3])
    a.set_xticks([k for k in range(K0, K0 + G) if step == 1 or k % step == 0]); a.set_yticks([n for n in ns if step == 1 or n % step == 0])
    a.tick_params(labelsize=9 if G <= 14 else 8)
    a.set_xlabel('shortcut end $k$ (edge (0,k); $k=n-1$ is $C_n$)'); a.set_ylabel('$n$')
fig.suptitle(f'$P_n+(0,k)$, $n=3$–{nmax}, all pairs weight 1, hop distances'); fig.tight_layout()
fig.savefig(os.path.join(H, 'fig_survey.png'), dpi=150)
print('n_max', nmax, 'graphs', int(np.isfinite(A).sum()), {r: int((A == r).sum()) for r in used})
