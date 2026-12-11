"""fig_shape.py -- APS single column, vertical stack, no legend/in-plot text (caption explains). (2026-11-29)
(a) side view of P_100+(0,54): rank-3 global minimum projected on (tail axis, ring normal); ring vs tail by colour;
    the planar (p=2) minimum in the same frame as a faint grey line.
(b) tilt angle alpha (tail vs ring plane) against L/(k+1) for n=30, 50, 100 (log x); dashed: 0.28.
(c) Delta F = F_{p=2} - F_global against alpha, log-log; dashed guide slope 4 (Landau, Delta F ~ alpha^4)."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
S = json.load(open(os.path.join(H, 'angle_sweep.json'))); C = {30: '#2a9d8f', 50: '#e9a03b', 100: '#1f5aa6'}
fig, ax = plt.subplots(3, 1, figsize=(3.75, 6.9), gridspec_kw=dict(height_ratios=[0.8, 1.0, 1.0]))
# (a)
n, k = 100, 54; X = np.load(os.path.join(H, f'X_{n}_{k}_p3.npy')); X2 = np.load(os.path.join(H, f'X_{n}_{k}_p2.npy'))
cyc = X[:k + 1] - X[:k + 1].mean(0); _, _, Vr = np.linalg.svd(cyc); nrm = Vr[2]
t = X[k:] - X[k:].mean(0); _, _, Vt = np.linalg.svd(t); td = Vt[0] * np.sign(Vt[0] @ (X[-1] - X[k]))
e1 = td - (td @ nrm) * nrm; e1 /= np.linalg.norm(e1)                              # in-plane direction of the tail
P = lambda Y, o: np.column_stack([(Y - o) @ e1, (Y - o) @ nrm])
o = X[k]; A = P(X, o)
a = ax[0]
t2 = X2[k:] - X2[k:].mean(0); _, _, V2 = np.linalg.svd(t2); d2 = V2[0] * np.sign(V2[0] @ (X2[-1] - X2[k]))
xs = (X2 - X2[k]) @ d2; a.plot(np.sort(xs), np.zeros_like(xs), color='0.6', lw=2.2, alpha=.35, solid_capstyle='round')
ring = np.r_[np.arange(k + 1), 0]
a.plot(A[ring, 0], A[ring, 1], color='#1f5aa6', lw=.8, alpha=.5); a.scatter(A[:k + 1, 0], A[:k + 1, 1], s=5, color='#1f5aa6', alpha=.6, lw=0)
a.plot(A[k:, 0], A[k:, 1], color='#c0392b', lw=.8, alpha=.5); a.scatter(A[k + 1:, 0], A[k + 1:, 1], s=5, color='#c0392b', alpha=.6, lw=0)
a.set_aspect(3.0); a.set_xlabel('along the tail'); a.set_ylabel('ring normal ($\\times3$)')
# (b)
b = ax[1]
for nn, c in C.items():
    rows = sorted([v for v in S.values() if v['n'] == nn], key=lambda v: v['k'])
    x = np.array([v['L'] / (v['k'] + 1) for v in rows]); y = np.array([v['tilt_deg'] for v in rows])
    b.plot(x, y, color=c, lw=.9, alpha=.55); b.scatter(x, y, s=7, color=c, alpha=.6, lw=0)
b.axvline(.28, color='0.3', lw=.7, ls='--', alpha=.6); b.set_xscale('log'); b.set_xlabel('$L/(k+1)$'); b.set_ylabel(r'tilt $\alpha$ (deg)'); b.set_ylim(bottom=0)
# (c) upper-edge branch only (k past the maximum of alpha): Delta F against alpha, log-log, guide slope 4
c_ = ax[2]
for nn, c in C.items():
    rows = sorted([v for v in S.values() if v['n'] == nn and v['rank'] == 3], key=lambda v: v['k'])
    i0 = int(np.argmax([v['tilt_deg'] for v in rows])); rows = rows[i0:]
    x = [v['tilt_deg'] for v in rows]; y = [v['dF'] for v in rows]
    c_.plot(x, y, color=c, lw=.9, alpha=.55); c_.scatter(x, y, s=7, color=c, alpha=.6, lw=0)
g = np.array([2.0, 6.0]); c_.plot(g, 0.5 * 0.0282 * (g / 2.29) ** 4, color='0.3', lw=.7, ls='--', alpha=.6)
c_.set_xscale('log'); c_.set_yscale('log'); c_.set_xlabel(r'tilt $\alpha$ (deg)'); c_.set_ylabel(r'$F_{p=2}-F_{\rm global}$')
from matplotlib.ticker import FixedLocator, NullFormatter, FixedFormatter
c_.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10])); c_.xaxis.set_major_formatter(FixedFormatter(['2', '3', '5', '10'])); c_.xaxis.set_minor_formatter(NullFormatter())
for i, a in enumerate(ax): a.text(-0.155, 1.1, f'({"abc"[i]})', transform=a.transAxes, fontsize=8, va='top')
fig.tight_layout(h_pad=1.0)
fig.savefig(os.path.join(H, 'fig_shape.png'), dpi=300); fig.savefig(os.path.join(H, 'fig_shape.pdf')); fig.savefig(os.path.join(H, 'fig_shape_site.png'), dpi=250)
print('ok', len(S))
