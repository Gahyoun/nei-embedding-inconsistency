"""Fig. 2c (Type C): weighted triangle 1,1,3/2 -- (a) unique 1D optimum, (b) exact 2D realization, (c) min stress vs lift height.
Vertically stacked, 3.75 in wide. Markers: filled, no edge, alpha 0.65. Lines: alpha 0.65, distinguished by linestyle."""
import os, sys, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
class FA:  # APS figure style (from fig_style.RC)
    RC = {'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
           'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
           'axes.linewidth': 0.6, 'axes.grid': False, 'axes.spines.top': True, 'axes.spines.right': True,
           'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
           'xtick.major.size': 3.0, 'ytick.major.size': 3.0, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
           'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45,
           'xtick.major.pad': 2.5, 'ytick.major.pad': 2.0, 'axes.labelpad': 2.0, 'lines.linewidth': 0.9,
           'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150}
A = 0.65; DOT = '#2a6f97'; LINE = '#1b2a41'
F = lambda t: minimize_scalar(lambda a: 2 * (np.hypot(a, t) - 1) ** 2 + (2 * a - 1.5) ** 2, bounds=(0, 2), method='bounded', options=dict(xatol=1e-12)).fun
def build(out):
    with mpl.rc_context(FA.RC):
        fig, ax = plt.subplots(3, 1, figsize=(3.75, 5.0), gridspec_kw=dict(height_ratios=[0.5, 0.95, 1.15], hspace=0.22, left=0.17, right=0.96, top=0.975, bottom=0.075))
        a = ax[0]; x = np.array([0, 5 / 6, 5 / 3])
        a.plot(x, [0, 0, 0], color=LINE, lw=1.0, alpha=A)
        a.plot(x, [0, 0, 0], 'o', ms=6, color=DOT, alpha=A, mew=0)
        for xi, l in zip(x, '123'): a.text(xi, -0.22, l, ha='center', va='top')
        for (i, j, txt, y) in [(0, 1, r'$D=1,\ r=5/6$', 0.06), (1, 2, r'$D=1,\ r=5/6$', 0.06)]:
            a.text((x[i] + x[j]) / 2, y, txt, ha='center', va='bottom', fontsize=7.5)
        th = np.linspace(0, np.pi, 100); a.plot(5 / 6 + 5 / 6 * np.cos(th), 0.05 + 0.72 * np.sin(th), color='0.35', lw=0.8, ls='--', alpha=A)
        a.text(5 / 6, 0.8, r'$D=3/2,\ r=5/3$', ha='center', va='bottom', fontsize=7.5)
        a.text(5 / 6, -0.62, r'$F_1^\star=1/12$, unique table', ha='center', va='top', fontsize=7.5)
        a.set(xlim=(-0.25, 1.92), ylim=(-0.95, 1.12)); a.axis('off')
        b = ax[1]; P = np.array([[0, 0], [0.75, np.sqrt(7) / 4], [1.5, 0]])
        for i, j, l, ls in [(0, 1, '1', '-'), (1, 2, '1', '-'), (0, 2, '3/2', '--')]:
            b.plot(P[[i, j], 0], P[[i, j], 1], color=LINE, lw=1.0, ls=ls, alpha=A)
            mx, my = P[[i, j]].mean(0); off = np.array([0, -0.09]) if (i, j) == (0, 2) else (np.array([-0.08, 0.04]) if i == 0 else np.array([0.08, 0.04]))
            b.text(mx + off[0], my + off[1], l, ha='center', va='center', fontsize=8)
        b.plot(P[:, 0], P[:, 1], 'o', ms=6, color=DOT, alpha=A, mew=0)
        for p, l in zip(P, '123'): b.text(p[0] + (0.07 if l == '3' else -0.07 if l == '1' else 0), p[1] + (0.08 if l == '2' else -0.05), l, ha='center', va='center')
        b.text(0.75, -0.2, r'$F_2^\star=0$', ha='center', va='top', fontsize=7.5)
        b.set(xlim=(-0.35, 1.85), ylim=(-0.32, 0.8), aspect='equal'); b.axis('off')
        c = ax[2]; ts = np.linspace(0, 0.8, 161); Fs = np.array([F(t) for t in ts])
        c.plot(ts, Fs, color=LINE, lw=1.1, ls='-', alpha=A)
        tq = ts[ts < 0.42]; c.plot(tq, 1 / 12 - 0.4 * tq ** 2, color=DOT, lw=1.1, ls='--', alpha=A)
        c.axvline(np.sqrt(7) / 4, color='0.3', lw=0.8, ls=':', alpha=A)
        c.set(xlabel=r'height $t$ of vertex 2', ylabel=r'$\min F$', xlim=(0, 0.8), ylim=(0, 0.09))
        c.text(0.04, 0.035, r'$1/12-\frac{2}{5}t^2$', color=DOT, fontsize=8)
        for x_, l in zip(ax, 'abc'): x_.text(-0.14 if l == 'c' else 0.0, 1.0, f'({l})', transform=x_.transAxes, va='top')
        for e in ('png', 'pdf'): fig.savefig(f'{out}.{e}', dpi=300 if e == 'png' else None)
    return Fs
if __name__ == '__main__':
    Fs = build(sys.argv[1] if len(sys.argv) > 1 else 'fig_triangle_col'); print(Fs[0], 1 / 12, Fs.min())
