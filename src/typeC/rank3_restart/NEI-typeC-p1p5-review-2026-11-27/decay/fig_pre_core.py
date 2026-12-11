"""fig_pre_core.py -- the three PRE core figures, APS single column (3.375 in), panels stacked vertically. (2026-11-27)
 fig_pre1: cycle with a tail -- n I -> pi^2/12 (tail fixed), n^4 I -> C_k (cycle fixed)   [decay_decomposition.json]
 fig_pre2: weighted P_n+(0,2) -- barrier 2/(2+W_gamma), n^2 I                             [closed form]
 fig_pre3: restart decomposition of terminal NEI on P_9 + one shortcut (500 restarts)      [typec Sec.3 table]"""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from math import comb
from scipy.special import zeta
H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(os.path.join(H, 'decay_decomposition.json')))
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'legend.fontsize': 6.2, 'mathtext.fontset': 'cm'})
W = 3.375
def save(fig, name):
    for ext, kw in (('.png', dict(dpi=300)), ('.pdf', {})): fig.savefig(os.path.join(H, name + ext), **kw)
    plt.close(fig)
def letters(*axs):
    for ax, t in zip(axs, 'ab'): ax.text(-.17, 1.1, f'({t})', transform=ax.transAxes, fontsize=7.5, va='top')
def lineplot(ax, x, y, c, a, ls='-', lab=None):
    ax.plot(x, y, ls=ls, color=c, alpha=a, lw=1.1, marker='o', ms=2.4, mew=0, label=lab)

# ---------- fig 1 ----------
fig, (a, b) = plt.subplots(2, 1, figsize=(W, 4.0))
for L, c, al in (('1', '#08519c', .8), ('2', '#3182bd', .55), ('4', '#6baed6', .4)):
    r = J['A'][L]; lineplot(a, [x['n'] - int(L) for x in r], [x['n'] * x['I'] for x in r], c, al, lab=f'$L={L}$')
a.axhline(np.pi**2 / 12, color='#444', lw=.8, ls='--', alpha=.7)
a.set_xscale('log'); a.set_xlabel('cycle length $m=k+1$', labelpad=1); a.set_ylabel(r'$n\,\mathcal{I}_{\rm gs}$'); a.set_ylim(0, .95)
for k, c, al in (('2', '#a50f15', .8), ('3', '#de2d26', .6), ('4', '#fb6a4a', .45), ('5', '#fc9272', .4)):
    r = J['B'][k]; lineplot(b, [x['n'] for x in r], [x['n']**4 * x['I'] for x in r], c, al, lab=f'$k={k}$')
b.axhline(2 * np.pi**2 / 3, color='#444', lw=.8, ls='--', alpha=.7)
b.set_xscale('log'); b.set_yscale('log'); b.set_xlabel('$n$', labelpad=1); b.set_ylabel(r'$n^4\,\mathcal{I}_{\rm gs}$'); b.set_ylim(4, 200)
for ax in (a, b): ax.grid(alpha=.15, lw=.4)
letters(a, b)
fig.subplots_adjust(left=.16, right=.97, top=.955, bottom=.08, hspace=.45); save(fig, 'fig_pre1')

# ---------- fig 2 ----------
ns = np.unique(np.geomspace(4, 2**17, 60).astype(int))
fig, (a, b) = plt.subplots(2, 1, figsize=(W, 4.0))
for g, ls, c in ((0, '-', '#252525'), (1, '--', '#54278f'), (2, '-.', '#2171b5'), (3, ':', '#238b45')):
    Wg = np.array([(np.arange(1, n - 1, dtype=float)**-g).sum() for n in ns]); H2 = np.array([(np.arange(1, n - 1, dtype=float)**-2.).sum() for n in ns])
    bar = 2 / (2 + Wg); I = 2 * H2 / (np.array([comb(int(n), 2) for n in ns]) * (2 + Wg)**2)
    a.plot(ns, bar, ls=ls, color=c, alpha=.8, lw=1.2, label=fr'$\gamma={g}$'); b.plot(ns, ns**2 * I, ls=ls, color=c, alpha=.8, lw=1.2, label=fr'$\gamma={g}$')
    if g > 1:
        a.axhline(2 / (2 + zeta(g)), color=c, lw=.6, alpha=.35); b.axhline(4 * zeta(2) / (2 + zeta(g))**2, color=c, lw=.6, alpha=.35)
a.set_xscale('log'); a.set_ylim(0, .72); a.set_ylabel(r'$\Delta F^\ddagger$'); a.set_xlabel('$n$', labelpad=1)
b.set_xscale('log'); b.set_ylim(0, .8); b.set_ylabel(r'$n^2\,\mathcal{I}_{\rm gs}$'); b.set_xlabel('$n$', labelpad=1)
for ax in (a, b): ax.grid(alpha=.15, lw=.4)
letters(a, b)
fig.subplots_adjust(left=.17, right=.97, top=.955, bottom=.08, hspace=.45); save(fig, 'fig_pre2')

# ---------- fig 3 ----------
rows = [('$P_9$', .32588, 0, .27297, .05291), ('(0,2)', .34598, .00017, .29054, .05526), ('(0,3)', .35098, .00095, .29721, .05283),
        ('(0,4)', .33746, .00197, .27970, .05579), ('(0,5)', .34379, .00090, .32845, .01444), ('(0,6)', .33704, .00077, .33114, .00512),
        ('(0,7)', .39377, 0, .39377, 0), ('(0,8) = $C_9$', .40252, .10917, .26308, .03027)]
lab = [r[0] for r in rows]; y = np.arange(len(rows))[::-1]
fig, (a, b) = plt.subplots(2, 1, figsize=(W, 4.6), gridspec_kw=dict(height_ratios=[1.25, 1]))
left = np.zeros(len(rows))
for j, (name, c) in enumerate(((r'within $G$ (exact global minima)', '#d7301f'), (r'within $H$ (other terminals)', '#9e9e9e'), ('between $G$ and $H$ means', '#4a90c2'))):
    v = np.array([r[2 + j] for r in rows]); a.barh(y, v, left=left, color=c, alpha=.75, lw=0, height=.7, label=name); left += v
a.set_yticks(y); a.set_yticklabels(lab); a.set_xlabel(r'contribution to terminal $\mathcal{I}$', labelpad=1); a.set_xlim(0, .45)
share = np.array([r[2] / r[1] for r in rows]) * 100
cols = ['#d7301f' if s > 0 else '#bbbbbb' for s in share]
b.barh(y, np.where(share > 0, share, np.nan), color=cols, alpha=.75, lw=0, height=.6)
b.set_xscale('log'); b.set_xlim(.01, 300); b.set_yticks(y); b.set_yticklabels(lab); b.set_xlabel(r'within-$G$ share of terminal $\mathcal{I}$ (%)', labelpad=1)
b.axvline(.6, color='#555', lw=.7, ls='--', alpha=.6); b.set_ylim(-.6, len(rows) + .4)
for ax in (a, b): ax.grid(axis='x', alpha=.15, lw=.4)
letters(a, b)
fig.subplots_adjust(left=.2, right=.97, top=.955, bottom=.075, hspace=.4); save(fig, 'fig_pre3')
print('done')
