"""fig_decay.py -- APS single column, panels stacked; no legend or in-plot text (all encodings in the caption).
I_gs = phi * kappa (reads decay_decomposition.json). Colours: I black, phi blue, kappa orange.
(a) tail fixed L=1,2,4 (darker = smaller L); (b) cycle fixed k=2..5 (darker = smaller k); (c) weighted P_n+(0,2), gamma=0,1,2,3 = solid, dashed, dash-dot, dotted."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); J = json.load(open(os.path.join(H, 'decay_decomposition.json')))
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'mathtext.fontset': 'cm'})
C = {'I': '#222222', 'phi': '#2c7fb8', 'kappa': '#e6550d'}
fig, axs = plt.subplots(3, 1, figsize=(3.75, 6.0))
def draw(ax, rows, alpha, ls='-', q=('I', 'phi', 'kappa')):
    n = np.array([r['n'] for r in rows])
    for key in q: ax.plot(n, [r[key] for r in rows], ls=ls, color=C[key], alpha=alpha, lw=1.1, marker='o', ms=2.2, mew=0)
for L, al in (('1', .75), ('2', .45), ('4', .25)): draw(axs[0], J['A'][L], al)
for k, al in (('2', .75), ('3', .55), ('4', .4), ('5', .25)): draw(axs[1], J['B'][k], al)
for g, ls in (('0', '-'), ('1', '--'), ('2', '-.'), ('3', ':')): draw(axs[2], J['C'][g], .7, ls=ls, q=('I', 'kappa'))
draw(axs[2], J['C']['0'], .7, q=('phi',))
for ax, t in zip(axs, 'abc'):
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('$n$', labelpad=1); ax.grid(alpha=.15, lw=.4)
    ax.text(-.155, 1.1, f'({t})', transform=ax.transAxes, fontsize=7.5, va='top')
axs[0].set_ylim(5e-5, 3); axs[1].set_ylim(1e-15, 3); axs[2].set_ylim(1e-22, 3)
axs[0].set_xlim(6, 6000); axs[1].set_xlim(6, 6000); axs[2].set_xlim(6, 2e5)
fig.subplots_adjust(left=.16, right=.97, top=.965, bottom=.06, hspace=.45)
out = os.path.join(H, 'fig_decay.png'); fig.savefig(out, dpi=300); fig.savefig(out.replace('.png', '.pdf')); fig.savefig(out.replace('.png', '_site.png'), dpi=250)
print(out)
