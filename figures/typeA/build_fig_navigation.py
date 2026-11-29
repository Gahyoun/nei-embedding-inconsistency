"""build_fig_navigation.py -- greedy routing on the terminal configurations of the 84-network routing sample against
sqrt(I). (a) CV of the success rate p_s over the M=500 configurations, dotted line CV = sqrt(I), numerical-floor band;
(b) journey-outcome variability nu_pair.
Input: data/figures/nav_pair_analysis.json. Output: out/fig_navigation.{pdf,png}.
Encoding (nei_style): category colour and marker, filled, no edge, alpha 0.65; Asian road networks as vermilion circles.
Networks with sqrt(I) < 1e-3 lie outside the plotted range but are kept in the correlations.
"""
import json, os, sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(R, 'figures', 'typeB'))
import nei_style as NS
A = json.load(open(os.path.join(R, 'data', 'figures', 'nav_pair_analysis.json')))['networks']
ROAD = '#D55E00'; FLOOR = 1.6e-4; X0, X1 = 1e-3, 1.0
mpl.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.linewidth': 0.6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.4, 4.6), sharex=True, gridspec_kw=dict(hspace=0.16))
for r in A:
    x = np.sqrt(r['I'])
    if x < X0: continue
    col, mk = (ROAD, 'o') if r['cat'] == 'Road' else NS.STYLE[r['cat']]
    s = 16 * (1.6 if mk == '*' else 1)
    ax.scatter(x, max(r['cv_ps'], FLOOR * 0.75), s=s, marker=mk, c=col, edgecolors='none', alpha=0.65, zorder=3)
    bx.scatter(x, r['nu_pair'], s=s, marker=mk, c=col, edgecolors='none', alpha=0.65, zorder=3)
ax.plot([X0, X1], [X0, X1], ':', color='0.3', lw=0.8); ax.axhspan(5e-5, FLOOR, color='0.88', lw=0, zorder=0)
ax.set(xscale='log', yscale='log', xlim=(X0, X1), ylim=(5e-5, 1), ylabel=r'${\rm CV}[p_s]$')
bx.set(xscale='log', ylim=(-0.03, 1.0), xlabel=r'pair-distance fluctuation $\sqrt{\mathcal{I}}$', ylabel=r'$\nu_{\rm pair}$')
for a_, t in ((ax, '(a)'), (bx, '(b)')): a_.text(0.04, 0.95, t, transform=a_.transAxes, va='top', fontsize=9)
os.makedirs(os.path.join(R, 'out'), exist_ok=True)
for e in ('pdf', 'png'): fig.savefig(os.path.join(R, 'out', f'fig_navigation.{e}'), dpi=300, bbox_inches='tight')
I = [r['I'] for r in A]
print(dict(n=len(A), rho_cv=round(spearmanr(I, [r['cv_ps'] for r in A])[0], 3), rho_nu=round(spearmanr(I, [r['nu_pair'] for r in A])[0], 3)))
