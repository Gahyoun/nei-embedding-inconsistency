"""build_fig_dim_empirical.py VALUES_CSV STYLE_PY OUTDIR --
(VALUES_CSV = data/figures/fig_dim_empirical_values.csv, STYLE_PY = figures/typeB/nei_style.py) one small panel per category; at each p a
violin of log10 m(p) over the category's networks, and the violins of adjacent p joined alluvial-like by a ribbon whose
upper and lower edges follow the category's maximum and minimum (smooth step), translucent in the category colour.
Networks are drawn as markers on the violins; no median or trend line. Open markers right of the violins at p = 2, 3, 4:
C_deg(p) of the same networks (same log axis). Style: no panel titles, letters (a)-(n) in the ORDER of SM Sec. I. m(2) = 1 by definition, so every
ribbon pinches at p = 2. Values below 10^-3 (ENZYMES-g295/g297 at p = 5, numerical floor) are clipped to the axis edge.
2026-11-16 (user): left axis exactly 10^-3..10^2; right axis 10^-1.5..10^1, i.e. half the left scale, so both have six
ticks at the same heights and 1 at the same height (one dotted line marks m = 1 and C_deg = 1). Points outside an axis
are drawn on its edge (clip_on=False keeps the whole marker). Input: build_dim_values.py output (all p, all nulls finished).
"""
import sys, os, importlib.util
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

CSV, STY, OUT = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('nei_style', STY); NS = importlib.util.module_from_spec(spec); spec.loader.exec_module(NS)
STYLE, ORDER = NS.STYLE, [c for c in NS.ORDER if c != 'Road']
D = pd.read_csv(CSV, index_col=0)
ps = np.array([1, 2, 3, 4, 5]); LO, HI = -3.0, 2.0; CLO, CHI = -1.5, 1.0   # right = half the left scale: same 6 ticks, 1 at the same height
mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 7.5, 'axes.labelsize': 8, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': 0.5,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42})
cats = [c for c in ORDER if (D.cat == c).any()]
nc = 2; nr = int(np.ceil(len(cats) / nc))   # 7 rows x 2 columns (2026-11-13)
FW = 3.375; FH = 0.98 * nr + 0.35   # single-column width, fixed canvas (2026-11-19)
fig, axs = plt.subplots(nr, nc, figsize=(FW, FH), sharex=True, sharey=True,
                        gridspec_kw=dict(wspace=0.06, hspace=0.08, left=0.115, right=0.875, top=0.995, bottom=0.26 / FH + 0.005))
axs = axs.ravel(); TX = []
t = np.linspace(0, 1, 40); sm = 3 * t ** 2 - 2 * t ** 3
W = 0.36; XM, XC = 0.09, 0.14   # markers right of the p line: m(p) open, C_deg(p) filled
for ax, c in zip(axs, cats):
    col, mk = STYLE[c]; G = D[D.cat == c]
    V = {p: np.clip(np.log10(G[f'm{p}'].dropna().values), LO, HI) for p in ps}
    # ribbons between adjacent p: envelope = [min, max] of the category, edges joined by a smooth step
    for a, b in zip(ps[:-1], ps[1:]):
        if not len(V[a]) or not len(V[b]): continue
        x = a + (b - a) * t
        lo_ = V[a].min() + (V[b].min() - V[a].min()) * sm; hi_ = V[a].max() + (V[b].max() - V[a].max()) * sm
        ax.fill_between(x, lo_, hi_, color=col, alpha=0.10, lw=0, zorder=1)
    for p in ps:
        v = V[p]
        if len(v) >= 2 and np.ptp(v) > 1e-9:
            yy = np.linspace(v.min(), v.max(), 120); d = gaussian_kde(v, bw_method=0.6)(yy); d = W * d / d.max()
            ax.fill_betweenx(yy, p - d, p, color=col, alpha=0.25, lw=0, zorder=2)   # half violin, left of the p line (2026-11-14)
        # m(p) of each network as a short horizontal tick over the half violin (2026-11-19, replaces open markers)
        ax.hlines(v, p - 0.30, p - 0.02, colors=col, lw=0.6, alpha=0.85, zorder=3, clip_on=False)
    tx = ax.twinx(); TX.append(tx)
    for p in [q for q in ps if f'Cdeg{q}' in G]:
        cv = G[f'Cdeg{p}'].dropna().values
        if len(cv): tx.scatter(np.full(len(cv), p + XC), np.clip(np.log10(np.maximum(cv, 1e-300)), CLO, CHI),   # outside the right axis: drawn on its edge
                               s=9 * (1.6 if mk == '*' else 1), marker=mk,
                               color=col, edgecolors='none', linewidths=0, alpha=0.45, zorder=4, clip_on=False)
    tx.set_ylim(CLO, CHI); tx.set_yticks(np.arange(CLO, CHI + 0.01, 0.5))
    tx.set_yticklabels(['', r'$10^{-1}$', '', r'$1$', '', r'$10^{1}$'], fontsize=6, color='0.35')
    tx.tick_params(axis='y', colors='0.35', direction='in')
    if cats.index(c) % 2 == 0: tx.set_yticklabels([])   # right axis is identical in every panel: labels on the right column only
    ax.text(0.96, 0.95, f'({chr(97 + cats.index(c))})', transform=ax.transAxes, fontsize=7, va='top', ha='right')
    ax.axhline(0, color='0.6', lw=0.4, ls=':', zorder=0)
for ax in axs[len(cats):]: ax.axis('off')
for ax in axs[:len(cats)]:
    ax.set_xlim(0.5, 5.6); ax.set_ylim(LO, HI)
    ax.set_xticks(ps); ax.set_yticks([-3, -2, -1, 0, 1, 2]); ax.set_yticklabels([r'$10^{-3}$', '', r'$10^{-1}$', '', r'$10^{1}$', ''])
fig.supxlabel(r'embedding dimension $p$', fontsize=8, y=0.004, va='bottom')
fig.supylabel(r'$m(p)$ (ticks, violins; left axis)', fontsize=8, x=0.004, ha='left')
fig.text(0.996, 0.5, r'$\mathcal{C}_{\rm deg}(p)$ (filled, right axis)', rotation=90, va='center', ha='right', fontsize=8, color='0.35')
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'fig_dim_empirical.{ext}'), dpi=300 if ext == 'png' else None)   # no tight crop: width stays 3.375 in
print(len(cats), {c: int((D.cat == c).sum()) for c in cats})
