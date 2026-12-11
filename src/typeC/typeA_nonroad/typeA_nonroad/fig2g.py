"""Section 2g figure: per network, the mean 2D stress split into the part the 2d bound certifies (solid) and the rest of
the actual 2D -> unconstrained loss (light), for the empirical graph and the four census nulls."""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(H, '..', '..')
sys.path[:0] = [os.path.join(W, 'repo/figures/typeB'), os.path.join(W, 'f1201')]
import nei_style as NS, fig_style as FA
TA = pd.read_csv(f'{H}/typeA_nonroad_psat_N2000.csv', index_col=0)
rows = [('real', 'cert50', 'gap50')] + [(m, f'cert_gap_{m}', f'gap_{m}') for m in ('gnm', 'deg', 'psbm', 'sbm')]
D = TA.dropna(subset=['gap_deg', 'gap_gnm']).copy()
order = [c for c in NS.ORDER if c in set(D.category)]
D['co'] = D.category.map({c: i for i, c in enumerate(order)}); D = D.sort_values(['co', 'n'], ascending=[False, False])
ALPHA = {'real': 0.85, 'gnm': 0.30, 'deg': 0.42, 'psbm': 0.54, 'sbm': 0.66}
nb = len(rows); hb = 0.8 / nb
with mpl.rc_context(FA.RC):
    fig, ax = plt.subplots(figsize=(3.6, 0.36 * len(D) + 0.8), gridspec_kw=dict(left=0.37, right=0.97, top=0.99, bottom=0.06))
    for k, (nm, r) in enumerate(D.iterrows()):
        col = NS.sty(r.category)[0]
        for q, (m, cc, gc) in enumerate(rows):
            if not (np.isfinite(r.get(cc, np.nan)) and np.isfinite(r.get(gc, np.nan))): continue
            y = k + 0.4 - (q + 0.5) * hb
            ax.barh(y, r[cc], height=hb * 0.92, color=col, alpha=ALPHA[m], lw=0)
            ax.barh(y, r[gc] - r[cc], left=r[cc], height=hb * 0.92, facecolor='none', edgecolor=col, alpha=ALPHA[m], lw=0.5)
    ax.set_yticks(range(len(D))); ax.set_yticklabels(D.index, fontsize=6.5)
    for t, c in zip(ax.get_yticklabels(), D.category): t.set_color(NS.sty(c)[0])
    ax.set(xlim=(0, 1), ylim=(-0.6, len(D) - 0.4), xlabel='fraction of mean 2D stress'); ax.tick_params(axis='y', length=0)
    fig.savefig(f'{H}/fig_gap_split.png', dpi=250); fig.savefig(f'{H}/fig_gap_split.pdf')
print(len(D), D[[c for _, c, _ in rows]].notna().sum().to_dict())
