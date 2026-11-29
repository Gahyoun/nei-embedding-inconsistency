"""build_figSM_B_scatter.py -- 2026-11-17 (width W1 = 3.375 in and grey floor band 2026-11-19): SM Fig. hessian_sm as plain scatter, one figure per category (non-road, road).
One point per network = median over its 500 terminals; canonical encoding (nei_style): category colour and marker (road: circles
coloured by region); real filled without edge, degree-preserving translucent fill + edge, G(n,m) edge only. N axis 10..10^4 (2026-11-19).  No trend lines, no shaded fields.
(a) lambda_tilde_1 = lambda_1 / <lambda>_+ (removes the O(N) scale of the all-pairs Hessian); medians <= 0 drawn on the floor
    below the dotted line.  (b) PN_1.
Output: typeB_resSM_B_{nonroad,road}_scatter.{pdf,png} in figs_1116.  Run from Project-HONE.
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
HB = os.path.join(os.getcwd(), 'Hessian-basin measure'); sys.path.insert(0, HB)
import fig_style as FA, fig_results3 as R3
OUT = os.environ.get('OUT_DIR', os.path.join(os.getcwd(), 'NEI-typeB-census63-2026-11-14', 'figs_1116'))
T = pd.read_csv(os.path.join(HB, 'data', 'typeB_results', 'typeB_terminal_hessian.csv.gz'))
KM = pd.read_csv(os.environ['KCSV']).set_index('net').k
g = T.groupby(['kind', 'net']).agg(N=('N', 'first'), road=('road', 'first'), cat=('cat', 'first'), region=('region', 'first'),
                                   lt1=('lt1', 'median'), pr1=('pr1', 'median')).reset_index()
FLOOR, CUT = 2e-7, 4e-7
YL1, YPR, XL = (1e-7, 1.0), (0.7, 3e3), (10, 1e4)
AL, S = 0.65, 11
import nei_style as NS


def colmk(r):
    return (FA.REGION_COLOR[FA.region_of(r['region'])], 'o') if r['road'] else NS.sty(r['cat'])


def draw(ax, x, y, c, m, kind):
    # canonical encoding (nei_style): real filled without edge; degree null translucent fill + edge; G(n,m) edge only
    if kind == 0: ax.scatter(x, y, marker=m, s=S, facecolors=c, edgecolors='none', linewidths=0, alpha=AL, zorder=4, clip_on=False)
    elif kind == 1: ax.scatter(x, y, marker=m, s=S, facecolors=c, edgecolors=c, linewidths=0.5, alpha=0.32, zorder=3, clip_on=False)
    else: ax.scatter(x, y, marker=m, s=S, facecolors='none', edgecolors=c, linewidths=0.55, alpha=AL, zorder=2, clip_on=False)


g['k'] = g.net.map(KM)
assert g.k.notna().all()
for road, fn, XK in ((False, 'nonroad', (1, 1e3)), (True, 'road', (1.9, 3.8))):
    with mpl.rc_context(FA.RC):
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(FA.W1, 5.4),
                                gridspec_kw=dict(hspace=0.0, left=0.165, right=0.975, top=0.988, bottom=0.07, height_ratios=(1, 1, 0.8)))
        a, b, c = axs
        a.axhspan(YL1[0], CUT, color='0.90', lw=0, zorder=0); a.axhline(CUT, color=FA.GREY, lw=0.6, ls=':', zorder=1)
        a.text(0.02, FLOOR, r'$\leq0$', transform=a.get_yaxis_transform(), fontsize=6.5, color='0.35', va='center', ha='left')
        for k in (2, 1, 0):
            sub = g[(g.kind == k) & (g.road == road)]
            for (cc, mk), h in sub.groupby(sub.apply(colmk, axis=1)):
                draw(a, h.k, np.where(h.lt1 > 0, h.lt1, FLOOR), cc, mk, k)
                draw(b, h.k, h.pr1, cc, mk, k)
        r0 = g[(g.kind == 0) & (g.road == road)].set_index('net'); r1 = g[(g.kind == 1) & (g.road == road)].set_index('net').reindex(r0.index)
        ok = (r0.lt1 > 0) & (r1.lt1 > 0); r0 = r0[ok]; q = r0.lt1 / r1.lt1[ok]
        for (cc, mk), h in r0.groupby(r0.apply(colmk, axis=1)):
            draw(c, h.k, q.loc[h.index], cc, mk, 0)
        c.axhline(1, color=FA.GREY, lw=0.6, ls=':', zorder=1)
        a.set(ylim=YL1, yscale='log'); a.set_ylabel(r'$\tilde\lambda_1=\lambda_1/\bar\lambda_+$')
        b.set(ylim=YPR, yscale='log'); b.set_ylabel(r'$\mathrm{PN}_1$')
        c.set(yscale='log', ylim=(0.02, 50)); c.set_ylabel(r'$\tilde\lambda_1^{\rm real}/\tilde\lambda_1^{\rm deg}$')
        for ax in axs: ax.set_xscale('log'); ax.set_xlim(*XK)
        c.set_xlabel(r'$\langle k\rangle$')
        for ax, s_ in zip(axs, ('(a)', '(b)', '(c)')):
            FA.logticks(ax, x=not road); FA.letter(ax, s_)
        if road:
            from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
            c.xaxis.set_major_locator(FixedLocator([2, 2.5, 3, 3.5])); c.xaxis.set_minor_locator(NullLocator())
            c.set_xticklabels(['2', '2.5', '3', '3.5'])
        else:
            c.set_xticks([1, 10, 1e2, 1e3])
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(OUT, f'typeB_explore_{fn}_scatter_k.{ext}'), dpi=300)
        plt.close(fig)
print('ok')
