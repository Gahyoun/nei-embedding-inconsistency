"""build_fig3_stack.py OUTDIR -- NEI against mean degree for the 63 non-road networks (top) and C_gnm against C_deg
(bottom), plus the pair-heterogeneity figure (S_vs_degree).
Inputs: results/typeA/census_165_nei_vs_nulls.csv (N, E, null means, C), results/typeA/block_audit_165.csv
(ten-block mean Ibar and first-block S_50), data/networks.csv (category).
Encoding (nei_style): real = filled, no edge, alpha 0.65; degree null = translucent fill + edge; ER-derived null =
edge only. Category -> colour and marker. No legend, no fitted lines.
"""
import re, sys, os
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = sys.argv[1]
STYLE = {"Collaboration": ("#e9c46a", "s"), "Social": ("#d45087", "D"), "Power": ("#6a5acd", "P"),
         "Infrastructure": ("#7fbf7b", "^"), "Transportation": ("#2a9d8f", "v"), "Brain": ("#1f4e79", "*"),
         "Retweet": ("#e76f51", "o"), "Interaction": ("#b07aa1", "X"), "Biological": ("#4c9f70", "p"),
         "Web": ("#8c6d31", "h"), "Chemistry": ("#c94f7c", "<"), "Ecology": ("#3d9970", ">"),
         "Economic": ("#7f7f7f", "d"), "Technological": ("#17557a", "8")}
SHADE = "#ebebeb"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
C = pd.read_csv(os.path.join(ROOT, 'results', 'typeA', 'census_165_nei_vs_nulls.csv')).set_index('network')
B = pd.read_csv(os.path.join(ROOT, 'results', 'typeA', 'block_audit_165.csv')).set_index('network')
NW = pd.read_csv(os.path.join(ROOT, 'data', 'networks.csv')).set_index('network')
C = C[C.group == 'non-road']
D = pd.DataFrame(dict(cat=NW.category.reindex(C.index), N=C.N, E=C.E, Ideg=C.I_deg_mean, Ignm=C.I_gnm_mean,
                      Sdeg=C.S_deg_mean, Sgnm=C.S_gnm_mean, Cdeg=C.C_deg, Cgnm=C.C_gnm,
                      Ibar=B.Ibar_real_10x50.reindex(C.index), S50=B.S_hat_50.reindex(C.index)))
for k in ('N', 'E', 'Ideg', 'Ignm', 'Sdeg', 'Sgnm', 'Cdeg', 'Cgnm', 'Ibar', 'S50'): D[k] = D[k].astype(float)
assert len(D) == 63 and D.notna().all().all(), D[D.isna().any(axis=1)].index.tolist()
D['k'] = 2 * D.E / D.N

mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
S0 = 18   # same marker area as panel (b) and C_geom


def ens(ax, x, yreal, ydeg, ygnm, cats):
    for xi, a, b, c, cat in zip(x, yreal, ydeg, ygnm, cats):
        col, mk = STYLE[cat]; s = S0 * (1.6 if mk == '*' else 1)
        ax.scatter(xi, c, s=s, marker=mk, facecolors='none', edgecolors=col, linewidths=0.8, alpha=0.85, zorder=2)
        ax.scatter(xi, b, s=s, marker=mk, facecolors=col, edgecolors=col, linewidths=0.7, alpha=0.32, zorder=3)
        ax.scatter(xi, a, s=s, marker=mk, facecolors=col, edgecolors='none', linewidths=0, alpha=0.65, zorder=4)


def letter(ax, t):
    ax.text(0.03, 0.96, t, transform=ax.transAxes, fontsize=9, va='top', ha='left')


W_IN, L, RM = 3.4, 0.56, 0.10           # figure width, left and right margins (in)
AW = W_IN - L - RM                       # common axes width (in)
TOP_H, GAP, BOT = AW * 3 / 4, 0.50, 0.45  # top panel 4:3 (width:height), gap with its x label, bottom margin
H_IN = 0.08 + TOP_H + GAP + AW + BOT
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([L / W_IN, (BOT + AW + GAP) / H_IN, AW / W_IN, TOP_H / H_IN])
ens(ax, D.k, D.Ibar, D.Ideg, D.Ignm, D.cat)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1, 1e3); ax.set_ylim(1e-3, 1)
ax.set_xlabel(r'average degree $\langle k\rangle$', labelpad=1.5); ax.set_ylabel(r'average NEI $\mathcal{I}$')
letter(ax, '(a)')
bx = fig.add_axes([L / W_IN, BOT / H_IN, AW / W_IN, AW / H_IN])
x, y = D.Cdeg.values, D.Cgnm.values
lo = 10 ** (np.floor(np.log10(min(x.min(), y.min())) * 2) / 2); hi = 10 ** (np.ceil(np.log10(max(x.max(), y.max())) * 2) / 2)
bx.set_xscale('log'); bx.set_yscale('log'); bx.set_xlim(lo, hi); bx.set_ylim(lo, hi)
bx.fill([lo, 1, 1], [lo, 1, lo], color=SHADE, lw=0, zorder=0)
bx.axvline(1, color='0.55', lw=0.5, ls=':', zorder=1); bx.axhline(1, color='0.55', lw=0.5, ls=':', zorder=1)
for xi, yi, c in zip(x, y, D.cat):
    col, mk = STYLE[c]
    bx.scatter(xi, yi, s=18 * (1.6 if mk == '*' else 1), marker=mk, facecolors=col, edgecolors='none', linewidths=0, alpha=0.65, zorder=3)
bx.set_xlabel(r'$\mathcal{C}_{\rm deg}=\bar{\mathcal{I}}_{\rm real}/\langle\mathcal{I}\rangle_{\rm deg}$', labelpad=1.5)
bx.set_ylabel(r'$\mathcal{C}_{\rm gnm}=\bar{\mathcal{I}}_{\rm real}/\langle\mathcal{I}\rangle_{\rm gnm}$')
letter(bx, '(b)')
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'typeA_fig3_stack.{ext}'), dpi=300 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.02)
plt.close(fig)

# SM: pair heterogeneity, same width and height as the top panel
H2 = 0.08 + TOP_H + BOT
fig = plt.figure(figsize=(W_IN, H2))
cx = fig.add_axes([L / W_IN, BOT / H2, AW / W_IN, TOP_H / H2])
ens(cx, D.k, D.S50, D.Sdeg, D.Sgnm, D.cat)
cx.set_xscale('log'); cx.set_yscale('log'); cx.set_xlim(1, 1e3)
cx.set_xlabel(r'average degree $\langle k\rangle$', labelpad=1.5); cx.set_ylabel(r'pair heterogeneity $\mathcal{S}$')
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'S_vs_degree.{ext}'), dpi=300 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.02)
tri = ((D.Cdeg < 1) & (D.Cgnm < D.Cdeg)).sum()
print(dict(n=len(D), triangle=int(tri), lim=(lo, hi), I_range=(D.Ibar.min(), D.Ibar.max()), S_range=(D.S50.min(), D.S50.max()),
           both_below=int(((D.Ibar < D.Ideg) & (D.Ibar < D.Ignm)).sum()), S_above=int(((D.S50 > D.Sdeg) & (D.S50 > D.Sgnm)).sum())))
