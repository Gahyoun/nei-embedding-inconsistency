"""build_road_stack.py OUTDIR -- road-network figure as a three-panel stack matching the main null-contrast figure:
  (a) 4:3  NEI against mean degree, (b) 4:3  pair heterogeneity S against mean degree,
  (c) 1:1  C_gnm against C_deg (light-grey triangle C_gnm < C_deg < 1, dotted C = 1, no y = x line).
Inputs: results/typeA/census_165_nei_vs_nulls.csv (road rows; I and S from M=500) and data/networks.csv (continent).
The seven networks at the numerical floor (mark "†", no C) are left out of all panels.
Encoding: continent colour, circles; real = filled, no edge, alpha 0.65; degree null = translucent fill + edge;
ER-derived null = edge only. No legend, no fitted lines.
"""
import re, sys, os
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = sys.argv[1]
COL = {"Asia": "#D55E00", "Africa": "#E69F00", "Europe": "#0072B2", "LatinAmerica": "#009E73", "US": "#CC79A7",
       "RoadOther": "#666666"}
SHADE = "#ebebeb"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
C = pd.read_csv(os.path.join(ROOT, 'results', 'typeA', 'census_165_nei_vs_nulls.csv'), keep_default_na=False).set_index('network')
NW = pd.read_csv(os.path.join(ROOT, 'data', 'networks.csv'), keep_default_na=False).set_index('network')
C = C[C.group == 'road']
f = lambda c: pd.to_numeric(C[c], errors='coerce')
D = pd.DataFrame(dict(name=C.index, cont=NW.region.reindex(C.index).replace({'other': 'RoadOther', '': 'RoadOther'}).values, N=f('N').values, E=f('E').values,
                      I=f('I_real').values, Ideg=f('I_deg_mean').values, Ignm=f('I_gnm_mean').values, S=f('S_real').values,
                      Sdeg=f('S_deg_mean').values, Sgnm=f('S_gnm_mean').values, Cdeg=f('C_deg').values, Cgnm=f('C_gnm').values,
                      floor=C.marks.str.contains('†').values))
assert len(D) == 102 and D.cont.isin(list(COL)).all(), (len(D), sorted(set(D.cont) - set(COL)))
D = D[~D.floor].copy(); assert len(D) == 95, len(D)
D['k'] = 2 * D.E / D.N

mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
S0 = 18


def ens(ax, x, a, b, c, conts):
    for xi, ai, bi, ci, ct in zip(x, a, b, c, conts):
        col = COL[ct]
        ax.scatter(xi, ci, s=S0, marker='o', facecolors='none', edgecolors=col, linewidths=0.8, alpha=0.85, zorder=2)
        ax.scatter(xi, bi, s=S0, marker='o', facecolors=col, edgecolors=col, linewidths=0.7, alpha=0.32, zorder=3)
        ax.scatter(xi, ai, s=S0, marker='o', facecolors=col, edgecolors='none', linewidths=0, alpha=0.65, zorder=4)


def letter(ax, t):
    ax.text(-0.17, 1.01, t, transform=ax.transAxes, fontsize=9, va='bottom', ha='left')   # outside, top-left


def dec(v, lo=True):
    return 10 ** (np.floor(np.log10(np.nanmin(v)) * 2) / 2) if lo else 10 ** (np.ceil(np.log10(np.nanmax(v)) * 2) / 2)


W_IN, L, RM = 3.4, 0.56, 0.10
AW = W_IN - L - RM; RH = AW * 3 / 4; GAP, BOT = 0.50, 0.45; SGAP = 0.07   # (a)-(b) share the <k> axis (2026-11-13)
H_IN = 0.22 + RH + SGAP + RH + GAP + AW + BOT
fig = plt.figure(figsize=(W_IN, H_IN))
xlim = (1.8, 4.0)   # road <k> spans 2.1-3.4; a decade-wide axis would leave the panels mostly empty
ax = fig.add_axes([L / W_IN, (BOT + AW + GAP + RH + SGAP) / H_IN, AW / W_IN, RH / H_IN])
ens(ax, D.k, D.I, D.Ideg, D.Ignm, D.cont)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(*xlim)
ax.set_ylabel(r'average NEI $\mathcal{I}$'); letter(ax, '(a)')
bx = fig.add_axes([L / W_IN, (BOT + AW + GAP) / H_IN, AW / W_IN, RH / H_IN])
ens(bx, D.k, D.S, D.Sdeg, D.Sgnm, D.cont)
bx.set_xscale('log'); bx.set_yscale('log'); bx.set_xlim(*xlim)
for a_ in (ax, bx):
    a_.set_xticks([2, 3, 4]); a_.set_xticklabels(['2', '3', '4']); a_.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.tick_params(axis='x', labelbottom=False)
bx.set_xlabel(r'average degree $\langle k\rangle$', labelpad=1.5); bx.set_ylabel(r'pair heterogeneity $\mathcal{S}$'); letter(bx, '(b)')
cx = fig.add_axes([L / W_IN, BOT / H_IN, AW / W_IN, AW / H_IN])
x, y = D.Cdeg.values, D.Cgnm.values
lo, hi = min(dec(x), dec(y)), max(dec(x, False), dec(y, False))
cx.set_xscale('log'); cx.set_yscale('log'); cx.set_xlim(lo, hi); cx.set_ylim(lo, hi)
cx.fill([lo, 1, 1], [lo, 1, lo], color=SHADE, lw=0, zorder=0)
cx.axvline(1, color='0.55', lw=0.5, ls=':', zorder=1); cx.axhline(1, color='0.55', lw=0.5, ls=':', zorder=1)
for xi, yi, ct in zip(x, y, D.cont):
    cx.scatter(xi, yi, s=S0, marker='o', facecolors=COL[ct], edgecolors='none', linewidths=0, alpha=0.65, zorder=3)
cx.set_xlabel(r'$\mathcal{C}_{\rm deg}=\bar{\mathcal{I}}_{\rm real}/\langle\mathcal{I}\rangle_{\rm deg}$', labelpad=1.5)
cx.set_ylabel(r'$\mathcal{C}_{\rm gnm}=\bar{\mathcal{I}}_{\rm real}/\langle\mathcal{I}\rangle_{\rm gnm}$'); letter(cx, '(c)')
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'typeA_figS_road_stack.{ext}'), dpi=300 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.02)
st = dict(n=len(D), below_both=int(((D.I < D.Ideg) & (D.I < D.Ignm)).sum()), Cdeg_lt1=int((D.Cdeg < 1).sum()),
          med_Cdeg=float(D.Cdeg.median()), above_diag=int((D.Cgnm > D.Cdeg).sum()),
          triangle=int(((D.Cgnm < D.Cdeg) & (D.Cdeg < 1)).sum()), both_lt1=int(((D.Cdeg < 1) & (D.Cgnm < 1)).sum()),
          S_above_both=int(((D.S > D.Sdeg) & (D.S > D.Sgnm)).sum()), Clim=(lo, hi), klim=xlim,
          Imin=float(D.I.min()), Smin=float(D.S.min()))
print(st)
D.to_csv(os.path.join(OUT, 'typeA_figS_road_stack_values.csv'), index=False)
