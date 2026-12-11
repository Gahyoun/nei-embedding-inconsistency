"""fig_mirror.py [P] [NMAX] -- P_n+(0,k) on a fixed NMAX x NMAX matrix (default 100; axes 1..NMAX, origin lower), filled with
whatever has been computed so far.
  upper-left triangle  (y > x): x = k, y = n -> share of p=P restarts reaching the lowest p=P stress
                                 (Greys reversed: 1 = white, 0 = black). P = 2 default.
  lower-right triangle (x > y): x = n, y = k -> global minimum over all dimensions:
       border colour = its rank (one sequential colormap per rank: rank 2 Reds, highest rank Blues, others in between), border alpha 0.4;
       fill = that colormap at log10(F_{p=2} - F_global) (white = 0: the planar p=2 minimum is the global one);
       hatched fill = rank known but F_{p=2} not computed yet.
  k = 1 is the plain path P_n (edge (0,1) already exists): rank 1 exactly (straight line, stress 0).
  diagonal (k = n): not a graph -> grey with diagonal hatching. Pale cyan: not computed yet.
Sources: restarts_p2p5.json (p=2, n<=50, with p escalation), survey_p2.json (p=2, n>50), survey_k1.json + survey_k1_fix.json (k=1), survey_rank.json
(rank map), survey_pP.json (P=3,4,5). (2026-11-27)"""
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import PatchCollection
from matplotlib.cm import ScalarMappable
H = os.path.dirname(os.path.abspath(__file__)); P = int(sys.argv[1]) if len(sys.argv) > 1 else 2
NM = int(sys.argv[2]) if len(sys.argv) > 2 else 100
ld = lambda f: json.load(open(os.path.join(H, f))) if os.path.exists(os.path.join(H, f)) else {}
old = ld('restarts_p2p5.json').get('survey', {}); k1 = {**ld('survey_k1.json'), **ld('survey_k1_fix.json')}; rk = ld('survey_rank.json')
p2 = {**ld('survey_p2.json'), **old, **k1}; sh = p2 if P == 2 else ld(f'survey_p{P}.json')

def glob(n, k):
    """(rank, F_global) of the global minimum over all dimensions; rank 0 = not certified; None = unknown"""
    if k == 1: return 1, 0.0
    key = f'{n},{k}'
    if key in rk: return (rk[key]['rank'] if rk[key]['rank'] is not None else 0), rk[key]['F_global']
    v = old.get(key)
    if v is None: return None
    if v['cert_lmin'] >= 1e-8: return 2, v['F_min']
    for p, e in sorted(v.get('escalate', {}).items()):
        if e['cert'] >= 1e-8: return e['rank'], e['F_min']
    if v.get('cert_p3', -1) >= 1e-8: return v['rank_p3'], v['F_min_p3']
    return None

up = np.full((NM, NM), np.nan); cells = []                          # cells: (x=n, y=k, rank, dF or None)
for n in range(2, NM + 1):
    for k in range(1, n):
        key = f'{n},{k}'
        if key in sh: up[n - 1, k - 1] = sh[key]['share_gs']
        g = glob(n, k)
        if g is None: continue
        dF = None
        if key in p2:
            d = p2[key]['F_min'] - g[1]; dF = d if d > 1e-9 * max(1.0, g[1]) else 0.0
        cells.append((n, k, g[0], dF))
ranks = sorted({c[2] for c in cells if c[2] > 0}); has_unc = any(c[2] == 0 for c in cells)
# one sequential colormap per rank: rank 2 = Reds, highest rank = Blues, ranks in between from MID (rainbow order); rank 1 = grey
MID = ['Oranges', 'Greens', 'Purples', 'BuGn', 'PuBu']
Rmax = max(ranks + [3]); CM = {1: plt.get_cmap('Greys'), 2: plt.get_cmap('Reds'), Rmax: plt.get_cmap('Blues')}
for i, r in enumerate(range(3, Rmax)): CM[r] = plt.get_cmap(MID[i % len(MID)])
RC = {r: CM[r](.8) for r in CM}                                       # border colour of each rank
UNC = to_rgba('#555555')
pos = [c[3] for c in cells if c[3]]; L0 = np.floor(np.log10(min(pos))) if pos else -7; L1 = np.ceil(np.log10(max(pos))) if pos else 0
shade = lambda d: 0.0 if d == 0 else .15 + .85 * np.clip((np.log10(d) - L0) / (L1 - L0), 0, 1)   # position in the rank's colormap

# ---- APS single-column layout: 3.75 in wide, square matrix panel ----
plt.rcParams.update({'font.size': 6.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'hatch.linewidth': .35,
                     'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
W = 3.75; side = 2.3; lm, bm, tm = .42, .36, .06; Hh = bm + side + tm
fig = plt.figure(figsize=(W, Hh)); ax = fig.add_axes([lm / W, bm / Hh, side / W, side / Hh])
ext = [.5, NM + .5, .5, NM + .5]
known = np.isfinite(up).copy()
for n, k, r, d in cells: known[k - 1, n - 1] = True
ax.imshow(np.where(known, 1.0, 0.0), cmap=ListedColormap(['#d6ecf3', '#ffffff']), vmin=0, vmax=1, extent=ext, origin='lower', interpolation='nearest')
im = ax.imshow(np.ma.masked_invalid(up), cmap='Greys_r', vmin=0, vmax=1, alpha=.85, extent=ext, origin='lower', interpolation='nearest')
fc, ec, rects, pend = [], [], [], []
for n, k, r, d in cells:
    base = RC[r] if r > 0 else UNC
    rects.append(Rectangle((n - .5, k - .5), 1, 1))
    fc.append(CM[r](shade(d)) if (r > 0 and d is not None) else (1, 1, 1, 1)); ec.append((*base[:3], .4))
    if d is None: pend.append(Rectangle((n - .5, k - .5), 1, 1))
lw = .25 if NM > 50 else .6
ax.add_collection(PatchCollection(rects, facecolors=fc, edgecolors=ec, linewidths=lw))
if pend: ax.add_collection(PatchCollection(pend, facecolors='none', edgecolors=(0, 0, 0, .3), hatch='....', linewidths=0))
# diagonal k = n: not a graph -> grey with diagonal hatching
ax.add_collection(PatchCollection([Rectangle((i - .5, i - .5), 1, 1) for i in range(1, NM + 1)], facecolors='#b0b0b0',
                                  edgecolors=(.25, .25, .25, .8), hatch='//////', linewidths=0))
step = 20 if NM > 40 else 5
tk = list(range(step, NM + 1, step))
ax.set_xticks(tk); ax.set_yticks(tk); ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
ax.set_xlabel('upper-left: $k$  ·  lower-right: $n$', labelpad=1.5); ax.set_ylabel('upper-left: $n$  ·  lower-right: $k$', labelpad=1.5)
x0 = lm + side + .06
cax = fig.add_axes([x0 / W, bm / Hh, .06 / W, side / Hh]); cb = fig.colorbar(im, cax=cax)
cb.set_label(f'share at lowest stress ($p={P}$)', fontsize=6, labelpad=1.5); cb.ax.tick_params(labelsize=5.5, width=.5, length=1.8)
x1 = x0 + .06 + .36
for j, r in enumerate([r for r in ranks if r >= 3]):                 # fill scale per non-planar rank (rank 1, 2: F_{p=2} = F_global)
    cm_r = LinearSegmentedColormap.from_list(f'r{r}', [CM[r](.15 + .85 * t) for t in np.linspace(0, 1, 64)])
    cax2 = fig.add_axes([(x1 + j * .5) / W, bm / Hh, .06 / W, side / Hh])
    cb2 = fig.colorbar(ScalarMappable(norm=Normalize(L0, L1), cmap=cm_r), cax=cax2)
    cb2.set_ticks(np.arange(L0, L1 + 1, 2 if L1 - L0 > 5 else 1)); cb2.set_ticklabels([f'$10^{{{int(e)}}}$' for e in np.arange(L0, L1 + 1, 2 if L1 - L0 > 5 else 1)])
    cb2.ax.tick_params(labelsize=5.5, width=.5, length=1.8); cb2.set_label(f'$F_{{p=2}}-F_{{\\rm global}}$ (rank {r})', fontsize=6, labelpad=1.0)
# no legend (APS): every encoding is explained in the caption
out = os.path.join(H, f'fig_mirror_p{P}.png'); fig.savefig(out, dpi=300); fig.savefig(out.replace('.png', '.pdf'))
tot = NM * (NM - 1) // 2
print(out, 'upper', int(np.isfinite(up).sum()), 'lower', len(cells), 'of', tot, 'ranks', ranks, 'dF range', L0, L1, 'pending', len(pend))
