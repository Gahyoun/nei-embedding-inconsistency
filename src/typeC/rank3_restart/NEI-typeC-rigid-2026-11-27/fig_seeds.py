"""fig_seeds.py -- 10-seed summary of the rigid-domain pilot (agg.json -> fig_rigid_seeds.png), 2026-11-27."""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); A = json.load(open(os.path.join(H, 'agg.json')))
NETS = ['sbm_strong', 'sbm_mod', 'er']; C = {'sbm_strong': '#1f5fa8', 'sbm_mod': '#d1782b', 'er': '#7a7a7a'}
LB = {'sbm_strong': 'SBM strong', 'sbm_mod': 'SBM moderate', 'er': 'ER'}
rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))

def strip(a, x, v, c, m='o', fill=True):
    v = np.array(v, float); v = v[~np.isnan(v)]
    if not len(v): return
    a.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=22, c=c if fill else 'none', edgecolors=c, marker=m, alpha=0.6, lw=1)
    a.hlines(np.median(v), x - 0.2, x + 0.2, color='k', lw=1.4)

# (a) module-rigid fraction of far minima, true vs random partition, p=2
for i, net in enumerate(NETS):
    R = A[f'{net}_p2']
    strip(ax[0], i - 0.2, [r['bp_far'] for r in R], C[net]); strip(ax[0], i + 0.2, [r['bp_rnd'] for r in R], C[net], fill=False)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([LB[n] for n in NETS]); ax[0].set_ylabel('module-rigid fraction')
ax[0].set_title('(a) $p=2$ far minima (filled) vs random partition (open)', loc='left', fontsize=9)
# (b) kappa near vs far
xt = []
for j, p in enumerate((2, 3)):
    for i, net in enumerate(NETS):
        x = j * 3.6 + i; R = A[f'{net}_p{p}']
        strip(ax[1], x - 0.2, [r['kappa_near'] for r in R], C[net]); strip(ax[1], x + 0.2, [r['kappa_far'] for r in R], C[net], fill=False)
        xt.append((x, f'{LB[net].replace("SBM ", "")}\n$p={p}$'))
ax[1].axhline(1, c='k', lw=0.6); ax[1].set_xticks([t[0] for t in xt]); ax[1].set_xticklabels([t[1] for t in xt], fontsize=7)
ax[1].set_ylabel(r'$\kappa$ = jump curvature / mean eigenvalue'); ax[1].set_title('(b) near (filled, <0.1) vs far (open, >1)', loc='left', fontsize=9)
# (c) jump share in 10 softest modes / random
for j, p in enumerate((2, 3)):
    for i, net in enumerate(NETS):
        R = A[f'{net}_p{p}']; strip(ax[2], j * 3.6 + i, [r['q10'] / r['q10_rand'] for r in R], C[net])
ax[2].axhline(1, c='r', ls=':', lw=1); ax[2].set_yscale('log'); ax[2].set_xticks([t[0] for t in xt]); ax[2].set_xticklabels([t[1] for t in xt], fontsize=7)
ax[2].set_ylabel('jump share in 10 softest modes / random'); ax[2].set_title('(c) alignment with soft modes', loc='left', fontsize=9)
# (d) matched-dG intra/inter ratio
for j, p in enumerate((2, 3)):
    for i, net in enumerate(NETS):
        R = A[f'{net}_p{p}']; v = np.array([[r[f'ratio_d{g}'] for g in (1, 2, 3)] for r in R])
        x = np.arange(1, 4) + (j - 0.5) * 0.18
        ax[3].plot(x, np.nanmedian(v, 0), '-' if p == 2 else '--', marker='o', ms=4, c=C[net], label=f'{LB[net]} $p={p}$')
        ax[3].vlines(x, np.nanmin(v, 0), np.nanmax(v, 0), color=C[net], lw=1, alpha=0.5)
ax[3].axhline(1, c='k', lw=0.6); ax[3].set_xticks([1, 2, 3]); ax[3].set_xlabel('hop distance $d^{\\rm G}$')
ax[3].set_ylabel(r'median $s_{\rm intra}/s_{\rm inter}$'); ax[3].set_title('(d) per-pair scatter at matched $d^{\\rm G}$', loc='left', fontsize=9)
ax[3].legend(fontsize=6.5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.62), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(H, 'fig_rigid_seeds.png'), dpi=150, bbox_inches='tight'); print('ok')
