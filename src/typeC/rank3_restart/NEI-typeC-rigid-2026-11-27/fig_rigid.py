"""fig_rigid.py -- three panels of the Type C+alpha rigid-domain pilot (2026-11-27)."""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
R = {p: json.load(open(os.path.join(H, f'res_p{p}.json'))) for p in (2, 3)}
C = {'sbm_strong': '#1f5fa8', 'sbm_mod': '#d1782b', 'er': '#7a7a7a'}
L = {'sbm_strong': 'SBM strong', 'sbm_mod': 'SBM moderate', 'er': 'ER (random partition)'}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1))
for net in C:
    b = R[2][net]['basins']
    ax[0].scatter([x['dist'] for x in b], [x['bp'] for x in b], s=14, alpha=0.6, lw=0, c=C[net], label=L[net])
ax[0].set_xscale('log'); ax[0].set_xlabel('Procrustes rms distance to lowest-$F$ minimum')
ax[0].set_ylabel('module-rigid fraction of displacement'); ax[0].set_title('(a) $p=2$: how minima differ', loc='left')
pos = 0; ticks = []
for p in (2, 3):
    for net in C:
        q = np.array([x['q10_own'] for x in R[p][net]['basins']])
        ax[1].scatter(pos + np.random.default_rng(0).uniform(-0.25, 0.25, len(q)), q, s=8, alpha=0.5, lw=0, c=C[net])
        ax[1].hlines(np.median(q), pos - 0.35, pos + 0.35, color='k', lw=1.5); ticks.append((pos, f'{ {"sbm_strong": "strong", "sbm_mod": "mod.", "er": "ER"}[net]}\n$p={p}$')); pos += 1
    ax[1].hlines(10 / R[p]['er']['dof'], pos - 3.4, pos - 0.6, color='r', ls=':', lw=1.2)
    pos += 0.6
ax[1].set_xticks([t[0] for t in ticks]); ax[1].set_xticklabels([t[1] for t in ticks], fontsize=7)
ax[1].set_yscale('log'); ax[1].set_ylabel('share of jump in 10 softest Hessian modes')
ax[1].set_title('(b) jump vs soft mode (red: random)', loc='left')
for p, ls in ((2, '-'), (3, '--')):
    for net in C:
        m = R[p][net]['match_dG']; g = sorted(int(k) for k in m)
        ax[2].plot(g, [m[str(k)]['med_intra'] / m[str(k)]['med_inter'] for k in g], ls, marker='o', ms=4, c=C[net], alpha=0.8,
                   label=f'{L[net].split(" (")[0]} $p={p}$')
ax[2].axhline(1, c='k', lw=0.6); ax[2].set_xlabel('hop distance $d^{\\rm G}$'); ax[2].set_ylabel('median $s_{\\rm intra}/s_{\\rm inter}$')
ax[2].set_title('(c) per-pair scatter at matched $d^{\\rm G}$', loc='left'); ax[2].set_yscale('log')
h0 = ax[0].get_legend_handles_labels(); fig.legend(*h0, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.2, -0.04), fontsize=8)
ax[2].legend(fontsize=6.5, frameon=False, ncol=2, loc='upper left')
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(H, 'fig_rigid_pilot.png'), dpi=160, bbox_inches='tight'); print('ok')
