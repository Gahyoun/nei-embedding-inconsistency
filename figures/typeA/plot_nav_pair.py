#!/usr/bin/env python3
"""A 의 탐색 보조 그림 — 쌍 단위 탐색 inconsistency 와 기하 inconsistency (frame 84).

(a) nu_pair = I_nav / [2 f(1-f)]  대  sqrt(I)        경로 단위, 평균 성공률의 천장을 나눈 값
(b) nu_map  = Var(p_s) / [p(1-p)] 대  nu_pair         지도 하나의 성공률 (쌍 평균) 은 경로의 흔들림을 숨긴다
입력  data/figures/nav_pair_analysis.json, data/figures/nav_pair_summary.json
출력  out/fig_navigability_pair.{png,pdf}
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'out'), exist_ok=True)
from scipy.stats import spearmanr

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')   # repository root
A = json.load(open(os.path.join(R, 'data', 'figures', 'nav_pair_analysis.json')))['networks']
S = json.load(open(os.path.join(R, 'data', 'figures', 'nav_pair_summary.json')))
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e6e5e0'
FLOOR = 1e-3                                        # sqrt(I) 가 이보다 작으면 수치 바닥 띠에

for r in A:
    s = S[r['stem']]; p = s['ps_mean']
    r['nu_map'] = (s['cv_ps'] * p) ** 2 / (p * (1 - p)) if s['cv_ps'] and 0 < p < 1 else None
    r['sx'] = max(np.sqrt(r['I']), FLOOR * 0.55)

plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.8})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
groups = [('Road', lambda r: r['cat'] == 'Road', ORANGE, '^'),
          ('other', lambda r: r['cat'] != 'Road', BLUE, 'o')]

# (a)
ax.axvspan(FLOOR * 0.35, FLOOR, color=GRID, lw=0, zorder=0)
ax.text(FLOOR * 0.6, 0.97, 'numerical\nfloor', ha='center', va='top', fontsize=7, color=MUTED)
for lab, sel, c, m in groups:
    rr = [r for r in A if sel(r)]
    ax.scatter([r['sx'] for r in rr], [r['nu_pair'] for r in rr], s=26, c=c, marker=m,
               edgecolors='white', linewidths=0.8, label=f'{lab} ({len(rr)})', zorder=3)
rho = spearmanr([r['I'] for r in A], [r['nu_pair'] for r in A])
ax.set_xscale('log'); ax.set_xlim(FLOOR * 0.35, 0.7); ax.set_ylim(-0.03, 1.0)
ax.set_xlabel(r'geometric inconsistency  $\sqrt{\mathcal{I}}$')
ax.set_ylabel(r'route-level inconsistency  $\nu_{\rm pair}$')
ax.set_title(rf'(a) routes, $\rho_S={rho[0]:.2f}$, $n={len(A)}$', loc='left', fontsize=9, color=INK)
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.12, 1.0), fontsize=7.5)

# (b)
B = [r for r in A if r['nu_pair'] and r['nu_map'] and r['nu_map'] > 0]
lo, hi = 1e-6, 1.2
bx.plot([1e-7, hi], [1e-7, hi], color=MUTED, lw=1, ls='--', zorder=1)
bx.text(0.02, 0.045, r'$\nu_{\rm map}=\nu_{\rm pair}$', rotation=30, fontsize=7, color=MUTED,
        ha='center', va='center')
for lab, sel, c, m in groups:
    rr = [r for r in B if sel(r)]
    bx.scatter([r['nu_pair'] for r in rr], [r['nu_map'] for r in rr], s=26, c=c, marker=m,
               edgecolors='white', linewidths=0.8, zorder=3)
bx.set_xscale('log'); bx.set_yscale('log'); bx.set_xlim(0.5 * min(r['nu_pair'] for r in B), hi)
bx.set_ylim(0.5 * min(min(r['nu_map'] for r in B), lo), hi)
bx.set_xlabel(r'route-level  $\nu_{\rm pair}$')
bx.set_ylabel(r'map-level  $\nu_{\rm map}$')
med = np.median([r['nu_map'] / r['nu_pair'] for r in B])
bx.set_title(rf'(b) averaging hides it, median ratio ${med:.0e}$'.replace('e-0', r'\times10^{-') + '}$'
             if False else f'(b) one map averages it away, n={len(B)}', loc='left', fontsize=9, color=INK)
bx.grid(True, color=GRID, lw=0.6, which='major'); bx.set_axisbelow(True)

out = os.path.join(R, 'out', 'fig_navigability_pair')
fig.savefig(out + '.png', dpi=300); fig.savefig(out + '.pdf')
print('saved', out, ' n(b)=', len(B), ' median nu_map/nu_pair=', med,
      ' floor-band nets=', sum(np.sqrt(r['I']) < FLOOR for r in A))
