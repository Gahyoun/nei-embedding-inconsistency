#!/usr/bin/env python3
"""차원 실험 그림 — 세로 두 단 (한 단 폭). (a) 열린 초격자, (b) 대조군. 범례 없음 (캡션이 식별).
종류마다 색과 마커를 함께 달리해 색만으로 구분하지 않는다. 같은 종류 안의 크기 (RGG 는 반지름) 는 선 모양
(작은 것부터 실선 · 파선 · 점선 · 일점쇄선). 옅은 띠와 점선 = 수치 바닥 (I < 1e-12).
입력 data/figures/dim_sweep.jsonl  출력 out/dim_sweep_stacked.{png,pdf}
"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'out'), exist_ok=True)

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')   # repository root
rows = [json.loads(l) for l in open(os.path.join(R, 'data', 'figures', 'dim_sweep.jsonl')) if l.strip()]
by = {}
for r in rows:
    by.setdefault(r['net'], []).append(r)
for k in by:
    by[k].sort(key=lambda r: r['p'])
FLOOR, YMIN, ALPHA = 1e-12, 1e-19, 0.65
LS = ['-', '--', ':', '-.']

def family(ax, prefix, color, marker, ms, key=lambda k: k):
    nets = sorted([k for k in by if k.startswith(prefix)], key=key)
    for i, k in enumerate(nets):
        g = by[k]
        ax.plot([r['p'] for r in g], [max(r['I'], YMIN) for r in g], color=color, ls=LS[i % 4], lw=1.4,
                marker=marker, ms=ms, alpha=ALPHA, markeredgewidth=0)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.0, 6.6), sharex=True, gridspec_kw={'hspace': 0.07})
size = lambda k: int(k.split('L=')[1])
for d, c, m, ms in ((2, '#009E73', 'o', 5.0), (3, '#0072B2', 's', 4.6), (4, '#D55E00', 'D', 4.4)):
    family(a1, f'hypercubic d={d} ', c, m, ms, key=size)
    a1.axvline(d, color=c, lw=0.8, ls=':', alpha=0.8)
for pre, c, m, ms in (('torus 2D', '#7f7f7f', 'X', 5.5), ('triangular 2D', '#E69F00', '^', 5.5),
                      ('ring k=8', '#CC79A7', 'v', 5.5), ('RGG 2D', '#56B4E9', 'P', 5.5), ('ER', '#000000', '*', 7.0)):
    family(a2, pre, c, m, ms)
a2.axvline(2, color='0.6', lw=0.8, ls=':')

for ax, tag in ((a1, '(a)'), (a2, '(b)')):
    ax.set_yscale('log'); ax.set_ylim(YMIN, 3); ax.grid(True, ls='--', alpha=0.35)
    ax.axhspan(YMIN, FLOOR, color='#f2f1ec', lw=0, zorder=0)
    ax.axhline(FLOOR, color='0.55', lw=0.8, ls='--', zorder=1)
    ax.text(8.25, FLOOR * 3, 'numerical floor', fontsize=7, color='0.4', ha='right', va='bottom')
    ax.set_ylabel(r'average NEI  $\mathcal{I}(p)$')
    ax.text(0.03, 0.05, tag, transform=ax.transAxes, fontsize=11)
a2.set_xlabel(r'embedding dimension $p$'); a2.set_xticks(range(1, 9)); a2.set_xlim(0.7, 8.3)
out = os.path.join(R, 'out', 'dim_sweep_stacked')
fig.savefig(out + '.png', dpi=200, bbox_inches='tight'); fig.savefig(out + '.pdf', bbox_inches='tight')
print('wrote', out)
