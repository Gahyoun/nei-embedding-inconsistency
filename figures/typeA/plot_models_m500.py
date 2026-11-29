#!/usr/bin/env python3
"""원 draft Fig. 1 (차원 의존) 과 Fig. 2 (r_ij violin) 를 M=500 census protocol 로 다시 그림.

모양은 원래 그림 그대로 (nei-verification 의 model_dimensionality / model_networks_protocol 노트북):
  Fig. 1  (a) I(p), (b) S(p), 로그 y. 무작위 모형 6종은 회색 (marker·선 모양으로 구분),
          RGG 주황 별, 2D 격자 초록 육각, 1D ring 주홍 X. 범례 없음 (캡션이 식별).
  Fig. 2  (a) r_ij 선형 축, (b) log10 r_ij, 검은 반투명 violin, 평균선.
입력  data/figures/model_sweep_m500.jsonl, data/figures/model_rij_p2_m500.npz  (code/model_sweep_m500.py)
출력  out/model_dimensionality_m500.{png,pdf}, violin_plot_stacked.{png,pdf}
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'out'), exist_ok=True)

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')   # repository root
rows = [json.loads(l) for l in open(os.path.join(R, 'data', 'figures', 'model_sweep_m500.jsonl')) if l.strip()]
OK = {"orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00", "grey": "#808080"}
SERIES = [
    ("ER", OK["grey"], "o", "-", 1.0, 3.6, False),
    ("BA", OK["grey"], "s", "--", 1.0, 3.6, False),
    ("HK (Strong)", OK["grey"], "^", "-.", 1.0, 3.6, False),
    ("HK (Weak)", OK["grey"], "v", ":", 1.0, 3.6, False),
    ("SBM (Strong)", OK["grey"], "D", (0, (3, 1, 1, 1)), 1.0, 3.2, False),
    ("SBM (Weak)", OK["grey"], "P", (0, (5, 2)), 1.0, 3.6, False),
    ("Random geometric", OK["orange"], "*", "-", 2.0, 8.0, True),
    ("2D square Lattice Grid", OK["green"], "h", "-", 2.0, 6.0, True),
    ("1D ring Circular Lattice", OK["vermillion"], "X", "-", 2.0, 6.0, True),
]
DIMS = sorted({r['p'] for r in rows})

fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.0, 6.6), sharex=True, gridspec_kw={"hspace": 0.07})
for key, c, mk, ls, lw, ms, emph in SERIES:
    g = sorted([r for r in rows if r['model'] == key], key=lambda r: r['p'])
    if not g:
        continue
    z = 4 if emph else 2
    for ax, col in ((a1, 'I'), (a2, 'S')):
        ax.plot([r['p'] for r in g], [max(r[col], 1e-30) for r in g], color=c, marker=mk, ls=ls, lw=lw,
                ms=ms, alpha=0.65, markeredgewidth=0, zorder=z)
for ax in (a1, a2):
    ax.set_yscale('log'); ax.grid(True, ls='--', alpha=0.4)
a1.set_ylabel(r"average NEI  $\mathcal{I}(p)$"); a2.set_ylabel(r"internal variance  $\mathcal{S}(p)$")
a2.set_xlabel(r"embedding dimension $p$"); a2.set_xticks(DIMS); a2.set_xticklabels(DIMS, fontsize=8)
a1.text(0.02, 0.06, "(a)", transform=a1.transAxes, fontsize=12)
a2.text(0.02, 0.06, "(b)", transform=a2.transAxes, fontsize=12)
fig.tight_layout()
out = os.path.join(R, 'out', 'model_dimensionality_m500')
fig.savefig(out + '.pdf', bbox_inches='tight'); fig.savefig(out + '.png', dpi=200, bbox_inches='tight')
plt.close(fig)

z = np.load(os.path.join(R, 'data', 'figures', 'model_rij_p2_m500.npz'))
order = ["ER", "BA", "HK (Strong)", "HK (Weak)", "SBM (Strong)", "SBM (Weak)",
         "Random geometric", "2D square Lattice Grid", "1D ring Circular Lattice"]
label = {"ER": "Erdős–Rényi", "BA": "Barabási–Albert", "HK (Strong)": "Holme–Kim\n(Strong clustering)",
         "HK (Weak)": "Holme–Kim\n(Weak clustering)", "SBM (Strong)": "Stochastic Block Model\n(Strong communities)",
         "SBM (Weak)": "Stochastic Block Model\n(Weak communities)", "Random geometric": "Random geometric\ngraph",
         "2D square Lattice Grid": "2D Square Lattice\n(Grid)", "1D ring Circular Lattice": "1D Ring Lattice\n(Circular)"}
names = [n for n in order if n in z.files]
data = [z[n] for n in names]
fig, (b1, b2) = plt.subplots(2, 1, figsize=(5.6, 7.4), sharex=True, gridspec_kw={"hspace": 0.07})
for ax, d in ((b1, data), (b2, [np.log10(np.clip(x, 1e-20, None)) for x in data])):
    parts = ax.violinplot(d, showmeans=True)
    for k in ("cbars", "cmins", "cmaxes", "cmeans"):
        parts[k].set_edgecolor("black"); parts[k].set_linewidth(1.3)
    for body in parts["bodies"]:
        body.set_facecolor("black"); body.set_edgecolor("black"); body.set_alpha(0.3)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
b1.set_ylabel(r"$r_{ij}=(\sigma_{ij}/\bar d_{ij})^2$"); b2.set_ylabel(r"$\log_{10} r_{ij}$")
# (a) 는 0-2.5 에 초점. 넘는 최댓값은 위쪽 화살표와 값으로만 표시한다
YMAX = 2.5
b1.set_ylim(-0.08, YMAX)
for i, x in enumerate(data):
    if x.max() > YMAX:
        b1.annotate(f"max {x.max():.1f}", xy=(i + 1, YMAX), xytext=(i + 1.08, YMAX - 0.42),
                    fontsize=8, ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="->", lw=0.9, color="black"))
b1.text(0.02, 0.92, "(a)", transform=b1.transAxes, fontsize=12)
b2.text(0.02, 0.92, "(b)", transform=b2.transAxes, fontsize=12)
b2.set_xticks(range(1, len(names) + 1)); b2.set_xticklabels([label[n] for n in names], rotation=90)
b2.set_xlabel("Network Models")
fig.tight_layout()
out = os.path.join(R, 'out', 'violin_plot_stacked')
fig.savefig(out + '.pdf', bbox_inches='tight'); fig.savefig(out + '.png', dpi=200, bbox_inches='tight')
plt.close(fig)
for n in names:
    x = z[n]
    print(f"{n:26s} I={x.mean():.3e}  median r={np.median(x):.3e}")
