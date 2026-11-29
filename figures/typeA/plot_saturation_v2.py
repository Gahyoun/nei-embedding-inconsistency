#!/usr/bin/env python3
"""type A SM 수렴 그림 (fig:saturation) -- non-road 63 판과 road 판 (2026-10-04).

그리는 규칙은 기존 fig_saturation_census (84 망) 와 같다. 바뀐 것은 망의 묶음뿐이다.
  (a) 누적 앙상블 I(M)/I(500), M = 2..500 (seed 순서로 앞에서 M 개). 회색 = 망, 파랑 = 중앙과 사분위, 점선 = (M-1)/M x 500/499.
  (b) I(M)/I(500) 가 1 에서 10% (주황) / 5% (검정 점선) 안에 든 망의 비율.
  (c) 크기 M 의 서로 겹치지 않는 묶음 500/M 개 사이의 I 의 변동계수 (M < 500).
  포함 기준은 기존 그림과 같은 I(500) > 1e-6.
입력 (fig2_v2/data): nei-saturation-prefix-165.csv (망 x M), nei-saturation-census-165.csv (묶음 통계), nei-saturation-meta-165.csv
  84 망은 기존 nei-saturation-prefix-84.csv / nei-saturation-census.csv 그대로, 새 도시 81 개는 ~/hess500/term 의 종단에
  ens_prefix.py, ens_saturation.py (코드 수정 없음) 를 돌린 값. I(500) 과 첫 묶음은 census 값과 3.9e-8, 9e-16 안에서 같다.
출력: fig_saturation_nonroad.{pdf,png}, fig_saturation_road.{pdf,png}
"""
import os
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); D = os.path.join(HERE, 'data', 'figures'); os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
GREY, BLUE, K5, K10, TXT = '#8c8c8c', '#1f5fa8', '#000000', '#E69F00', 7.5
mpl.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'figure.dpi': 150,
                     'axes.spines.top': False, 'axes.spines.right': False})


def figure(Ip, SR, out, lab5=None, lab10=None):
    Mx = np.arange(2, 501)
    R = Ip.div(Ip[500], axis=0)
    ref = (np.arange(1, 501) - 1) / np.arange(1, 501) * 500 / 499
    med, q25, q75 = R.median(), R.quantile(.25), R.quantile(.75)
    Ms = np.array(sorted(SR.M.unique()))
    PC = SR[SR.M < 500].pivot(index='net', columns='M', values='cv').loc[R.index, Ms[:-1]]
    qc = PC.quantile([.25, .5, .75])
    FR = {thr: ((R.loc[:, Mx] - 1).abs() < thr).mean().values for thr in (0.05, 0.10)}
    ymax = float(np.ceil(R.loc[:, Mx].values.max() * 10) / 10) + 0.1
    fig, axs = plt.subplots(3, 1, figsize=(3.4, 7.2), sharex=True, gridspec_kw=dict(hspace=0.14))
    a, b, c = axs
    for n in R.index:
        a.plot(Mx, R.loc[n, Mx].values, color=GREY, lw=0.45, alpha=0.35, zorder=1)
    a.fill_between(Mx, q25[Mx], q75[Mx], color=BLUE, alpha=0.22, lw=0, zorder=2)
    a.plot(Mx, med[Mx], color=BLUE, lw=1.6, zorder=3)
    a.plot(Mx, ref[Mx - 1], color='black', lw=1.0, ls='--', zorder=4)
    a.axhline(1, color='0.55', lw=0.6, zorder=0)
    ya = min(1.72, 0.86 * ymax)
    a.annotate(r'$(M-1)/M$', xy=(4, ref[3]), xytext=(2.3, ya), fontsize=TXT, color='black', ha='left', va='center',
               arrowprops=dict(arrowstyle='-', lw=0.6, color='0.2', shrinkA=1, shrinkB=1), zorder=7)
    a.set_ylim(0, ymax); a.set_yticks(np.arange(0, ymax, 0.5 if ymax < 3 else 1.0))
    a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f'{v:g}')); a.set_ylabel(r'$\mathcal{I}(M)/\mathcal{I}(500)$')
    b.plot(Mx, FR[0.10], color=K10, lw=1.5, zorder=3)
    b.plot(Mx, FR[0.05], color=K5, lw=1.5, ls=(0, (1.2, 1.4)), dash_capstyle='round', zorder=4)
    # 곡선 이름: 주황은 곡선 위 왼쪽, 검정은 곡선 아래 오른쪽 (곡선이 0.5, 0.3 을 처음 넘는 M 에 맞춘다)
    m10 = Mx[np.argmax(FR[0.10] >= 0.5)]; m5 = Mx[np.argmax(FR[0.05] >= 0.3)]
    x10, y10 = lab10 if lab10 else (m10 / 1.35, 0.6)
    b.text(x10, y10, r'$\pm10\%$', color='#B07800', fontsize=TXT, ha='right', va='center')
    x5, y5 = lab5 if lab5 else (m5 * 1.3, 0.24)
    b.text(x5, y5, r'$\pm5\%$', color=K5, fontsize=TXT, ha='left', va='center')
    b.set_ylim(0, 1.05); b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f'{v:g}')); b.set_ylabel('fraction of networks')
    for n in R.index:
        c.plot(Ms[:-1], PC.loc[n].values, color=GREY, lw=0.5, alpha=0.35, zorder=1)
    c.fill_between(Ms[:-1], qc.loc[.25], qc.loc[.75], color=BLUE, alpha=0.22, lw=0, zorder=2)
    c.plot(Ms[:-1], qc.loc[.5], color=BLUE, lw=1.6, marker='o', ms=3.2, mew=0, alpha=0.9, zorder=3)
    c.set_yscale('log'); c.set_ylim(1e-3, 10); c.yaxis.set_major_locator(mt.LogLocator(numticks=5))
    c.set_ylabel(r'between-block CV of $\mathcal{I}(M)$')
    c.set_xscale('log'); c.set_xlim(1.8, 560); c.set_xticks([2, 5, 10, 20, 50, 100, 250, 500])
    c.xaxis.set_major_formatter(mt.ScalarFormatter()); c.xaxis.set_minor_locator(mt.NullLocator()); c.set_xlabel('ensemble size $M$')
    for ax in axs:
        ax.axvline(50, color='0.45', lw=0.7, ls=(0, (5, 2, 1, 2)), zorder=0)
        ax.grid(True, ls='--', lw=0.4, alpha=0.35); ax.tick_params(labelsize=7)
    a.text(54, ymax - 0.09 * ymax / 2.3, '$M=50$', fontsize=TXT, color='0.2', ha='left', va='top',
           bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85), zorder=7)
    fig.align_ylabels(axs)
    for ax, l in zip(axs, 'abc'):
        ax.text(-0.27, 1.05, f'({l})', transform=ax.transAxes, fontsize=8, ha='left', va='bottom')
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    i50 = list(Mx).index(50)
    return dict(n=len(R), ymax=ymax, within10_M50=float(FR[0.10][i50]), within5_M50=float(FR[0.05][i50]), median_R50=float(med[50]),
                cv_median_M50=float(qc.loc[.5, 50]), clipped_cv_below_1e3=int((PC < 1e-3).any(axis=1).sum()))


def main():
    Ip = pd.read_csv(os.path.join(D, 'nei-saturation-prefix-165.csv'), index_col=0); Ip.columns = Ip.columns.astype(int)
    SR = pd.read_csv(os.path.join(D, 'nei-saturation-census-165.csv'))
    meta = pd.read_csv(os.path.join(D, 'nei-saturation-meta-165.csv'), index_col=0)
    keep = meta.I500 > 1e-6
    st = {}
    for lab, sel in (('nonroad', keep & (meta.cat != 'Road')), ('road', keep & (meta.cat == 'Road'))):
        nets = meta.index[sel]
        st[lab] = figure(Ip.loc[nets], SR[SR.net.isin(nets)], os.path.join(HERE, 'out', f'fig_saturation_{lab}'),
                         lab5=(130, 0.28) if lab == 'road' else None, lab10=(30, 0.55) if lab == 'road' else None)   # road: M=50 선을 피해 곡선 아래 오른쪽
        st[lab]['excluded'] = sorted(meta.index[(~keep) & ((meta.cat == 'Road') == (lab == 'road'))])
    return st


if __name__ == '__main__':
    import json; print(json.dumps(main(), indent=1))
