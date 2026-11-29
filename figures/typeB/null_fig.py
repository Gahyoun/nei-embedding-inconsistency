"""FIG. 5 (fig:compression_null, typeB_resSM_D_null) 재구성, 2026-11-19.
입력은 fig_results2.figD 와 동일: typeB_compression_pool.csv (real 158 + null 16 499), typeB_matched_compression_residual.csv.
바뀐 것
  (a) null 구름: 2D histogram 대신 highest-density 영역 3층 (50/80/95 %) 을 같은 낮은 alpha 로 겹친 weighted band.
      가운데로 갈수록 진해진다. 'randomizations' 글자는 제거. real 은 canonical marker, alpha 0.65, 테두리 없음 (road 는 흰 테두리).
  (b) 계단 히스토그램에 옅은 채움을 더하고, 0 아래·위 개수를 표기.
판형 fig_style.RC, W1.
"""
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import fig_style as FA, nei_style as NS

LEVELS = (0.95, 0.80, 0.50)
GREY_BAND = '0.35'


def hdr_levels(H, fracs):
    h = np.sort(H.ravel())[::-1]; c = np.cumsum(h) / h.sum()
    return [h[min(np.searchsorted(c, f), len(h) - 1)] for f in fracs]


def null_bands(ax, x, ly, xe, ye, sigma=1.2, alpha=0.16):
    H, _, _ = np.histogram2d(x, ly, bins=(xe, ye)); H = gaussian_filter(H.T, sigma)
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    lv = hdr_levels(H, LEVELS)
    for l in lv:
        ax.contourf(xc, 10 ** yc, H, levels=[l, H.max() * 1.01], colors=[GREY_BAND], alpha=alpha, antialiased=True, zorder=1)
    ax.contour(xc, 10 ** yc, H, levels=[lv[0]], colors=[GREY_BAND], linewidths=0.5, alpha=0.6, zorder=1)
    return lv


def real_pts(ax, d, s=14, alpha=0.65):
    nr = d[d['cat'] != 'Road']
    for cat in NS.present(nr['cat'].values):
        q = nr[nr['cat'] == cat]; c, m = NS.sty(cat)
        ax.scatter(q.x, q.I, marker=m, s=s, c=c, edgecolors='none', alpha=alpha, zorder=4)
    rd = d[d['cat'] == 'Road']
    for k in FA.REGION_ORDER:
        q = rd[rd.region.map(FA.region_of) == k]
        if len(q): ax.scatter(q.x, q.I, marker='o', s=s, c=FA.REGION_COLOR[k], edgecolors='white', linewidths=0.4, alpha=alpha, zorder=4)


def build(P, RS, T, out, win=0.05):
    nul = P[P.ens != 'real']; real = P[P.ens == 'real'].copy()
    real['cat'] = real.net.map(T['cat']); real['region'] = real.net.map(T['region'])
    m = RS[RS.win <= win].res.values
    with mpl.rc_context(FA.RC):
        fig, (a, b) = plt.subplots(2, 1, figsize=(FA.W1, 5.2), gridspec_kw=dict(hspace=0.34, left=0.17, right=0.965, top=0.985, bottom=0.08, height_ratios=(1.6, 1.0)))
        xe = np.linspace(-0.05, 1.0, 85); ye = np.linspace(-5.0, -0.3, 85)
        null_bands(a, nul.x.values, np.log10(nul.I.values), xe, ye)
        real_pts(a, real)
        a.set(yscale='log', xlim=(-0.02, 0.95), ylim=(1e-4, 0.5)); a.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        a.set_xlabel(r'mean compression $\chi_{\rm proxy}$'); a.set_ylabel(r'$\mathcal{I}$')
        lo = real[real.I < 1e-4]   # 14 road networks with I down to 1e-9: pinned at the lower edge, not hidden
        for k in FA.REGION_ORDER:
            q = lo[lo.region.map(FA.region_of) == k]
            if len(q): a.scatter(q.x, np.full(len(q), 1.12e-4), marker='v', s=14, c=FA.REGION_COLOR[k], edgecolors='none', alpha=0.65, zorder=4, clip_on=False)
        a.text(0.135, 1.08e-4, f'road; {len(lo)} below $10^{{-4}}$', fontsize=7.5, color='0.3', ha='left', va='bottom')
        FA.logticks(a, x=False); FA.letter(a, '(a)')
        eb = np.arange(-1.0, 0.61, 0.1); h, e = np.histogram(m, bins=eb)
        b.stairs(h, e, fill=True, color='0.55', alpha=0.25, lw=0, zorder=4)
        b.stairs(h, e, color='k', lw=1.0, zorder=5)
        b.axvline(0, color=FA.GREY, lw=0.7, ls=':', zorder=1)
        nb_, na_ = int((m < 0).sum()), int((m > 0).sum())
        b.text(0.97, 0.90, f'below {nb_}, above {na_}', transform=b.transAxes, ha='right', va='top', fontsize=7.5, color='0.3')
        b.set(xlim=(-0.8, 0.4), ylim=(0, h.max() * 1.15)); b.set_xticks([-0.8, -0.4, 0, 0.4])
        b.set_xlabel(r'$\Delta\log_{10}\mathcal{I}$ at equal compression'); b.set_ylabel('networks')
        b.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=5)); FA.letter(b, '(b)')
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02, dpi=300)
    clipped = dict(null_below=int((nul.I < 1e-4).sum()), real_below=int((real.I < 1e-4).sum()), null_x_out=int(((nul.x < -0.02) | (nul.x > 0.95)).sum()))
    return fig, dict(n_null=len(nul), n_real=len(real), n_match=len(m), below=nb_, above=na_, median=float(np.median(m)), **clipped)
