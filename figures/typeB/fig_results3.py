"""type B Results 그림, 3판 (2026-10-05). 본문 = non-road, SM = road (같은 판형).
Fig. A  basin 해상도: network 별 곡선 (옅게) + 그 group 의 ε 별 중앙 (굵게). 중앙은 fit 이 아니다.
Fig. B  Hessian: terminal 단위 hexbin (network 마다 500 terminal, 같은 무게). 선·fit 없음. 색 = 그 칸의 terminal 수 (log).
Fig. S-C Eq. (19) 상한: log10(B/I) 의 분포 하나 (대조 실험, SM).
판형 fig_style.RC, 1단 (W1), 패널 세로.
"""
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import nei_style as NS, fig_style as FA
M = 500
HEX = LinearSegmentedColormap.from_list('nei_hex', ['#dbe9f4', '#9ec5df', '#2a6f97', '#0b2545'])


def figA(T, NE, AA, eps, road, out):
    idx = T.index[(T['cat'] == 'Road') == road]
    with mpl.rc_context(FA.RC):
        fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(FA.W1, 4.6), gridspec_kw=dict(hspace=0.0, left=0.17, right=0.965, top=0.99, bottom=0.09))
        for n in idx:
            r = T.loc[n]; c = FA.REGION_COLOR[FA.region_of(r.region)] if road else NS.sty(r['cat'])[0]
            a.plot(eps, NE.loc[n].values / M, color=c, lw=0.55, alpha=0.35, zorder=2)
            y = AA.loc[n].values
            if np.isfinite(y).sum() >= 2: b.plot(eps, np.clip(y, -0.05, 1), color=c, lw=0.55, alpha=0.35, zorder=2)
        ma = np.nanmedian(NE.loc[idx].values / M, axis=0); Av = AA.loc[idx].values
        okA = np.isfinite(Av).sum(0) >= 0.5 * len(idx)
        mb = np.full(len(eps), np.nan); mb[okA] = np.nanmedian(Av[:, okA], axis=0)
        a.plot(eps, ma, color='k', lw=1.6, zorder=6); b.plot(eps, mb, color='k', lw=1.6, zorder=6)
        a.axhline(1 / M, color=FA.GREY, lw=0.5, ls=':', zorder=1); b.axhline(0, color=FA.GREY, lw=0.5, ls=':', zorder=1)
        a.set(xscale='log', yscale='log', xlim=(eps[0], eps[-1]), ylim=(1 / M / 1.4, 5.0)); a.set_ylabel(r'$n_{\rm eff}(\epsilon)/M$')
        b.set(ylim=(-0.08, 1.27)); b.set_ylabel(r'$A(\epsilon)$'); b.set_xlabel(r'resolution $\epsilon$ (dex)')
        FA.logticks(a); FA.logticks(b, y=False); FA.letter(a, '(a)'); FA.letter(b, '(b)')
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig, dict(n=len(idx), neff_med=dict(zip(np.round(eps, 4), np.round(ma, 4))), A_med=dict(zip(np.round(eps, 4), np.round(mb, 3))), A_from=float(eps[okA][0]) if okA.any() else None)


def figB(TD, road, out, ylims):
    d = TD[(TD.kind == 0) & (TD.road == road)].copy()
    floor = ylims['lam1'][0] * 1.5
    nneg = int((d.lam1 <= 0).sum()); d['lam1p'] = d.lam1.where(d.lam1 > 0, floor); d['lt1p'] = d.lt1.where(d.lt1 > 0, ylims['lt1'][0] * 1.5)
    spec = (('lam1p', r'$\lambda_1$'), ('lt1p', r'$\tilde\lambda_1=\lambda_1/\bar\lambda_+$'), ('pr1', r'$\mathrm{PN}_1$'))
    xl = (30, 1.5e4)
    with mpl.rc_context(FA.RC):
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(FA.W1, 5.9), gridspec_kw=dict(hspace=0.0, left=0.19, right=0.965, top=0.945, bottom=0.075))
        hb = None
        for ax, (y, lab) in zip(axs, spec):
            key = 'lam1' if y == 'lam1p' else ('lt1' if y == 'lt1p' else y)
            lo, hi = ylims[key]
            hb = ax.hexbin(d.N.values, d[y].values, xscale='log', yscale='log', gridsize=(24, 13), mincnt=1, bins='log', cmap=HEX,
                           extent=(np.log10(xl[0]), np.log10(xl[1]), np.log10(lo), np.log10(hi)), linewidths=0.0, vmin=1, vmax=2500, zorder=2)
            ax.set(ylim=(lo, hi)); ax.set_ylabel(lab)
        for ax, key in ((axs[0], 'lam1'), (axs[1], 'lt1')):
            if nneg: ax.axhspan(ylims[key][0], ylims[key][0] * 2.3, color='0.88', lw=0, zorder=1); ax.text(32, ylims[key][0] * 1.5, r'$\leq0$', fontsize=7, color='0.35', ha='left', va='center', zorder=5)
        x0, x1 = 60, 9000; y0 = ylims['lt1'][1] * 0.25
        axs[1].plot([x0, x1], [y0, y0 * x0 / x1], color='0.3', lw=0.8, ls=(0, (1.5, 1.5)), zorder=4)
        axs[1].text(3500, y0 * x0 / 3500 * 3.0, r'$\propto N^{-1}$', fontsize=7.5, color='0.2', ha='left', va='bottom', zorder=6, bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.6))
        axs[-1].set_xlabel(r'$N$'); axs[-1].set_xlim(*xl)
        for ax, s in zip(axs, ('(a)', '(b)', '(c)')): FA.logticks(ax); FA.letter(ax, s)
        fig.canvas.draw(); p = axs[0].get_position()
        cax = fig.add_axes([p.x0 + 0.45 * p.width, p.y1 + 0.012, 0.50 * p.width, 0.007])
        cb = fig.colorbar(hb, cax=cax, orientation='horizontal'); cb.ax.xaxis.set_ticks_position('top'); cb.ax.xaxis.set_label_position('top')
        cb.set_label('terminals per bin', fontsize=7.5, labelpad=2); cb.ax.tick_params(labelsize=7, length=2, pad=1); cb.outline.set_linewidth(0.5)
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig, dict(n_net=int(d.net.nunique()), n_term=len(d), n_lam1_le0=nneg)


def figSC(KP, out):
    nf = KP[KP.I_census > 1e-12]
    with mpl.rc_context(FA.RC):
        fig, a = plt.subplots(1, 1, figsize=(FA.W1, 2.2), gridspec_kw=dict(left=0.15, right=0.965, top=0.97, bottom=0.2))
        e = np.arange(-13, 0.5, 0.5)
        for road, ls in ((False, '-'), (True, (0, (4.0, 2.0)))):
            h, _ = np.histogram(np.log10(nf[nf.road == road].Bfrac), bins=e); a.stairs(h, e, color='k', lw=1.1, ls=ls)
        a.axvline(0, color=FA.GREY, lw=0.7, ls=':')
        a.set(xlim=(-13, 0.5)); a.set_xticks([-12, -9, -6, -3, 0]); a.set_xlabel(r'$\log_{10}(B/\mathcal{I})$'); a.set_ylabel('networks')
        a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=4))
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig, dict(n=len(nf), max=float(nf.Bfrac.max()), med=float(nf.Bfrac.median()))


# ---------------------------------------------------------------- 2026-10-05 (2): 두 group 을 색으로 나눈 hexbin
def _ramp(c0, c1, a0=0.45, a1=0.92):
    """밝은 c0 -> 진한 c1, 투명도도 함께 올라가는 colormap (적은 칸은 옅고 비친다)."""
    from matplotlib.colors import to_rgb
    r0, r1 = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    return LinearSegmentedColormap.from_list('ramp', [(*(r0 + (r1 - r0) * t), a0 + (a1 - a0) * t) for t in np.linspace(0, 1, 8)])


CM_NR = _ramp('#c6dbef', '#08306b')     # non-road: blue
CM_RD = _ramp('#fdd0a2', '#8c2d04')     # road: orange
C_NR, C_RD = '#1f4e79', '#b5470b'       # group 이름 글자색


def hex2(ax, d, y, ylim, xl=(30, 1.5e4), grid=(26, 14), vmax=3000):
    """같은 hex 격자에 road (먼저) 와 non-road (위) 를 각자의 색으로. 색의 진하기 = 그 칸의 terminal 수 (log)."""
    ext = (np.log10(xl[0]), np.log10(xl[1]), np.log10(ylim[0]), np.log10(ylim[1]))
    out = {}
    for road, cm in ((True, CM_RD), (False, CM_NR)):
        g = d[d.road == road]
        out[road] = ax.hexbin(g.N.values, g[y].values, xscale='log', yscale='log', gridsize=grid, mincnt=1, bins='log', cmap=cm,
                              extent=ext, linewidths=0.0, vmin=1, vmax=vmax, zorder=3 if not road else 2)
    ax.set(ylim=ylim, xlim=xl)
    return out


def _floor(d, col, lo):
    return d[col].where(d[col] > 0, lo * 1.7)


def _cbars(fig, ax, hb):
    """두 colorbar 를 축 위에 나란히: 이름은 막대 위, 눈금은 막대 아래. 왼쪽에 공통 단위."""
    fig.canvas.draw(); p = ax.get_position(); w = 0.27 * p.width; x0 = p.x0 + 0.40 * p.width
    for k, (road, lab, col) in enumerate(((False, 'non-road', C_NR), (True, 'road', C_RD))):
        cax = fig.add_axes([x0 + k * (w + 0.06 * p.width), p.y1 + 0.030, w, 0.0075])
        cb = fig.colorbar(hb[road], cax=cax, orientation='horizontal', ticks=[1, 10, 100, 1000])
        cb.ax.set_xticklabels(['1', '10', r'$10^2$', r'$10^3$']); cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=6.5, length=2, pad=1); cb.outline.set_linewidth(0.5)
        cax.set_title(lab, fontsize=7.5, color=col, pad=2)
    fig.text(x0 - 0.03 * p.width, p.y1 + 0.030 + 0.0037, 'terminals per bin', ha='right', va='center', fontsize=7, color='0.3')


def figB_main(TD, out, yl_chi=(2.5e-3, 1.4), yl_lt=(1.5e-8, 0.8)):
    """본문 Fig. B: (a) terminal 의 평균 압축, (b) λ̃1. road 와 non-road 를 같은 칸에 색으로 구분."""
    d = TD[TD.kind == 0].copy(); d['lt1p'] = _floor(d, 'lt1', yl_lt[0]); d['chip'] = _floor(d, 'chi', yl_chi[0])
    with mpl.rc_context(FA.RC):
        fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(FA.W1, 4.5), gridspec_kw=dict(hspace=0.0, left=0.19, right=0.965, top=0.90, bottom=0.10))
        hb = hex2(a, d, 'chip', yl_chi); hex2(b, d, 'lt1p', yl_lt)
        if (d.chi <= 0).any(): a.axhspan(yl_chi[0], yl_chi[0] * 2.5, color='0.9', lw=0, zorder=1); a.text(1.3e4, yl_chi[0] * 1.6, r'$\leq0$', fontsize=7, color='0.35', ha='right', va='center', zorder=5)
        a.set_ylabel(r'$\langle\delta_{ij}/d_{ij}\rangle-1$'); b.set_ylabel(r'$\tilde\lambda_1=\lambda_1/\bar\lambda_+$')
        nneg = int((d.lt1 <= 0).sum())
        b.axhspan(yl_lt[0], yl_lt[0] * 3.0, color='0.9', lw=0, zorder=1); b.text(32, yl_lt[0] * 1.7, r'$\leq0$', fontsize=7, color='0.35', ha='left', va='center', zorder=5)
        x0, x1 = 60, 9000; y0 = 0.2
        b.plot([x0, x1], [y0, y0 * x0 / x1], color='0.2', lw=0.8, ls=(0, (1.5, 1.5)), zorder=6)
        b.text(1.3e4, 0.33, r'dotted: $\propto N^{-1}$', fontsize=7.5, color='0.2', ha='right', va='center', zorder=7)
        b.set_xlabel(r'$N$')
        for ax, s in zip((a, b), ('(a)', '(b)')): FA.logticks(ax); FA.letter(ax, s)
        _cbars(fig, a, hb)
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig, dict(n_term=len(d), n_le0=nneg)


def figB_sm(TD, out, yl_l1=(3e-5, 800), yl_pr=(0.8, 8000)):
    """SM: (a) 절대 곡률 λ1 (본문 (b) 의 N^{-1} 이 분모에서 온다는 근거), (b) PN1. 색 규약은 본문과 같다."""
    d = TD[TD.kind == 0].copy(); d['lam1p'] = _floor(d, 'lam1', yl_l1[0])
    with mpl.rc_context(FA.RC):
        fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(FA.W1, 4.5), gridspec_kw=dict(hspace=0.0, left=0.19, right=0.965, top=0.90, bottom=0.10))
        hb = hex2(a, d, 'lam1p', yl_l1); hex2(b, d, 'pr1', yl_pr)
        a.set_ylabel(r'$\lambda_1$'); b.set_ylabel(r'$\mathrm{PN}_1$'); b.set_xlabel(r'$N$')
        a.axhspan(yl_l1[0], yl_l1[0] * 3.0, color='0.9', lw=0, zorder=1); a.text(1.3e4, yl_l1[0] * 1.7, r'$\leq0$', fontsize=7, color='0.35', ha='right', va='center', zorder=5)
        for ax, s in zip((a, b), ('(a)', '(b)')): FA.logticks(ax); FA.letter(ax, s)
        _cbars(fig, a, hb)
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig


def figB_main2(TD, out, yl_chi=(2.5e-3, 1.4), xl_chi=(4e-3, 1.2), yl_sf=(5e-5, 0.6)):
    """본문 Fig. B (2판): (a) terminal 의 평균 압축 대 N, (b) soft-mode fraction 대 평균 압축.
    soft fraction = lambda < 0.1 * mean positive curvature 인 mode 의 비율 (hess_spec_gpu.py 의 soft_frac). 0 은 아래 띠."""
    d = TD[TD.kind == 0].copy(); d['chip'] = _floor(d, 'chi', yl_chi[0]); d['sfp'] = _floor(d, 'soft_frac', yl_sf[0])
    d['chix'] = d.chi.where(d.chi > 0, xl_chi[0] * 1.2)
    with mpl.rc_context(FA.RC):
        fig, (a, b) = plt.subplots(2, 1, figsize=(FA.W1, 5.0), gridspec_kw=dict(hspace=0.32, left=0.19, right=0.965, top=0.91, bottom=0.09))
        hb = hex2(a, d, 'chip', yl_chi)
        a.axhspan(yl_chi[0], yl_chi[0] * 2.5, color='0.9', lw=0, zorder=1); a.text(1.3e4, yl_chi[0] * 1.6, r'$\leq0$', fontsize=7, color='0.35', ha='right', va='center', zorder=5)
        a.set_ylabel(r'$\langle\delta_{ij}/d_{ij}\rangle-1$'); a.set_xlabel(r'$N$')
        ext = (np.log10(xl_chi[0]), np.log10(xl_chi[1]), np.log10(yl_sf[0]), np.log10(yl_sf[1]))
        for road, cm in ((True, CM_RD), (False, CM_NR)):
            g = d[d.road == road]
            b.hexbin(g.chix.values, g.sfp.values, xscale='log', yscale='log', gridsize=(26, 14), mincnt=1, bins='log', cmap=cm, extent=ext, linewidths=0.0, vmin=1, vmax=3000, zorder=3 if not road else 2)
        b.set(xlim=xl_chi, ylim=yl_sf)
        b.axhspan(yl_sf[0], yl_sf[0] * 3.0, color='0.9', lw=0, zorder=1); b.text(xl_chi[0] * 1.15, yl_sf[0] * 1.7, '0', fontsize=7, color='0.35', ha='left', va='center', zorder=5)
        b.set_xlabel(r'mean compression $\langle\delta_{ij}/d_{ij}\rangle-1$'); b.set_ylabel('soft-mode fraction')
        for ax, s_ in zip((a, b), ('(a)', '(b)')): FA.logticks(ax); FA.letter(ax, s_)
        _cbars(fig, a, hb)
        for ext_ in ('pdf', 'png'): fig.savefig(f'{out}.{ext_}', bbox_inches='tight', pad_inches=0.02)
    return fig
