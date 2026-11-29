"""type B Results 그림 A–D, 2판 (2026-10-04). 경향이 읽히도록: 각 패널에 network 별 값 (옅게) 과 그 위의 group 중앙 (굵게).
중앙선은 fit 이 아니라 구간별 중앙값을 이은 것이다. 판형 fig_style.RC, 1단, 패널 세로.
group 중앙: non-road = 실선, road = 파선 (둘 다 검정). network 별 점·선: category 색·marker, road 는 대륙 색 흰 테두리 원.
"""
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
import nei_style as NS, fig_style as FA
M = 500
LS = {False: '-', True: (0, (4.0, 2.0))}


def pts(ax, d, x, y, s=9, alpha=None):
    a0 = FA.ALPHA
    if alpha is not None: FA.ALPHA = alpha
    try:
        nr = d[d['cat'] != 'Road']
        for cat in NS.present(nr['cat'].values):
            s_ = nr['cat'] == cat; FA.real_pts(ax, nr.loc[s_, x], nr.loc[s_, y], cat, s=s, z=3)
        rd = d[d['cat'] == 'Road']
        if len(rd): FA.road_pts(ax, rd[x], rd[y], rd.region.values, s=s, z=3)
    finally:
        FA.ALPHA = a0


def binned(ax, d, x, y, edges, road, min_n=4, logy=True):
    g = d.groupby(pd.cut(d[x], edges), observed=True)
    xm = g[x].median(); ym = g[y].median(); n = g.size()
    ok = n >= min_n
    ax.plot(xm[ok], ym[ok], color='k', lw=1.5, ls=LS[road], zorder=6, solid_capstyle='round')
    ax.scatter(xm[ok], ym[ok], s=14, c='white' if road else 'k', edgecolors='k', linewidths=0.9, zorder=7)
    return pd.DataFrame({'x': xm, 'y': ym, 'n': n})[ok]


def figA(T, NE, AA, eps, out):
    with mpl.rc_context(FA.RC):
        fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(FA.W1, 4.6), gridspec_kw=dict(hspace=0.0, left=0.17, right=0.965, top=0.99, bottom=0.09))
        st = {}
        for road, ax, Y, lab in ((False, a, NE / M, None), (True, a, NE / M, None)):
            pass
        for n in T.index:
            r = T.loc[n]; c = FA.REGION_COLOR[FA.region_of(r.region)] if r['cat'] == 'Road' else NS.sty(r['cat'])[0]
            a.plot(eps, NE.loc[n].values / M, color=c, lw=0.45, alpha=0.22, ls=LS[r['cat'] == 'Road'], zorder=2)
            y = AA.loc[n].values
            if np.isfinite(y).sum() > 2: b.plot(eps, np.clip(y, -0.05, 1), color=c, lw=0.45, alpha=0.22, ls=LS[r['cat'] == 'Road'], zorder=2)
        for road in (False, True):
            idx = T.index[(T['cat'] == 'Road') == road]
            ma = np.nanmedian(NE.loc[idx].values / M, axis=0); Av = AA.loc[idx].values
            mb = np.where(np.isfinite(Av).sum(0) >= 0.5 * len(idx), np.nanmedian(np.where(np.isfinite(Av), Av, np.nan), axis=0), np.nan)   # A 가 정의된 망이 절반 이상인 ε 만
            for ax, m in ((a, ma), (b, mb)):
                ax.plot(eps, m, color='k', lw=1.6, ls=LS[road], zorder=6)
            st['road' if road else 'non-road'] = dict(neff=dict(zip(np.round(eps, 4), np.round(ma, 4))), A=dict(zip(np.round(eps, 4), np.round(mb, 3))))
        a.text(0.062, 0.25, 'non-road', fontsize=7.5, ha='left', va='center')
        a.text(0.0013, 0.0105, 'road', fontsize=7.5, ha='left', va='center')
        a.axhline(1 / M, color=FA.GREY, lw=0.5, ls=':', zorder=1)
        a.set(xscale='log', yscale='log', xlim=(eps[0], eps[-1]), ylim=(1 / M / 1.4, 4.0)); a.set_ylabel(r'$n_{\rm eff}(\epsilon)/M$')
        b.axhline(0, color=FA.GREY, lw=0.5, ls=':', zorder=1)
        b.set(ylim=(-0.08, 1.24)); b.set_ylabel(r'$A(\epsilon)$'); b.set_xlabel(r'resolution $\epsilon$ (dex)')
        b.text(0.0013, 0.62, 'road', fontsize=7.5, ha='left'); b.text(0.035, 0.12, 'non-road', fontsize=7.5, ha='left')
        FA.logticks(a); FA.logticks(b, y=False)
        FA.letter(a, '(a)'); FA.letter(b, '(b)')
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig, st


def figB(T, out):
    T = T.copy(); Nb = np.r_[30, 100, 200, 400, 800, 1600, 3200, 1.2e4]
    with mpl.rc_context(FA.RC):
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(FA.W1, 6.2), gridspec_kw=dict(hspace=0.0, left=0.17, right=0.965, top=0.99, bottom=0.07))
        spec = (('chi', r'$\langle\delta_{ij}/d_{ij}\rangle-1$', (4e-3, 1.5)),
                ('lt1', r'$\tilde\lambda_1$', (2e-6, 0.8)),
                ('pr1', r'$\mathrm{PN}_1$', (0.8, 2500)))
        st = {}
        for ax, (y, lab, lim) in zip(axs, spec):
            d = T[T[y] > 0]
            pts(ax, d, 'N', y, s=8)
            for road in (False, True):
                st[(y, road)] = binned(ax, d[(d['cat'] == 'Road') == road], 'N', y, Nb, road)
            ax.set(xscale='log', yscale='log', ylim=lim); ax.set_ylabel(lab)
        x0, x1 = 60, 9000; y0 = 0.25
        axs[1].plot([x0, x1], [y0, y0 * x0 / x1], color=FA.GREY, lw=0.7, ls=':', zorder=1)
        axs[1].text(5200, 1.15e-3, r'$\propto N^{-1}$', fontsize=7.5, color='0.35', ha='left', va='top')
        axs[-1].set_xlabel(r'$N$'); axs[-1].set_xlim(30, 1.5e4)
        for ax, s in zip(axs, ('(a)', '(b)', '(c)')): FA.logticks(ax); FA.letter(ax, s)
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig, st


def step_hist(ax, v, edges, road, label=None):
    h, e = np.histogram(v, bins=edges)
    ax.stairs(h, e, color='k', lw=1.1, ls=LS[road], zorder=5)
    return h


def figC(KP, out):
    nf = KP[KP.I_census > 1e-12]
    with mpl.rc_context(FA.RC):
        fig, (a, b) = plt.subplots(2, 1, figsize=(FA.W1, 4.6), gridspec_kw=dict(hspace=0.36, left=0.15, right=0.965, top=0.985, bottom=0.09))
        ea = np.arange(-13, 0.5, 0.5)
        for road in (False, True):
            step_hist(a, np.log10(nf[nf.road == road].Bfrac), ea, road)
        a.axvline(0, color=FA.GREY, lw=0.7, ls=':', zorder=1)
        a.set(xlim=(-13, 0.5)); a.set_xticks([-12, -9, -6, -3, 0]); a.set_xlabel(r'$\log_{10}(B/\mathcal{I})$'); a.set_ylabel('networks')
        e = nf[nf.Iw0 > 1e-15]
        eb = np.arange(-8, 9.5, 1.0)
        for road in (False, True):
            step_hist(b, np.log10(e[e.road == road].Iw0 / e[e.road == road].B), eb, road)
        b.axvline(0, color=FA.GREY, lw=0.7, ls=':', zorder=1)
        nl, nr_ = int((e.Iw0 <= e.B).sum()), int((e.Iw0 > e.B).sum())
        b.text(-6.0, 0.62, f'one minimum\n{nl}', transform=b.get_xaxis_transform(), ha='center', va='top', fontsize=7.5, color='0.3', linespacing=1.0)
        b.text(4.5, 0.62, f'distinct minima\n{nr_}', transform=b.get_xaxis_transform(), ha='center', va='top', fontsize=7.5, color='0.3', linespacing=1.0)
        b.set(xlim=(-8, 9)); b.set_xticks([-8, -4, 0, 4, 8]); b.set_xlabel(r'$\log_{10}[\mathcal{I}_{\rm w}(10^{-3})/B]$'); b.set_ylabel('networks')
        for ax in (a, b): ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=5))
        FA.letter(a, '(a)'); FA.letter(b, '(b)')
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig, dict(one=nl, distinct=nr_)


def figD(pool, real, resid, out):
    nul = pool[pool.ens != 'real']
    with mpl.rc_context(FA.RC):
        fig, (a, b) = plt.subplots(2, 1, figsize=(FA.W1, 5.2), gridspec_kw=dict(hspace=0.34, left=0.17, right=0.965, top=0.985, bottom=0.08, height_ratios=(1.6, 1.0)))
        xe = np.linspace(-0.05, 1.0, 64); ye = np.linspace(-4.2, -0.3, 64)
        H, _, _ = np.histogram2d(nul.x, np.log10(nul.I), bins=(xe, ye))
        Hm = np.ma.masked_less(H.T, 1)
        cm = mpl.colormaps['Greys']
        a.pcolormesh(xe, 10 ** ye, Hm, cmap=cm, norm=mpl.colors.LogNorm(1, H.max()), shading='flat', zorder=1, rasterized=True, alpha=0.75)
        pts(a, real, 'x', 'I', s=12)
        a.set(yscale='log', xlim=(-0.02, 0.95), ylim=(1e-4, 0.5)); a.set_xticks([0.2, 0.4, 0.6, 0.8])
        a.set_xlabel(r'mean compression $\langle\delta_{ij}/d_{ij}\rangle-1$'); a.set_ylabel(r'$\mathcal{I}$')
        a.text(0.63, 0.21, 'randomizations', fontsize=7.5, color='0.3', ha='center'); a.text(0.13, 1.7e-4, 'road', fontsize=7.5, color='0.3', ha='left')
        FA.logticks(a, x=False); FA.letter(a, '(a)')
        eb = np.arange(-1.0, 0.61, 0.1)
        for road in (False,):
            step_hist(b, resid, eb, road)
        b.axvline(0, color=FA.GREY, lw=0.7, ls=':', zorder=1)
        nb_, na_ = int((resid < 0).sum()), int((resid > 0).sum())
        b.text(0.97, 0.90, f'below {nb_}, above {na_}', transform=b.transAxes, ha='right', va='top', fontsize=7.5, color='0.3')
        b.set(xlim=(-0.8, 0.4)); b.set_xticks([-0.8, -0.4, 0, 0.4]); b.set_xlabel(r'$\Delta\log_{10}\mathcal{I}$ at equal compression'); b.set_ylabel('networks')
        b.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=5))
        FA.letter(b, '(b)')
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig
