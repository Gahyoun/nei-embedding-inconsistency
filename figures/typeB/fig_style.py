"""B 의 그림 판형 (2단 7.0 in, 1단 W1).

판형: 2단 7.0 in. 축은 네 변 모두 그리고 눈금은 안쪽, 위·오른쪽에도 둔다. 격자·연결선은 없고, 패널 제목 대신 패널 글자 옆에 group 이름을 적는다.
글꼴은 본문과 같은 Times 계열 (STIX), 크기는 축 이름 8.5 pt / 눈금·주석 7.5 pt / 패널 글자 9 pt.
category 색·marker 는 nei_style.STYLE, ensemble 은 채움으로만 구분한다
(real = 채움, degree-preserving null = 반투명 채움 + 테두리, G(n,m) null = 테두리만). legend 없음.
"""
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import nei_style as NS

W2 = 7.0
ALPHA = 0.65
RC = {'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
       'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
       'axes.linewidth': 0.6, 'axes.grid': False, 'axes.spines.top': True, 'axes.spines.right': True,
       'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
       'xtick.major.size': 3.0, 'ytick.major.size': 3.0, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
       'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45,
       'xtick.major.pad': 2.5, 'ytick.major.pad': 2.0, 'axes.labelpad': 2.0, 'lines.linewidth': 0.9,
       'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150}
INK, GREY = '0.15', '0.55'


def logticks(ax, x=True, y=True):
    for on, axis in ((x, ax.xaxis), (y, ax.yaxis)):
        if on:
            axis.set_major_locator(LogLocator(base=10, numticks=12))
            axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
            axis.set_minor_formatter(NullFormatter())


def letter(ax, s, extra=None):
    ax.text(0.035, 0.955, s, transform=ax.transAxes, ha='left', va='top', fontsize=9, color='k', zorder=20)
    if extra:
        ax.text(0.135, 0.955, extra, transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color='0.25', zorder=20)


def real_pts(ax, x, y, cat, s=12, z=4):
    c, m = NS.sty(cat); ec, lw = ('white', 0.4) if cat == 'Road' else ('none', 0)
    ax.scatter(x, y, marker=m, s=s, c=c, edgecolors=ec, linewidths=lw, alpha=ALPHA, zorder=z)


# 도로망 지역 색 (2026-10-04). 도로망은 흰 테두리의 원으로 다른 category 와 구분하고, 지역은 색으로만 구분한다 (Okabe-Ito 부분집합).
# road-minnesota 는 2 km 도시 자료가 아니므로 회색.
REGION_COLOR = {'Asia': '#D55E00', 'Africa': '#E69F00', 'Europe': '#0072B2', 'LatinAmerica': '#009E73', 'US': '#CC79A7', 'other': '0.40'}
REGION_ORDER = ('Asia', 'Africa', 'Europe', 'LatinAmerica', 'US', 'other')


def region_of(r):
    r = '' if r is None or (isinstance(r, float) and np.isnan(r)) else str(r)
    return r if r in REGION_COLOR else 'other'


def road_pts(ax, x, y, regions, s=12, z=4):
    x, y = np.asarray(x), np.asarray(y); reg = np.array([region_of(r) for r in regions])
    for k in REGION_ORDER:
        sel = reg == k
        if sel.any(): ax.scatter(x[sel], y[sel], marker='o', s=s, c=REGION_COLOR[k], edgecolors='white', linewidths=0.4, alpha=ALPHA, zorder=z)


def deg_pts(ax, x, y, cat, s=12):
    c, m = NS.sty(cat)
    ax.scatter(x, y, marker=m, s=s, facecolors=c, edgecolors=c, linewidths=0.5, alpha=0.30, zorder=3)


def gnm_pts(ax, x, y, cat, s=12):
    c, m = NS.sty(cat)
    ax.scatter(x, y, marker=m, s=s, facecolors='none', edgecolors=c, linewidths=0.55, alpha=0.85, zorder=2)


W1 = 3.375


def fig2(D, RZ, out='fig/typeB/typeB_figS2_frustration'):
    """1단 (3.375 in), 위아래로 non-road | road.
    D : index net, cat, frus50, Ibar (real, M=50 묶음).  RZ : null 실현 (net, typ, F, I), 실현마다 M=50.
    배경 = null 실현 하나하나 (degree-preserving 진한 회색, G(n,m) 옅은 회색).
    real network 은 정본 marker 로, 자기 degree-preserving null 의 중심과 가는 선으로 잇는다."""
    stats = {}
    with mpl.rc_context(RC):
        fig, axs = plt.subplots(2, 1, sharex=False, figsize=(W1, 5.3), gridspec_kw=dict(hspace=0.12, left=0.175, right=0.97, top=0.985, bottom=0.075))
        grp = ((D.cat != 'Road', 'non-road'), (D.cat == 'Road', 'road'))
        for ax, (sel, name) in zip(axs, grp):
            d = D[sel]; nets = set(d.index); rz = RZ[RZ.net.isin(nets)]
            g_ = rz[rz.typ == 'gnm']; k_ = rz[rz.typ == 'deg']
            ax.scatter(g_.F, g_.I, s=1.6, c='0.80', lw=0, alpha=0.55, zorder=1, rasterized=True)
            ax.scatter(k_.F, k_.I, s=1.6, c='0.50', lw=0, alpha=0.45, zorder=1.5, rasterized=True)
            cen = k_.groupby('net').agg(F=('F', 'median'), I=('I', 'mean'))
            for net, r_ in d.iterrows():
                c_ = REGION_COLOR[region_of(r_.get('region'))] if r_['cat'] == 'Road' else NS.sty(r_['cat'])[0]
                ax.plot([cen.at[net, 'F'], r_.frus50], [cen.at[net, 'I'], r_.Ibar], color=c_, lw=0.45, alpha=0.45, zorder=2, solid_capstyle='round')
            for cat in NS.present(d.cat):
                h = d[d.cat == cat]
                if cat == 'Road': road_pts(ax, h.frus50, h.Ibar, h['region'] if 'region' in h else ['other'] * len(h), s=13, z=4)
                else: real_pts(ax, h.frus50, h.Ibar, cat, s=13, z=4)
            ax.set(xscale='log', yscale='log', ylabel=r'$\mathcal{I}$')
            own = [(r_.frus50 < k_[k_.net == net].F.min(), r_.Ibar < k_[k_.net == net].I.min()) for net, r_ in d.iterrows()]
            stats[name] = dict(n=len(d), below_all_F=int(sum(a for a, _ in own)), below_all_I=int(sum(b for _, b in own)))
        axs[0].set(xlim=(9e-4, 0.3), ylim=(2.5e-3, 0.4)); axs[0].tick_params(labelbottom=False)
        axs[1].set(xlim=(9e-4, 0.3), ylim=(4e-10, 1.0), xlabel=r'normalized residual stress $F_\star/S_\Delta$')
        axs[1].yaxis.set_major_locator(LogLocator(base=100, numticks=8)); axs[1].yaxis.set_minor_locator(LogLocator(base=10, numticks=20)); axs[1].yaxis.set_minor_formatter(NullFormatter())
        logticks(axs[0]); logticks(axs[1], y=False)
        clipped = {}
        for ax, (sel, name) in zip(axs, grp):          # 축 아래로 나간 null 실현은 아래 축 위에 삼각형으로 표시한다
            z = RZ[RZ.net.isin(set(D[sel].index))]; lo = ax.get_ylim()[0]; c = z[z.I < lo]
            clipped[name] = len(c)
            if len(c): ax.scatter(c.F, np.full(len(c), lo * 1.12), marker='v', s=9, c=np.where(c.typ == 'deg', '0.50', '0.80'), lw=0, zorder=2, clip_on=False)
            assert ((z.F >= ax.get_xlim()[0]) & (z.F <= ax.get_xlim()[1])).all(), 'null realization outside x range'
        for ax, s, (sel, name) in zip(axs, ('(a)', '(b)'), grp): letter(ax, s, f'{name} ({int(sel.sum())})')
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    stats['clipped'] = clipped
    return fig, stats


def soft_edge(C, g, q=0.01):
    lg = np.log10(g); out = np.empty(len(C))
    for i, c in enumerate(C):
        k = int(np.argmax(c >= q)); out[i] = 10 ** np.interp(q, c[k - 1:k + 1], lg[k - 1:k + 1]) if k > 0 else g[0]
    return out


def fig5(Z, out='fig/typeB/typeB_fig5_dos'):
    """Z: typeB_dos.npz (grid, nets, cats, C_real, C_deg, C_gnm)."""
    g = Z['grid']; cats = Z['cats']; road = cats == 'Road'
    gc = g[::2]; mid = np.sqrt(gc[1:] * gc[:-1])                       # 0.1-dex 구간
    dos = lambda C: np.diff(C[:, ::2], axis=1) / np.diff(gc)
    Dr, Dd, Dg = dos(Z['C_real']), dos(Z['C_deg']), dos(Z['C_gnm'])
    ens = (('real', Dr, dict(color=INK, lw=1.15, zorder=4)),
           ('degree-preserving', Dd, dict(color='0.62', lw=1.9, zorder=3, solid_capstyle='round')),
           (r'$G(n,m)$', Dg, dict(color=INK, lw=0.85, ls=(0, (3.2, 1.8)), zorder=4)))
    wr, wd, wg = (soft_edge(Z[k], g) for k in ('C_real', 'C_deg', 'C_gnm'))
    with mpl.rc_context(RC):
        fig = plt.figure(figsize=(W2, 2.35))
        gl = fig.add_gridspec(1, 2, left=0.07, right=0.635, bottom=0.17, top=0.97, wspace=0.05)
        gr = fig.add_gridspec(1, 1, left=0.715, right=0.99, bottom=0.17, top=0.97)
        aA = fig.add_subplot(gl[0]); aB = fig.add_subplot(gl[1], sharey=aA); aC = fig.add_subplot(gr[0])
        for ax, sel, tag in ((aA, ~road, f'non-road ({int((~road).sum())})'), (aB, road, f'road ({int(road.sum())})')):
            for lab, Dm, kw in ens:
                y = np.median(Dm[sel], 0); ax.plot(mid, np.where(y > 0, y, np.nan), **kw)
            x0, x1 = 0.3, 0.8; A = 1.5e-4 / x0 ** 4                      # 기울기 4 의 참고 선분 (fit 아님), 곡선 아래 빈 곳
            ax.plot([x0, x1], [A * x0 ** 4, A * x1 ** 4], color=GREY, lw=0.6, ls=(0, (1, 1.3)))
            ax.text(x1 * 1.1, A * x1 ** 4, r'$\propto\tilde\omega^{4}$', fontsize=7.5, color='0.35', va='center', ha='left')
            ax.set(xscale='log', yscale='log', xlim=(0.012, 3.2), ylim=(1e-4, 6), xlabel=r'$\tilde\omega=(\lambda/\langle\lambda_+\rangle)^{1/2}$')
            logticks(ax); letter(ax, '(a)' if ax is aA else '(b)', tag)
        aA.set_ylabel(r'$D(\tilde\omega)$'); plt.setp(aB.get_yticklabels(), visible=False)
        lab_xy = {'real': (0.030, 1.6e-3, 'right'), 'degree-preserving': (0.0145, 0.25, 'left'), r'$G(n,m)$': (0.115, 2.6e-3, 'left')}
        for lab, _, kw in ens:
            x_, y_, ha = lab_xy[lab]; aA.text(x_, y_, lab, fontsize=7.5, color=kw['color'] if lab != 'degree-preserving' else '0.45', ha=ha, va='center')
        aB.text(0.16, 2.4e-4, 'real', fontsize=7.5, color=INK, ha='left', va='center')
        aB.text(0.0145, 2.0e-2, 'both nulls', fontsize=7.5, color='0.45', ha='left', va='center')
        lo, hi = 0.028, 0.9
        aC.plot([lo, hi], [lo, hi], color=GREY, lw=0.5, ls=(0, (4, 2.5)), zorder=1)
        for cat in NS.present(cats):
            s_ = cats == cat
            if cat == 'Road': road_pts(aC, wd[s_], wr[s_], Z['regions'][s_] if 'regions' in Z.files else ['other'] * int(s_.sum()), s=14)
            else: real_pts(aC, wd[s_], wr[s_], cat, s=14)
        assert ((wr >= lo) & (wr <= hi) & (wd >= lo) & (wd <= hi)).all(), 'points outside panel (c)'
        aC.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi),
               xlabel=r'$\tilde\omega_{1\%}$, degree-preserving null', ylabel=r'$\tilde\omega_{1\%}$, real network')
        logticks(aC); aC.xaxis.set_major_locator(mpl.ticker.FixedLocator([0.05, 0.1, 0.2, 0.5])); aC.yaxis.set_major_locator(mpl.ticker.FixedLocator([0.05, 0.1, 0.2, 0.5]))
        for a_ in (aC.xaxis, aC.yaxis): a_.set_major_formatter(mpl.ticker.FixedFormatter(['0.05', '0.1', '0.2', '0.5']))
        aC.text(0.05, 0.80, 'real stiffer', transform=aC.transAxes, fontsize=7.5, color='0.35', ha='left', va='center')
        aC.text(0.82, 0.036, 'real softer', fontsize=7.5, color='0.35', ha='right', va='center')
        letter(aC, '(c)')
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    st = {}
    for lab, s_ in (('non-road', ~road), ('road', road)):
        st[lab] = dict(n=int(s_.sum()), w1_med=(round(float(np.median(wr[s_])), 3), round(float(np.median(wd[s_])), 3), round(float(np.median(wg[s_])), 3)),
                       real_stiffer_than_deg=int((wr[s_] > wd[s_]).sum()), real_stiffer_than_gnm=int((wr[s_] > wg[s_]).sum()), deg_softer_than_gnm=int((wd[s_] < wg[s_]).sum()))
    return fig, st, (wr, wd, wg)


def overlaps(fig):
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    tl = {ax: set(ax.get_xticklabels(which='both') + ax.get_yticklabels(which='both')) for ax in fig.axes}
    def _drawn(t):   # 축 범위 밖의 눈금 글자는 그려지지 않으므로 검사에서 뺀다
        for ax in fig.axes:
            if t in ax.get_xticklabels(which='both'):
                lo, hi = sorted(ax.get_xlim()); return lo <= t.get_position()[0] <= hi
            if t in ax.get_yticklabels(which='both'):
                lo, hi = sorted(ax.get_ylim()); return lo <= t.get_position()[1] <= hi
        return True
    T = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible() and _drawn(t)]
    S = [(s, s.get_window_extent(r)) for ax in fig.axes for s in ax.spines.values() if s.get_visible()]
    o = [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(T) for b, bb in T[i + 1:] if ba.overlaps(bb)]
    o += [(t.get_text(), 'spine') for t, bt in T for s, bs in S if bt.overlaps(bs) and t not in tl[s.axes] and t.get_text() not in ('',)]
    return o


REGIONS = (('Asia', 'Asia'), ('Africa', 'Africa'), ('Europe', 'Europe'), ('LatinAmerica', 'Latin America'), ('US', 'United States'))


def figS_road(Z, out='fig/typeB/typeB_figS_road_dos'):
    """SI: 도로망 101 개 (Osaka 제외 100) 의 vibrational DOS 를 지역별로 (1 단, 세로 5 패널).
    Z: road101_dos.npz (grid, cities, regions, C_real, C_deg, C_gnm). 곡선 정의는 fig5 와 같다 (0.1 dex 구간, 지역 안 중앙값)."""
    g = Z['grid']; reg = Z['regions']
    gc = g[::2]; mid = np.sqrt(gc[1:] * gc[:-1])
    dos = lambda C: np.diff(C[:, ::2], axis=1) / np.diff(gc)
    Dr, Dd, Dg = dos(Z['C_real']), dos(Z['C_deg']), dos(Z['C_gnm'])
    ens = (('real', Dr, dict(color=INK, lw=1.15, zorder=4)),
           ('degree-preserving', Dd, dict(color='0.62', lw=1.9, zorder=3, solid_capstyle='round')),
           (r'$G(n,m)$', Dg, dict(color=INK, lw=0.85, ls=(0, (3.2, 1.8)), zorder=4)))
    wr, wd, wg = (soft_edge(Z[k], g) for k in ('C_real', 'C_deg', 'C_gnm'))
    st = {}
    with mpl.rc_context(RC):
        fig, axs = plt.subplots(len(REGIONS), 1, sharex=True, sharey=True, figsize=(W1, 6.4),
                                gridspec_kw=dict(hspace=0.0, left=0.165, right=0.965, top=0.99, bottom=0.07))
        for k, (ax, (key, name)) in enumerate(zip(axs, REGIONS)):
            s_ = reg == key
            for lab, Dm, kw in ens:
                y = np.median(Dm[s_], 0)
                if lab == 'real': kw = dict(kw, color=REGION_COLOR[key])   # real 곡선은 Fig. 5(c) 의 지역 색과 맞춘다
                ax.plot(mid, np.where(y > 0, y, np.nan), **kw)
            x0, x1 = 0.3, 0.8; A = 1.5e-4 / x0 ** 4
            ax.plot([x0, x1], [A * x0 ** 4, A * x1 ** 4], color=GREY, lw=0.6, ls=(0, (1, 1.3)))
            if k == 0: ax.text(x1 * 1.1, A * x1 ** 4, r'$\propto\tilde\omega^{4}$', fontsize=7.5, color='0.35', va='center', ha='left')
            ax.set(xscale='log', yscale='log', xlim=(0.012, 3.2), ylim=(1e-4, 6)); logticks(ax)
            letter(ax, f'({"abcde"[k]})', f'{name} ({int(s_.sum())})')
            n = int(s_.sum()); st[key] = dict(n=n, real_stiffer_than_deg=int((wr[s_] > wd[s_]).sum()), real_stiffer_than_gnm=int((wr[s_] > wg[s_]).sum()),
                                              w1_med=(round(float(np.median(wr[s_])), 3), round(float(np.median(wd[s_])), 3), round(float(np.median(wg[s_])), 3)))
            ax.text(0.97, 0.06, f'real stiffer: {st[key]["real_stiffer_than_deg"]}/{n}', transform=ax.transAxes, fontsize=7, color='0.3', ha='right', va='bottom')
        axs[-1].set_xlabel(r'$\tilde\omega=(\lambda/\langle\lambda_+\rangle)^{1/2}$')
        fig.text(0.035, 0.53, r'$D(\tilde\omega)$', rotation=90, ha='center', va='center', fontsize=8.5)
        axs[0].text(0.175, 2.6e-4, 'real', fontsize=7.5, color=REGION_COLOR['Asia'], ha='left', va='center')
        axs[0].text(0.0145, 0.25, 'degree-preserving', fontsize=7.5, color='0.45', ha='left', va='center')
        axs[0].text(0.019, 3e-3, r'$G(n,m)$', fontsize=7.5, color=INK, ha='left', va='center')
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02)
    return fig, st, (wr, wd, wg)
