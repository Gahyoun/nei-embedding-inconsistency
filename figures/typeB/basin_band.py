"""Fig. 1/2 (typeB basin) 재구성: network 별 선 대신 group 별 weighted band, 또는 binned overlap.
입력과 판형은 fig_results3.figA 와 동일 (typeB_neff_19eps.csv, typeB_A_19eps.csv, fig_style.RC, W1).
추세선(중앙)은 그리지 않는다 — 수치는 caption 에 둔다.

bands(...)   : (i)  group 마다 nested quantile 층 [10-90, 25-75] 을 같은 낮은 alpha 로 겹침.
               network 이 몰린 가운데일수록 층이 많이 겹쳐 진해진다. n=1 group 은 얇은 선.
binned(...)  : (ii) group 구분 없이, 각 ε 열에서 곡선이 지나가는 y-bin 을 network 수로 셈 (열마다 network 당 1).
"""
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import fig_style as FA, nei_style as NS

M = 500
LAYERS = ((0.10, 0.90), (0.25, 0.75))   # v2: 0-100 envelope 제거 (outlier 가 탁하게 만듦). 사용 alpha: non-road 0.10, road 0.08
HEX = LinearSegmentedColormap.from_list('nei_bin', ['#ffffff', '#dbe9f4', '#9ec5df', '#2a6f97', '#0b2545'])


def _groups(T, road):
    idx = T.index[(T['cat'] == 'Road') == road]
    if road:
        key = T.loc[idx, 'region'].map(FA.region_of)
        order = [g for g in FA.REGION_ORDER if (key == g).any()]
        col = {g: FA.REGION_COLOR[g] for g in order}
    else:
        key = T.loc[idx, 'cat']
        order = [g for g in NS.ORDER if (key == g).any()]
        col = {g: NS.sty(g)[0] for g in order}
    return idx, key, order, col


def _band(ax, x, Y, c, a_layer, log=False):
    """Y: (n_net, n_eps). 열마다 finite 값이 2개 이상인 곳만 band."""
    n_ok = np.isfinite(Y).sum(0)
    if Y.shape[0] == 1:
        ax.plot(x, Y[0], color=c, lw=0.7, alpha=0.8, zorder=3); return
    ok = n_ok >= 2
    Z = np.log10(Y) if log else Y
    for lo, hi in LAYERS:
        ql = np.full(len(x), np.nan); qh = np.full(len(x), np.nan)
        ql[ok] = np.nanquantile(Z[:, ok], lo, axis=0); qh[ok] = np.nanquantile(Z[:, ok], hi, axis=0)
        if log: ql, qh = 10 ** ql, 10 ** qh
        ax.fill_between(x, ql, qh, where=ok, color=c, alpha=a_layer, lw=0, zorder=2, interpolate=False)


def _frame(a, b, eps):
    a.axhline(1 / M, color=FA.GREY, lw=0.5, ls=':', zorder=1); b.axhline(0, color=FA.GREY, lw=0.5, ls=':', zorder=1)
    a.set(xscale='log', yscale='log', xlim=(eps[0], eps[-1]), ylim=(1 / M / 1.4, 5.0)); a.set_ylabel(r'$n_{\rm eff}(\epsilon)/M$')
    b.set(ylim=(-0.08, 1.27)); b.set_ylabel(r'$A(\epsilon)$'); b.set_xlabel(r'resolution $\epsilon$ (dex)')
    FA.logticks(a); FA.logticks(b, y=False); FA.letter(a, '(a)'); FA.letter(b, '(b)')


def _fig():
    return plt.subplots(2, 1, sharex=True, figsize=(FA.W1, 4.6),
                        gridspec_kw=dict(hspace=0.0, left=0.17, right=0.965, top=0.99, bottom=0.09))


def bands(T, NE, AA, eps, road, out, a_layer=0.07):
    idx, key, order, col = _groups(T, road)
    with mpl.rc_context(FA.RC):
        fig, (a, b) = _fig()
        info = {}
        for g in order:
            nets = key.index[key == g]
            _band(a, eps, NE.loc[nets].values / M, col[g], a_layer, log=True)
            _band(b, eps, np.clip(AA.loc[nets].values, -0.05, 1), col[g], a_layer)
            info[g] = len(nets)
        _frame(a, b, eps)
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02, dpi=300)
    return fig, info


def _density(eps, Y, edges, log, nx=240):
    xf = np.logspace(np.log10(eps[0]), np.log10(eps[-1]), nx); lx = np.log10(eps)
    H = np.zeros((len(edges) - 1, nx))
    for y in Y:
        ok = np.isfinite(y)
        if ok.sum() < 2: continue
        z = np.log10(y) if log else y
        zf = np.interp(np.log10(xf), lx[ok], z[ok], left=np.nan, right=np.nan)
        j = np.searchsorted(edges, zf) - 1
        m = np.isfinite(zf) & (j >= 0) & (j < len(edges) - 1)
        H[j[m], np.nonzero(m)[0]] += 1
    return xf, H


def binned(T, NE, AA, eps, road, out, ny=(60, 60)):
    idx = T.index[(T['cat'] == 'Road') == road]
    with mpl.rc_context(FA.RC):
        fig, (a, b) = _fig()
        ea = np.linspace(np.log10(1 / M / 1.4), np.log10(5.0), ny[0] + 1)
        eb = np.linspace(-0.08, 1.27, ny[1] + 1)
        xa, Ha = _density(eps, NE.loc[idx].values / M, ea, True)
        xb, Hb = _density(eps, np.clip(AA.loc[idx].values, -0.05, 1), eb, False)
        vmax = len(idx) * 0.5
        for ax, x, H, e, lg in ((a, xa, Ha, ea, True), (b, xb, Hb, eb, False)):
            Hm = np.ma.masked_where(H == 0, H)
            yy = 10 ** e if lg else e
            ax.pcolormesh(np.r_[x, x[-1] * (x[-1] / x[-2])], yy, Hm, cmap=HEX,
                          norm=mpl.colors.PowerNorm(0.5, vmin=0, vmax=vmax), shading='flat', zorder=2, rasterized=True)
        _frame(a, b, eps)
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02, dpi=300)
    return fig, dict(n=len(idx), Ha_max=float(Ha.max()), Hb_max=float(Hb.max()))


# ---- v3 (2026-11-19): opacity per network, small categories and sustained outliers as lines ----
def _fracs(Y, k=1.5):
    """Fraction of resolutions (with >=4 finite values and nonzero IQR) at which each row lies outside the Tukey fences."""
    hit = np.zeros(Y.shape[0]); tot = np.zeros(Y.shape[0])
    for j in range(Y.shape[1]):
        y = Y[:, j]; ok = np.isfinite(y)
        if ok.sum() < 4: continue
        q1, q3 = np.quantile(y[ok], [0.25, 0.75]); r = q3 - q1
        if r < 1e-6: continue
        hit += ok & ((y < q1 - k * r) | (y > q3 + k * r)); tot += ok
    return np.where(tot > 0, hit / np.maximum(tot, 1), 0.0)


def bands3(T, NE, AA, eps, road, out, a_max=0.18, n_line=3, k=1.5, frac=0.5, lw=0.6, a_line=0.65):
    """Band opacity: each network contributes the same opacity a1, so a band of n networks has 1-(1-a1)^n per layer;
    a1 is set so that the largest group reaches a_max. Groups with <= n_line networks are drawn as lines, and so is
    any network outside its group's Tukey fences (k IQR) at >= frac of the resolutions in either panel."""
    idx, key, order, col = _groups(T, road)
    nmax = max(int((key == g).sum()) for g in order)
    a1 = 1 - (1 - a_max) ** (1 / nmax)
    info = dict(a1=a1, lines_small={}, outliers={}, band_alpha={})
    with mpl.rc_context(FA.RC):
        fig, (a, b) = _fig()
        for g in order:
            nets = key.index[key == g]; c = col[g]
            Ya = NE.loc[nets].values / M; Yb = np.clip(AA.loc[nets].values, -0.05, 1)
            if len(nets) <= n_line:
                for n in nets:
                    a.plot(eps, NE.loc[n].values / M, color=c, lw=lw, alpha=a_line, zorder=3)
                    b.plot(eps, np.clip(AA.loc[n].values, -0.05, 1), color=c, lw=lw, alpha=a_line, zorder=3)
                info['lines_small'][g] = list(nets); continue
            al = 1 - (1 - a1) ** len(nets); info['band_alpha'][g] = round(al, 3)
            _band(a, eps, Ya, c, al, log=True); _band(b, eps, Yb, c, al)
            o = (_fracs(np.log10(Ya), k) >= frac) | (_fracs(Yb, k) >= frac)
            for n in nets[o]:
                a.plot(eps, NE.loc[n].values / M, color=c, lw=lw, alpha=a_line, zorder=3)
                b.plot(eps, np.clip(AA.loc[n].values, -0.05, 1), color=c, lw=lw, alpha=a_line, zorder=3)
            if o.any(): info['outliers'][g] = list(nets[o])
        _frame(a, b, eps)
        for ext in ('pdf', 'png'): fig.savefig(f'{out}.{ext}', bbox_inches='tight', pad_inches=0.02, dpi=300)
    return fig, info
