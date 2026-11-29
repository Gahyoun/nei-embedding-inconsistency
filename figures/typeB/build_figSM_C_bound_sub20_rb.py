"""build_figSM_C_bound_sub20_rb.py -- 2026-11-20: red/blue translucent overlap version of
 -- 2026-11-17: SM Fig. C (local quadratic residual B/I) with ONE sampling rule for
all 63 non-road networks: 20 terminals (0, 25, ..., 475) of the census real terminals nei_s9/X (float32 -> fp64),
pair-distance normalisation and I from all 500 (kappa_sub20_1117/kappa_sub20_all63.csv).
Road: the 65 networks with N<=1000 above the floor (typeB_kappa_bound_97.csv), unchanged.
Networks in which most of the 20 terminals fail the Cholesky test are open triangles above the axis.
Run from Project-HONE:  python3 NEI-typeB-census63-2026-11-14/figs_1116/build_figSM_C_bound_sub20.py
"""
import os, sys
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
HB = os.path.join(os.getcwd(), 'Hessian-basin measure'); sys.path.insert(0, HB)
import fig_style as FA
DR = os.path.join(HB, 'data', 'typeB_results')
BASE = os.path.join(os.getcwd(), 'NEI-typeB-census63-2026-11-14')
OUT = os.path.join(BASE, 'figs_1116')
K = pd.read_csv(os.path.join(BASE, 'kappa_sub20_1117', 'kappa_sub20_all63.csv'))
K['n_ok'] = 20 - K.n_fail
K['fail_major'] = K.n_fail > K.n_ok
R = pd.read_csv(os.path.join(DR, 'typeB_kappa_bound_97.csv')); R = R[R.road & (R.I_census > 1e-12)]
e = np.arange(-13, 1.51, 0.5)
with mpl.rc_context(FA.RC):
    fig, ax = plt.subplots(1, 1, figsize=(FA.W1, 2.3), gridspec_kw=dict(left=0.15, right=0.965, top=0.97, bottom=0.2))
    ok = K[~K.fail_major]
    h_all, _ = np.histogram(np.log10(ok.B_over_I), bins=e)
    h_rd, _ = np.histogram(np.log10(R.Bfrac), bins=e)
    CB, CR = '#2b6cb0', '#c53030'
    ax.stairs(h_all, e, fill=True, color=CB, alpha=0.30, lw=0, zorder=3, label='non-road (63)')
    ax.stairs(h_rd, e, fill=True, color=CR, alpha=0.30, lw=0, zorder=3, label=r'road, $N\leq1000$ (65)')
    ax.stairs(h_all, e, color=CB, lw=0.9, zorder=5)
    ax.stairs(h_rd, e, color=CR, lw=0.9, zorder=4)
    top = max(h_all.max(), h_rd.max())
    for _, r in K[K.fail_major].iterrows():
        ax.plot(np.log10(r.B_over_I), 0.5, marker='^', ms=4.5, mfc='white', mec='#2b6cb0', mew=0.8, zorder=6, clip_on=False)
    ax.axvline(0, color=FA.GREY, lw=0.7, ls=':', zorder=1)
    ax.set(xlim=(-13, 1.5), ylim=(0, top * 1.12)); ax.set_xticks([-12, -9, -6, -3, 0])
    ax.set_xlabel(r'$\log_{10}(B/\mathcal{I})$'); ax.set_ylabel('networks')
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=4))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'typeB_resSM_C_bound_sub20_rb.{ext}'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
allv = np.r_[K.B_over_I.values, R.Bfrac.values]
print('non-road', len(K), 'median %.2e below1e-6 %d max %.3g (%s)' % (K.B_over_I.median(), (K.B_over_I < 1e-6).sum(),
      K.B_over_I.max(), K.loc[K.B_over_I.idxmax(), 'name']))
print('non-road failed terminals', int(K.n_fail.sum()), 'in', int((K.n_fail > 0).sum()), 'networks; majority-fail', list(K[K.fail_major].name))
print('road', len(R), 'median %.2e below1e-6 %d max %.3g' % (R.Bfrac.median(), (R.Bfrac < 1e-6).sum(), R.Bfrac.max()))
print('all', len(allv), 'median %.2e below1e-6 %d' % (np.median(allv), (allv < 1e-6).sum()))
