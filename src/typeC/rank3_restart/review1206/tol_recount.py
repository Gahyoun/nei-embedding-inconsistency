"""tol_recount.py -- terminal NEI = 0 count at n=75,85,97 (196 cells with 120 valid restarts in both solvers) as a function of
the zero threshold tau, for the original solver (survey_p2) and the guarded solver (rerun_sizes). Terminal NEI uses all valid
endpoints, so tau is the only tolerance in the count. Output tol_recount.json."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R0 = os.path.join(HERE, '..', 'NEI-typeC-p1p5-review-2026-11-27')
p0 = {**json.load(open(os.path.join(R0, 'survey_p2.json'))), **json.load(open(os.path.join(R0, 'restarts_p2p5.json')))['survey']}
gs = json.load(open(os.path.join(HERE, 'rerun_sizes.json')))
keys = [k for k in gs if p0[k]['M'] == 120]
o = np.array([p0[k]['nei_terminal'] for k in keys]); n = np.array([gs[k]['nei_terminal'] for k in keys])
so = np.array([p0[k]['share_gs'] for k in keys]); sn = np.array([gs[k]['share_gs'] for k in keys])
taus = [1e-30, 1e-25, 1e-20, 1e-16, 1e-12, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
z, zn = o < 1e-12, n < 1e-12; m = z & ~zn
out = dict(cells=len(keys), scan=[dict(tau=t, old=int((o < t).sum()), new=int((n < t).sum())) for t in taus],
           zero_iff_share1=dict(old=bool(np.all(z == (so == 1))), new=bool(np.all(zn == (sn == 1)))),
           transitions=dict(zero_zero=int((z & zn).sum()), zero_to_pos=int(m.sum()), pos_to_zero=int((~z & zn).sum()), pos_pos=int((~z & ~zn).sum())),
           zero_to_pos_new_share=dict(median=float(np.median(sn[m])), min=float(sn[m].min())), zero_to_pos_new_nei_median=float(np.median(n[m])))
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(HERE, 'tol_recount.json'), 'w'), indent=1)
