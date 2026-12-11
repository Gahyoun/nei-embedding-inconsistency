"""compare_solvers.py -- n=75,85,97: original solver (survey_p2) vs guarded solver (rerun_sizes) cell by cell,
and the review's Spearman table under three data choices: A complete cells only (review), B 55 cells substituted,
C sizes 75/85/97 fully replaced by guarded runs. Within-size rho for n=75,85,97 with each solver."""
import os, json, numpy as np
from scipy.stats import spearmanr, wilcoxon
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'NEI-typeC-p1p5-review-2026-11-27')
H = os.path.dirname(os.path.abspath(__file__)) + '/'
r = json.load(open(f'{R0}/survey_rank.json')); p0 = {**json.load(open(f'{R0}/survey_p2.json')), **json.load(open(f'{R0}/restarts_p2p5.json'))['survey']}
g55 = json.load(open(H + 'rerun55.json')); gs = json.load(open(H + 'rerun_sizes.json'))
out = {}
# 1) cell-by-cell on the 251 cells
keys = sorted(gs, key=lambda s: tuple(map(int, s.split(','))))
old = [k for k in keys if p0[k]['M'] == 120]
dF = np.array([gs[k]['F_min'] - p0[k]['F_min'] for k in old])
so, sn = np.array([p0[k]['share_gs'] for k in old]), np.array([gs[k]['share_gs'] for k in old])
no, nn = np.array([p0[k]['nei_terminal'] for k in old]), np.array([gs[k]['nei_terminal'] for k in old])
out['cellwise'] = dict(n_cells=len(old), max_abs_dF=float(np.abs(dF).max()), max_rel_dF=float(np.max(np.abs(dF) / np.array([p0[k]['F_min'] for k in old]))),
    share_old_mean=float(so.mean()), share_new_mean=float(sn.mean()), share_changed=int((np.abs(so - sn) > 1e-9).sum()),
    share_lower=int((sn < so - 1e-9).sum()), share_higher=int((sn > so + 1e-9).sum()), share_max_drop=float((so - sn).max()),
    rho_share_old_new=float(spearmanr(so, sn).statistic), rho_nei_old_new=float(spearmanr(no, nn).statistic),
    wilcoxon_share_p=float(wilcoxon(so, sn).pvalue), nei_old_zero=int((no < 1e-12).sum()), nei_new_zero=int((nn < 1e-12).sum()),
    all_new_M120=all(gs[k]['M'] == 120 for k in keys), new_nan=sum(gs[k]['n_nan'] for k in keys), new_grad=sum(gs[k]['n_grad'] for k in keys))
print(json.dumps(out['cellwise'], indent=0))
# 2) review table under three choices
def Q(n, k):
    i, j = np.triu_indices(n, 1); d = np.minimum(j - i, i + 1 + np.abs(j - k)); return float((d * d).sum())
def table(p, cells):
    n, k = np.array([list(map(int, t.split(','))) for t in cells]).T
    f = np.array([r[t]['F_global'] for t in cells]); g = np.array([p[t]['F_min'] for t in cells]) - f
    q = np.array([Q(a, b) for a, b in zip(n, k)]); h = np.array([p[t]['share_gs'] for t in cells]); I = np.array([p[t]['nei_terminal'] for t in cells])
    res = {}
    for y, lab in ((h, 'hit'), (I, 'NEI'), (np.where(I < 1e-12, 0, I), 'NEI_tied')):
        row = []
        for v in (g, g / q, g / f):
            pooled = spearmanr(v, y).statistic; med = []
            for by in (n, k):
                sc = [spearmanr(v[by == L], y[by == L]).statistic for L in np.unique(by) if (by == L).sum() >= 10 and np.ptp(y[by == L]) and np.ptp(v[by == L])]
                med.append((len(sc), round(float(np.median(sc)), 3)))
            row.append(dict(pooled=round(float(pooled), 3), fixed_n=med[0], fixed_k=med[1]))
        res[lab] = row
    return res
rank3 = [k for k in r if r[k]['rank'] == 3]
pA = p0; cA = [k for k in rank3 if p0[k]['M'] == 120]
pB = {**p0, **{k: {**p0[k], **{a: g55[k][a] for a in ('M', 'F_min', 'share_gs', 'nei_terminal')}} for k in g55}}; cB = rank3
pC = {**p0, **{k: {**p0[k], **{a: gs[k][a] for a in ('M', 'F_min', 'share_gs', 'nei_terminal')}} for k in gs}}; cC = rank3
out['tables'] = {}
for lab, p, c in (('A_complete_only', pA, cA), ('B_55_substituted', pB, cB), ('C_sizes_replaced', pC, cC)):
    out['tables'][lab] = dict(n=len(c), t=table(p, c)); print(lab, len(c))
    for y, rows in out['tables'][lab]['t'].items(): print('  ', y, [(x['pooled'], x['fixed_n'][1], x['fixed_k'][1]) for x in rows])
# 3) within-size rho (rank-3 cells at n=75,85,97), each solver
out['within_n'] = {}
for n in (75, 85, 97):
    cs = [k for k in rank3 if k.startswith(f'{n},')]
    f = np.array([r[t]['F_global'] for t in cs]); q = np.array([Q(n, int(t.split(',')[1])) for t in cs])
    row = {}
    for lab, p in (('orig_complete', {k: p0[k] for k in cs if p0[k]['M'] == 120}), ('guarded', {k: gs[k] for k in cs})):
        ks = [k for k in cs if k in p]; idx = [cs.index(k) for k in ks]
        g = np.array([p[k]['F_min'] for k in ks]) - f[idx]; h = np.array([p[k]['share_gs'] for k in ks]); I = np.array([p[k]['nei_terminal'] for k in ks])
        row[lab] = dict(cells=len(ks), hit_vs_gap=round(float(spearmanr(g, h).statistic), 3), hit_vs_gapQ=round(float(spearmanr(g / q[idx], h).statistic), 3),
                        hit_vs_gapF=round(float(spearmanr(g / f[idx], h).statistic), 3), nei_vs_gapF=round(float(spearmanr(g / f[idx], I).statistic), 3), hit_median=float(np.median(h)))
    out['within_n'][n] = row; print(n, row)
json.dump(out, open(H + 'compare_solvers.json', 'w'), indent=1)
