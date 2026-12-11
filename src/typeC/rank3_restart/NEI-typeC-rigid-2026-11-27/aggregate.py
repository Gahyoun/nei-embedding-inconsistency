"""aggregate.py -- per-seed metrics of the rigid-domain pilot over graph seeds 1127-1136 -> agg.json (2026-11-27)."""
import json, os, glob, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(1127, 1137); NETS = ['sbm_strong', 'sbm_mod', 'er']

def med(x): x = [v for v in x if v == v]; return float(np.median(x)) if x else float('nan')

def metrics(r):
    b = r['basins']; d = np.array([x['dist'] for x in b]); m = {}
    m['n_basins'] = r['n_basins']; m['n_drop'] = r['n_drop']; m['evr1'] = r['evr'][0]
    m['gap_ok'] = (r['gap_small_max'] is None or r['gap_small_max'] < 1e-9) and (r['gap_large_min'] is None or r['gap_large_min'] > 1e-3)
    m['bp'] = med([x['bp'] for x in b]); m['bp_rnd'] = med([x['bp_rnd'] for x in b])
    far = d >= (np.median(d) if len(d) else 0); m['bp_far'] = med([x['bp'] for x, f in zip(b, far) if f])
    m['flip_frac'] = float(np.mean([x['flips'] > 0 for x in b])) if b else float('nan')
    m['q10'] = med([x['q10_own'] for x in b]); m['q10_rand'] = 10 / r['dof']
    m['kappa'] = med([x['kappa_own'] for x in b])
    m['kappa_near'] = med([x['kappa_own'] for x, dd in zip(b, d) if dd < 0.1]); m['n_near'] = int((d < 0.1).sum())
    m['kappa_far'] = med([x['kappa_own'] for x, dd in zip(b, d) if dd > 1]); m['n_far'] = int((d > 1).sum())
    m['br_soft10'] = float(np.mean(r['br_modes'][:10])); m['br_rand'] = r['br_random']
    m['pr_soft10'] = med(r['pr_modes'])
    m['br_pc12'] = float(np.mean(r['br_pcs'][:2])); m['br_pc12_rnd'] = float(np.mean(r['br_pcs_rnd'][:2]))
    m['pc1_in_soft10'] = r['cum_pc']['0'][r['ns'].index(10)] if isinstance(list(r['cum_pc'])[0], str) else r['cum_pc'][0][r['ns'].index(10)]
    for g in (1, 2, 3):
        v = r['match_dG'].get(str(g)); m[f'ratio_d{g}'] = v['med_intra'] / v['med_inter'] if v else float('nan')
    return m

A = {}
for p in (2, 3):
    for net in NETS:
        rows = []
        for s in SEEDS:
            f = os.path.join(H, f'res_p{p}_s{s}.json')
            if os.path.exists(f): rows.append(metrics(json.load(open(f))[net]))
        A[f'{net}_p{p}'] = rows
json.dump(A, open(os.path.join(H, 'agg.json'), 'w'), indent=1)

keys = ['n_basins', 'n_drop', 'evr1', 'bp', 'bp_rnd', 'bp_far', 'flip_frac', 'q10', 'kappa', 'kappa_near', 'n_near', 'kappa_far', 'n_far',
        'br_soft10', 'pr_soft10', 'br_pc12', 'br_pc12_rnd', 'pc1_in_soft10', 'ratio_d1', 'ratio_d2', 'ratio_d3']
for p in (2, 3):
    print(f'\n######## p={p}   (median [min, max] over seeds)')
    for k in keys:
        line = f'{k:14s}'
        for net in NETS:
            v = np.array([r[k] for r in A[f'{net}_p{p}']], float); v2 = v[~np.isnan(v)]
            line += f' | {net:10s} {np.median(v2):8.3g} [{v2.min():.3g},{v2.max():.3g}] n={len(v2)}' if len(v2) else f' | {net:10s} -'
        print(line)
    for net in NETS:
        R = A[f'{net}_p{p}']; n = len(R)
        c = lambda f: sum(bool(f(r)) for r in R)
        print(f'counts {net} p={p}: bp>bp_rnd {c(lambda r: r["bp"] > r["bp_rnd"])}/{n}; br_pc12>rnd {c(lambda r: r["br_pc12"] > r["br_pc12_rnd"])}/{n}; '
              f'q10>rand {c(lambda r: r["q10"] > r["q10_rand"])}/{n}; br_soft10<=2*rand {c(lambda r: r["br_soft10"] <= 2 * r["br_rand"])}/{n}; '
              f'ratio_d1<1 {c(lambda r: r["ratio_d1"] < 1)}/{n} ratio_d2<1 {c(lambda r: r["ratio_d2"] < 1)}/{n}; kappa_near<1 {c(lambda r: r["kappa_near"] < 1)}/{c(lambda r: r["n_near"] > 0)}; '
              f'kappa_far>1 {c(lambda r: r["kappa_far"] > 1)}/{c(lambda r: r["n_far"] > 0)}; gap_ok {c(lambda r: r["gap_ok"])}/{n}')
