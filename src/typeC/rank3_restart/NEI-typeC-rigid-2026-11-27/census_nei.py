"""census_nei.py -- re-aggregate the SBM 10-seed terminals with the census per-pair NEI = var_m(r_ij)/mean_m(r_ij)^2
(all converged terminals, gmax < 1e-6), intra vs inter, overall and at matched d^G (2026-11-27)."""
import os, glob, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); out = {}
for p in (2, 3):
    for net in ['sbm_strong', 'sbm_mod', 'er']:
        rows = []
        for f in sorted(glob.glob(os.path.join(H, f'terminals_{net}_p{p}_s*_pol.npz'))):
            z = np.load(f); X = z['X'][z['gmax'] < 1e-6]; D, lab = z['D'], z['lab']; n = len(D)
            iu = np.triu_indices(n, 1); Rm = np.sqrt(((X[:, :, None, :] - X[:, None, :, :]) ** 2).sum(-1))[:, iu[0], iu[1]]
            nei = Rm.var(0) / Rm.mean(0) ** 2; same = lab[iu[0]] == lab[iu[1]]; dg = D[iu]
            r = dict(seed=f.split('_s')[-1].split('_')[0], intra=float(np.median(nei[same])), inter=float(np.median(nei[~same])),
                     intra_mean=float(nei[same].mean()), inter_mean=float(nei[~same].mean()), nei_mean=float(nei.mean()))
            for g in (1, 2, 3):
                a, b = (dg == g) & same, (dg == g) & ~same
                r[f'd{g}'] = float(np.median(nei[a]) / np.median(nei[b])) if a.sum() >= 10 and b.sum() >= 10 else None
            rows.append(r)
        rat = [r['intra'] / r['inter'] for r in rows]; ratm = [r['intra_mean'] / r['inter_mean'] for r in rows]
        s = dict(n=len(rows), ratio_med=float(np.median(rat)), ratio_range=[float(min(rat)), float(max(rat))], gt1=int(sum(x > 1 for x in rat)),
                 ratio_mean_med=float(np.median(ratm)), gt1_mean=int(sum(x > 1 for x in ratm)), nei_mean_med=float(np.median([r['nei_mean'] for r in rows])))
        for g in (1, 2, 3):
            v = [r[f'd{g}'] for r in rows if r[f'd{g}'] is not None]
            s[f'd{g}'] = [float(np.median(v)), int(sum(x > 1 for x in v)), len(v)] if v else None
        out[f'{net}_p{p}'] = dict(summary=s, seeds=rows); print(net, p, s)
json.dump(out, open(os.path.join(H, 'census_nei.json'), 'w'), indent=1)
