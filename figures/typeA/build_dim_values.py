"""build_dim_values.py OLD_CSV TRACK OUT_CSV -- 2026-11-16: final values of the non-road dimension sweep (Fig. fig_dim_empirical).
p = 2 columns (name, stem, cat, N, Ibar2, Ideg2, Rdeg2, nb2) are taken unchanged from OLD_CSV (built by build_figS5.py from the
census tables). p = 1, 3, 4, 5 are recomputed from TRACK/res_pdim (real: blocks b; deg: realizations r, M = 50 each), with
TRACK/res_pdim_fix replacing res_pdim for inf-USAir97 and ia-primary-school-proximity (census edge-length convention).
m(p) = Ibar_real(p) / Ibar_real(2); C_deg(p) = Ibar_real(p) / <I(p)>_deg."""
import os, re, sys, json, collections
import numpy as np, pandas as pd

OLD, TR, OUT = sys.argv[1:4]
FIX = {'inf-USAir97', 'ia-primary-school-proximity'}
res = collections.defaultdict(list)
for d in ('res_pdim', 'res_pdim_fix'):
    for f in os.listdir(os.path.join(TR, d)):
        m = re.match(r'(.+?)__(real|deg|gnm)__(?:r(\d+)__)?p(\d)(?:__b(\d+))?\.json$', f)
        if not m or (m.group(1) in FIX) != (d == 'res_pdim_fix'): continue
        res[(m.group(1), m.group(2), int(m.group(4)))].append(json.load(open(os.path.join(TR, d, f)))['I'])
D = pd.read_csv(OLD, index_col=0)[['stem', 'cat', 'N', 'Ibar2', 'Ideg2', 'Rdeg2', 'nb2']].copy()
for p in (1, 3, 4, 5):
    D[f'Ibar{p}'] = [float(np.mean(res[(s, 'real', p)])) if res[(s, 'real', p)] else np.nan for s in D.stem]
    D[f'nb{p}'] = [len(res[(s, 'real', p)]) for s in D.stem]
    D[f'Ideg{p}'] = [float(np.mean(res[(s, 'deg', p)])) if res[(s, 'deg', p)] else np.nan for s in D.stem]
    D[f'Rdeg{p}'] = [len(res[(s, 'deg', p)]) for s in D.stem]
for p in (1, 2, 3, 4, 5): D[f'm{p}'] = D[f'Ibar{p}'] / D.Ibar2
for p in (1, 2, 3, 4, 5): D[f'Cdeg{p}'] = D[f'Ibar{p}'] / D[f'Ideg{p}']
D.to_csv(OUT)
print({f'p{p}': dict(m=int(D[f'm{p}'].notna().sum()), Cdeg=int(D[f'Cdeg{p}'].notna().sum()),
                    nb=sorted(set(D.get(f'nb{p}', pd.Series([10])).astype(int))), Rdeg=sorted(set(D[f'Rdeg{p}'].astype(int))))
       for p in (1, 2, 3, 4, 5)})
print('below 1e-3 (m):', {p: list(D.index[D[f'm{p}'] < 1e-3]) for p in (1, 3, 4, 5)})
print('outside 10^-1.5..10^1.5 (C_deg):', {p: list(D.index[(D[f'Cdeg{p}'] < 10 ** -1.5) | (D[f'Cdeg{p}'] > 10 ** 1.5)]) for p in (1, 2, 3, 4, 5)})
print('outside 10^-3..10^2 (m):', {p: list(D.index[(D[f'm{p}'] < 1e-3) | (D[f'm{p}'] > 1e2)]) for p in (1, 3, 4, 5)})
