"""clu_counts.py TEX OUT_CSV -- 2026-11-16: counts for the clustering-matched null sentences of the manuscript.
real, gnm, deg are read from the rows of Table tab:sbm-null in TEX (the values the reader sees); <I>_clu is the mean of
res/<stem>__clu__rNN.json over all realizations present; dagger = some realization has reached=False."""
import os, re, sys, json, glob
import numpy as np, pandas as pd
TEX, OUT = sys.argv[1:3]
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mp = dict(pd.read_csv(os.path.join(H, 'code', 'table_name_stem.csv')).values)
L = open(TEX, encoding='utf-8').read().split('\n')
i0 = next(i for i, l in enumerate(L) if r'\label{tab:sbm-null}' in l)
num = lambda s: float(re.sub(r'[^0-9.eE+-]', '', s.replace(r'\!\times\!10^{', 'e').replace('}', '')))
rows = []
for l in L[i0:i0 + 160]:
    f = [x.strip() for x in l.rstrip('\\ ').split('&')]
    if len(f) == 12 and '/' in f[-1] or (len(f) == 12 and f[0].startswith(r'\quad')):
        name = f[0].replace(r'\quad', '').strip()
        rows.append(dict(name=name, real=num(f[4]), gnm=num(f[5]), deg=num(f[7])))
D = pd.DataFrame(rows).drop_duplicates('name'); D['stem'] = D.name.map(mp)
assert D.stem.notna().all() and len(D) == 63, (len(D), list(D.name[D.stem.isna()]))
def clu(s):
    J = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(H, 'res', f'{s}__clu__r*.json')))]
    return (np.mean([j['I'] for j in J]) if J else np.nan, len(J), all(j.get('reached', True) for j in J))
C3 = [clu(s) for s in D.stem]
D['clu'] = [c[0] for c in C3]; D['Rclu'] = [c[1] for c in C3]; D['reached'] = [c[2] for c in C3]
D['Cclu'] = D.real / D.clu
D.to_csv(OUT, index=False)
def report(X, tag):
    print(f'[{tag}] n={len(X)}  clu<deg {int((X.clu < X.deg).sum())}  real<clu {int((X.real < X.clu).sum())}  '
          f'median Cclu {X.Cclu.median():.3f} (IQR {X.Cclu.quantile(.25):.2f}-{X.Cclu.quantile(.75):.2f})  '
          f'gnm>deg>clu>real {int(((X.gnm > X.deg) & (X.deg > X.clu) & (X.clu > X.real)).sum())}')
V = D[D.Rclu > 0]
print('R distribution:', V.Rclu.value_counts().to_dict(), ' missing:', list(D.name[D.Rclu == 0]))
print('not reached (dagger):', list(D.name[~D.reached & (D.Rclu > 0)]))
report(V, 'all with values'); report(V[V.reached], 'reached only')
print('Cclu>=1:', V[V.Cclu >= 1][['name', 'Cclu']].round(3).values.tolist())
print('clu>=deg:', list(V.name[V.clu >= V.deg]))
