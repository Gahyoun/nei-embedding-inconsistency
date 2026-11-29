"""clu_table_block.py TEX OUT_TEX -- 2026-11-17: both tabular blocks of Table tab:sbm-null (main + '(Continued.)'), with everything between them, with two columns added,
<I>_clu (mean over the realizations in res/) and C_clu = Ibar_real/<I>_clu, inserted before the last column (R).
A dagger on <I>_clu marks networks with a realization that did not reach the clustering target (reached=False).
All other cells are copied verbatim from TEX. Also prints, for the dagger networks, the achieved Cbar/Cbar* and T/T*."""
import os, re, sys, json, glob
import numpy as np, pandas as pd
TEX, OUT = sys.argv[1:3]
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mp = dict(pd.read_csv(os.path.join(H, 'code', 'table_name_stem.csv')).values)
L = open(TEX, encoding='utf-8').read().split('\n')
i0 = next(i for i, l in enumerate(L) if r'\label{tab:sbm-null}' in l)
b0 = next(i for i in range(i0, len(L)) if L[i].startswith(r'\begin{tabular}'))
e1 = next(i for i in range(b0, len(L)) if L[i].startswith(r'\end{tabular}'))
b1 = next(i for i in range(e1 + 1, len(L)) if L[i].startswith(r'\end{tabular}'))   # the table continues in a second table*
num = lambda s: float(re.sub(r'[^0-9.eE+-]', '', s.replace(r'\!\times\!10^{', 'e').replace('}', '')))
f3 = lambda x: f'{x:#.3g}'
out, n = [], 0
for l in L[b0:b1 + 1]:
    if l.startswith(r'\begin{tabular}'):
        out.append(l.replace('{lrrrrrrrrrrc}', '{lrrrrrrrrrrrrc}')); continue
    if l.startswith('Network &'):
        f = l.rstrip().rstrip('\\').rstrip().split('&')
        f = f[:-1] + [r' $\langle\mathcal I\rangle_{\rm clu}$ ', r' $\mathcal C_{\rm clu}$ '] + f[-1:]
        out.append('&'.join(f) + r'\\'); continue
    if r'\multicolumn{12}' in l:
        out.append(l.replace(r'\multicolumn{12}', r'\multicolumn{14}')); continue
    f = [x.strip() for x in l.rstrip().rstrip('\\').rstrip().split('&')]
    if len(f) == 12 and f[0].startswith(r'\quad'):
        name = f[0].replace(r'\quad', '').strip(); s = mp[name]
        J = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(H, 'res', f'{s}__clu__r*.json')))]
        assert len(J) == 10, (name, len(J))
        Ic = np.mean([j['I'] for j in J]); ok = all(j.get('reached', True) for j in J)
        cell = f3(Ic) + ('' if ok else r'$^\dagger$')
        f = f[:-1] + [cell, f'{num(f[4]) / Ic:.2f}'] + f[-1:]
        out.append(r'\quad ' + ' & '.join([name] + f[1:]) + r' \\'); n += 1
        if not ok:
            print(name, 'Cbar/Cbar* %.3f-%.3f' % (min(j['C_null'] / j['C_real'] for j in J), max(j['C_null'] / j['C_real'] for j in J)),
                  'T/T* %.3f-%.3f' % (min(j['T_null'] / j['T_real'] for j in J), max(j['T_null'] / j['T_real'] for j in J)))
        continue
    out.append(l)
assert n == 63, n
open(OUT, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('rows', n, '->', OUT)
