import os, sys, glob, json
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
import census_io as C
NULLS = ('gnm', 'deg', 'psbm', 'sbm')
NW = pd.read_csv(os.path.join(H, '..', '..', 'repo', 'data', 'networks.csv')); NR = NW[NW.group == 'non-road']; cat = NR.set_index('network').category
def prep(df):
    df = df.copy(); df['Fcert'] = df.Q - (df.Q - df.F_mean) * df.RHS ** 2; df['cert_gap'] = (df.F_mean - df.Fcert) / df.F_mean
    if 'F_inf' in df:
        df['gap'] = (df.F_mean - df.F_inf) / df.F_mean; df['eta'] = np.sqrt((df.Q - df.F_inf) / (df.Q - df.F_mean)); df['capture'] = (df.RHS - 1) / (df.eta - 1)
    return df
A = prep(pd.DataFrame([json.load(open(f)) for f in glob.glob(f'{H}/out/*.json')]))
A = A[(A.model != 'real') | A.cert]
B = prep(pd.DataFrame([json.load(open(f)) for f in glob.glob(f'{H}/out_cert/*.json')]))
R50 = pd.DataFrame([json.load(open(f)) for f in glob.glob(f'{H}/out_real50/*.json')]).set_index('network')
def cg(s): Fc = s['Q'] - (s['Q'] - s['F_mean']) * s['RHS'] ** 2; return (s['F_mean'] - Fc) / s['F_mean']
R50['cert50'] = R50.m50.map(cg); R50['NEI50'] = R50.m50.map(lambda s: s['NEI']); R50['cert500r'] = R50.m500_rescaled.map(cg)
allreal = pd.concat([A[A.model == 'real'], B[B.model == 'real']]).drop_duplicates('network').set_index('network')
R50 = R50.join(allreal[['cert_gap', 'NEI']])
nulls = pd.concat([A[A.model != 'real'], B[B.model != 'real']]).groupby(['network', 'model'])[['cert_gap', 'NEI']].median().unstack()
nulls.columns = [f'{a}_{b}' for a, b in nulls.columns]
M = R50[['cert50', 'NEI50', 'n']].join(nulls); M['category'] = M.index.map(cat)
ra = A[(A.model == 'real') & A.cert].set_index('network')
TA = R50.join(ra[['F_inf', 'rank', 'null', 'lmin', 'pr', 'gap', 'capture', 'reused', 'weighted']], how='inner')
s50 = TA.m50.apply(pd.Series)
TA['eta50'] = np.sqrt((s50.Q - TA.F_inf) / (s50.Q - s50.F_mean)); TA['capture50'] = (s50.RHS - 1) / (TA.eta50 - 1); TA['gap50'] = (s50.F_mean - TA.F_inf) / s50.F_mean
nul = A[A.model != 'real'].groupby(['network', 'model'])[['capture', 'gap', 'rank', 'pr']].median().unstack(); nul.columns = [f'{a}_{b}' for a, b in nul.columns]
cnt = A[A.model != 'real'].groupby(['network', 'model']).size().unstack().add_prefix('n_')
TA = TA.join(nul).join(cnt).join(nulls); TA['category'] = TA.index.map(cat)
T_ = C.tasks(); lv, lg = {}, {}
for nm in TA.index:
    stem, G, w, edges, Ln, D = C.real(T_[nm]); lv[nm] = int((np.bincount(edges.ravel(), minlength=len(D)) == 1).sum())
    if np.isfinite(TA.loc[nm].get('rank_gnm', np.nan)):
        s, e, L_, D_ = C.null(T_[nm], 'gnm', 0); lg[nm] = int((np.bincount(e.ravel(), minlength=len(D_)) == 1).sum())
TA['leaves'] = pd.Series(lv); TA['leaves_gnm'] = pd.Series(lg)
def cmp(df, pairs):
    out = []
    for q, rq in pairs:
        for m in NULLS:
            if f'{q}_{m}' not in df: continue
            d = df[[rq, f'{q}_{m}']].dropna()
            if len(d) < 6: continue
            dd = d.iloc[:, 0] - d.iloc[:, 1]
            out.append(dict(q=q, null=m, n=len(d), real_gt=int((dd > 0).sum()), real_lt=int((dd < 0).sum()), med_real=d.iloc[:, 0].median(), med_null=d.iloc[:, 1].median(), p=wilcoxon(dd).pvalue))
    return pd.DataFrame(out)
CMPa = cmp(TA, [('gap', 'gap50'), ('capture', 'capture50'), ('rank', 'rank'), ('pr', 'pr')])
CMPb = cmp(M, [('cert_gap', 'cert50'), ('NEI', 'NEI50')])
d = TA.dropna(subset=['rank_gnm', 'leaves_gnm']); dd = TA.dropna(subset=['rank_deg'])
EXTRA = dict(rho_leaf=spearmanr(np.log(d['rank'] / d.rank_gnm), (d.leaves - d.leaves_gnm) / d.n), n_leaf=len(d),
             rho_deg=spearmanr(dd['rank'], dd.rank_deg), n_deg=len(dd), ratio_deg=float(np.median(dd['rank'] / dd.rank_deg)),
             rescale=float((R50.cert500r - R50.cert_gap).abs().max()), m50_vs_500=(float(R50.cert50.median()), float(R50.cert_gap.median())),
             scale_resid=float(max(A.scale_resid_max.max(), B.scale_resid_max.max())), all_cert=bool(A.cert.all()), rank_null_max=int((A['rank'] - A['null']).abs().max()))
if __name__ == '__main__':
    print(len(TA), len(M)); print(CMPa.round(4).to_string()); print(CMPb.round(4).to_string()); print(EXTRA)
    TA.drop(columns=['m50', 'm500_rescaled', 'm50_rescaled']).to_csv(f'{H}/typeA_nonroad_psat_N2000.csv'); M.to_csv(f'{H}/typeA_nonroad_certgap_60.csv')
    pd.concat([CMPa.assign(set='F_inf certified'), CMPb.assign(set='all with stored terminals, M=50')]).to_csv(f'{H}/typeA_nonroad_tests.csv', index=False)
