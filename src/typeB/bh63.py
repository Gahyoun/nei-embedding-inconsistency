"""bh63.py -- basin/Hessian table of the 63 non-road networks (2026-11-14).
Census values (typeB_results_165.csv, typeB_landscape_null_pernet.csv; M=500 real, R=50 x M=50 nulls) are copied as they are;
s9_* columns recompute the M=500 / first-50 spectral classes (eps=0.03, 64 softest log10 lam_tilde, complete linkage) and the
terminal medians of lam1, PN1, soft_frac from res_hess (projected Hessian of the nei_s9 real terminals, seeds 1000..1499).
Output: c63/out/basin_hessian63.csv"""
import os, sys, json
import numpy as np, pandas as pd
P = os.environ.get('HONE', 'data')  # project data root
S9 = f'{P}/nei_s9'; HA = f'{P}/NEI-trackA-2026-11-10/hess_pdim_nonroad'; TB = f'{P}/Hessian-basin measure/data/typeB_results'
sys.path.insert(0, S9)
import s9_lib as L
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
man = pd.DataFrame(json.load(open(f'{HA}/manifest63.json')))
r165 = pd.read_csv(f'{TB}/typeB_results_165.csv'); nr = r165[~r165.road].copy()
nr['name'] = nr.net.replace({'ca-sandi auths': 'ca-sandi_auths'})
pn = pd.read_csv(f'{TB}/typeB_landscape_null_pernet.csv'); pn = pn[~pn.road]
out = []
for _, r in man.iterrows():
    zs = [np.load(f'{HA}/res_hess/{r.stem}__b{b:02d}.npz', allow_pickle=True) for b in range(10)]
    assert (np.concatenate([z['terminals'] for z in zs]) == np.arange(500)).all()
    lt = np.concatenate([z['lam'][:, :64] for z in zs]) / np.concatenate([z['mean_pos'] for z in zs])[:, None]
    st = {k: np.concatenate([z[k] for z in zs]) for k in ('lam1', 'PN1', 'soft_frac', 'n_neg')}
    c500 = L.classes(L.dspec_matrix(lt), 500, (0.03,))[0.03]; c50 = L.classes(L.dspec_matrix(lt[:50]), 50, (0.03,))[0.03]
    out.append(dict(name=r['name'], s9_hess_X_source=str(zs[0]['X_source']), s9_k500=int(c500.max() + 1), s9_neff500=L.n_eff_of(c500),
                    s9_k50=int(c50.max() + 1), s9_neff50=L.n_eff_of(c50), s9_lam1_med=float(np.median(st['lam1'])),
                    s9_PN1_med=float(np.median(st['PN1'])), s9_soft_med=float(np.median(st['soft_frac'])),
                    s9_frac_terms_with_neg=float((st['n_neg'] > 0).mean())))
hc = pd.DataFrame(out)
pw = pn.pivot_table(index='net', columns=['obs', 'typ'], values=['real', 'nmed'])
bh = nr[['name', 'net', 'cat', 'N', 'k_03', 'D2_03', 'k_03_50', 'D2_03_50', 'A_03', 'lam1', 'pr1', 'soft_frac', 'mean_pos', 'negfrac',
         'k_03_deg', 'D2_03_deg', 'D2_03_gnm']].copy()
for ob in ('F', 'I', 'chi', 'soft_frac', 'lam1', 'pr1', 'ne03'):
    bh[f'{ob}_real'] = bh.net.map(pw[('real', ob, 'deg')]); bh[f'{ob}_degmed'] = bh.net.map(pw[('nmed', ob, 'deg')]); bh[f'{ob}_gnmmed'] = bh.net.map(pw[('nmed', ob, 'gnm')])
bh = bh.merge(hc, on='name'); assert len(bh) == 63
bh.drop(columns=['net']).to_csv(f'{H}/basin_hessian63.csv', index=False)
