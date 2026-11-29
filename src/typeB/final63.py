"""final63.py -- assemble inventory.csv, module_rows_63.csv, kappa_bound_nonroad.csv, delta_sep.csv, census63_summary.json.
Run after mod63.py, kappa63.py and agg63.py (2026-11-14)."""
import os, json, glob
import numpy as np, pandas as pd
from scipy.stats import binomtest, spearmanr
P = os.environ.get('HONE', 'data')  # project data root
HA = f'{P}/NEI-trackA-2026-11-10/hess_pdim_nonroad'; TB = f'{P}/Hessian-basin measure/data/typeB_results'
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out')
man = json.load(open(f'{HA}/manifest63.json')); names = [m['name'] for m in man]; Nof = {m['name']: m['N'] for m in man}
fin = lambda x: x is not None and x == x
sgn = lambda lt, gt: float(binomtest(int(min(lt, gt)), int(lt + gt), 0.5).pvalue) if lt + gt else float('nan')
RN = {n: json.load(open(f'{H}/mod/{n}.json')) for n in names if os.path.exists(f'{H}/mod/{n}.json')}
XP = json.load(open(f'{H}/xpdim_delta.json'))
r165 = pd.read_csv(f'{TB}/typeB_results_165.csv'); r165['name'] = r165.net.replace({'ca-sandi auths': 'ca-sandi_auths'}); r165 = r165.set_index('name')
pn = pd.read_csv(f'{TB}/typeB_landscape_null_pernet.csv'); pn = pn[~pn.road]
kb = pd.read_csv(f'{TB}/typeB_kappa_bound_97.csv'); kb['name'] = kb.net.replace({'ca-sandi auths': 'ca-sandi_auths'})

# ---------------------------------------------------------------- kappa
kn = []
for f in glob.glob(f'{H}/kappa_*.jsonl'):
    kn += [json.loads(l) for l in open(f) if l.strip()]
kn = {x['name']: x for x in kn}
KR = []
for n in names:
    old = kb[kb.name == n]
    if len(old):
        o = old.iloc[0]
        KR.append(dict(name=n, N=Nof[n], source='typeB_kappa_bound_97 (census terminals, M=500)', terminals='all 500', n_term=500,
                       n_ok=int(o.n_ok), n_fail=int(o.n_fail), B=float(o.B), I=float(o.I_census), B_over_I=float(o.Bfrac),
                       dF_med=float(o.dF_med), dF_max=float(o.dF_max), status='prev'))
    x = kn.get(n)
    if x is not None and n not in set(kb.name):
        I = RN[n]['chk_I500'][1] if n in RN else x.get('I_chk')
        st_ = x.get('status') if 'error' not in x else 'error'
        KR.append(dict(name=n, N=Nof[n], source='kappa63.py (S9 real terminals, float32->fp64)',
                       terminals='0,25,...,475' if x.get('n_term') == 20 else 'all 500', n_term=x.get('n_term'), n_ok=x.get('n_ok'), n_fail=x.get('n_fail'),
                       B=x.get('B'), I=I, B_over_I=(x['B'] / I) if fin(x.get('B')) else None, dF_med=x.get('dF_med'), dF_max=x.get('dF_max'),
                       status=st_, B_partial=x.get('B_partial'), n_done=x.get('n_done'), secs=x.get('secs'), error=x.get('error')))
    elif x is None and n not in set(kb.name):
        KR.append(dict(name=n, N=Nof[n], source='not computed', status='missing'))
kdf = pd.DataFrame(KR)
rep = []
for n, x in kn.items():
    if n in set(kb.name):
        o = kb[kb.name == n].iloc[0]
        rep.append(dict(name=n, N=x['N'], B_new_500=x['B'], B_new_sub20=x.get('B_sub20'), B_prev=float(o.B), ratio_new_prev=x['B'] / float(o.B),
                        I_new=x['I_chk'], I_prev=float(o.I_census), dF_med_new=x['dF_med'], dF_med_prev=float(o.dF_med), n_fail_new=x['n_fail'], n_fail_prev=int(o.n_fail)))
kdf.to_csv(f'{H}/kappa_bound_nonroad.csv', index=False)
pd.DataFrame(rep).to_csv(f'{H}/kappa_repro_check.csv', index=False)


def kstats(df):
    r = df.B_over_I.astype(float).dropna()
    return dict(n=int(r.size), med=float(r.median()), max=float(r.max()), argmax=str(df.loc[r.idxmax(), 'name']),
                n_below_1e6=int((r < 1e-6).sum()), n_fail_terms=int(df.loc[r.index, 'n_fail'].sum()))


kb90 = kb[kb.I_census > 1e-12].rename(columns={'Bfrac': 'B_over_I'})
k_prev_all = kstats(kb90.assign(name=kb90.name)); k_prev_nr = kstats(kb90[~kb90.road])
k_new_nr = kstats(kdf[kdf.B_over_I.notna()])
newonly = kdf[(kdf.source.str.startswith('kappa63')) & kdf.B_over_I.notna()]
k_new_all = kstats(pd.concat([kb90[['name', 'B_over_I', 'n_fail']], newonly[['name', 'B_over_I', 'n_fail']]], ignore_index=True))

# ---------------------------------------------------------------- module rows
rows = []
for n in names:
    o = RN.get(n, {}); r = dict(name=n, N=Nof[n], B_pl=o.get('B'), B_dc=o.get('Bd'), real_s9=n in RN and not o.get('real_missing'))
    for m in ('gnm', 'deg', 'psbm', 'sbm'):
        r[f'R_{m}'] = o.get('null_done', {}).get(m)
    for key in ('dc', 'pl'):
        for Mx in (50, 500):
            b = o.get(f'{key}_M{Mx}')
            if b:
                for k in ('f_inter', 'I_intra', 'I_inter', 'ell', 'n_shell', 'I'):
                    r[f'{key}_M{Mx}_{k}'] = b[k]
                r[f'{key}_M{Mx}_ratio'] = b['I_intra'] / b['I_inter']
        rg = o.get(f'{key}_rig')
        if rg:
            r[f'{key}_rho_mod'], r[f'{key}_rho_all'] = rg; r[f'{key}_rho_ratio'] = rg[0] / rg[1] if fin(rg[0]) else None
        for tag in ('or500', 'or50'):
            q = o.get(f'{key}_{tag}')
            if q:
                for k in ('B_prime', 'n_st', 'n_eff', 'A'):
                    r[f'{key}_{tag}_{k}'] = q.get(k)
        q = o.get(f'{key}_2x2r')
        if q:
            for k, v in q.items():
                r[f'{key}_2x2_{k}'] = v
            r[f'{key}_2x2_conc'] = q['b_intra'] / (q['b_intra'] + q['b_inter']) > q['f_intra']
        r[f'{key}_AMI'] = o.get(f'{key}_amir')
        for m in ('gnm', 'deg', 'psbm', 'sbm'):
            q = o.get(f'null_{m}', {}).get(key)
            if q:
                for k in ('I_intra', 'I_inter', 'ell', 'I', 'n_eff', 'A'):
                    r[f'null_{m}_{key}_{k}'] = q.get(k)
    for m in ('gnm', 'deg', 'psbm', 'sbm'):
        q = o.get(f'null_{m}', {})
        r[f'null_{m}_spec_neff03'] = q.get('n_eff03'); r[f'null_{m}_AMI_dc'] = q.get('AMI_dc')
    r['spec500_k_S9'] = o.get('spec500', {}).get('k'); r['spec500_neff_S9'] = o.get('spec500', {}).get('n_eff')
    r['spec50_k_S9'] = o.get('spec50', {}).get('k'); r['spec50_neff_S9'] = o.get('spec50', {}).get('n_eff')
    r['spec50_neff_census'] = float(r165.loc[n, 'D2_03_50']); r['spec500_neff_census'] = float(r165.loc[n, 'D2_03'])
    rows.append(r)
MR = pd.DataFrame(rows); MR.to_csv(f'{H}/module_rows_63.csv', index=False)

# ---------------------------------------------------------------- Delta_sep
DR = []
for n in names:
    o = RN.get(n); d = dict(name=n, N=Nof[n])
    src = o if (o and 'real_D500' in o) else XP.get(n)
    if src:
        for tag in ('D500', 'D50'):
            q = src[f'real_{tag}']
            d.update({f'real{tag[1:]}_Dsep': q['D_sep'], f'real{tag[1:]}_Dwithin': q['D_within'], f'real{tag[1:]}_I': q['I'],
                      f'real{tag[1:]}_k': q['k'], f'real{tag[1:]}_neff': q['n_eff'], f'real{tag[1:]}_Iid_err': abs(q['I_identity'] / q['I'] - 1)})
        d['real_terminals'] = 'nei_s9/X' if src is o else 'X_pdim'
    dl = [x for x in (o or {}).get('deg_D', []) if x]
    d['deg_R'] = len(dl)
    if dl:
        d.update(deg_Dsep=float(np.mean([x['D_sep'] for x in dl])), deg_Dwithin=float(np.nanmean([x['D_within'] for x in dl])),
                 deg_I=float(np.mean([x['I'] for x in dl])), deg_neff=float(np.mean([x['n_eff'] for x in dl])),
                 deg_Ichk=float(max(abs(x['I'] / x['I_json'] - 1) for x in dl)), deg_neffchk=float(max(abs(x['n_eff'] - x['n_eff_json']) for x in dl)))
    else:
        d['deg_missing_reason'] = ('no S9 run (single-block partitions)' if not o or o.get('real_missing') else
                                   'no degree null run (dc partition single block)' if (o.get('null_done', {}).get('deg', 0) == 0) else
                                   'null spectra not computed (N>2000)')
    DR.append(d)
DS = pd.DataFrame(DR)
for M_ in ('500', '50'):
    DS[f'real{M_}_sep_contrast'] = DS[f'real{M_}_Dsep'] / DS[f'real{M_}_Dwithin']
DS['deg_sep_contrast'] = DS.deg_Dsep / DS.deg_Dwithin
DS.to_csv(f'{H}/delta_sep.csv', index=False)


def paired(a, b):
    m = a.notna() & b.notna(); lt = int((a[m] < b[m]).sum()); gt = int((a[m] > b[m]).sum())
    return dict(n=int(m.sum()), lower=lt, higher=gt, ties=int(m.sum()) - lt - gt, p_sign=sgn(lt, gt),
                real_med=float(a[m].median()), null_med=float(b[m].median()), ratio_med=float((a[m] / b[m]).median()))


dsum = dict(n_real=int(DS.real500_Dsep.notna().sum()), n_paired=int((DS.deg_R > 0).sum()),
            Dsep500_vs_deg=paired(DS.real500_Dsep, DS.deg_Dsep), Dsep50_vs_deg=paired(DS.real50_Dsep, DS.deg_Dsep),
            Dwithin500_vs_deg=paired(DS.real500_Dwithin, DS.deg_Dwithin), I50_vs_deg=paired(DS.real50_I, DS.deg_I),
            neff50_vs_deg=paired(DS.real50_neff, DS.deg_neff), sep_contrast500_vs_deg=paired(DS.real500_sep_contrast, DS.deg_sep_contrast),
            sep_contrast50_vs_deg=paired(DS.real50_sep_contrast, DS.deg_sep_contrast))
m = (DS.deg_R > 0) & DS.real50_Dsep.notna()
x = np.log(DS.real50_neff[m] / DS.deg_neff[m]); y5 = np.log(DS.real500_Dsep[m] / DS.deg_Dsep[m]); y50 = np.log(DS.real50_Dsep[m] / DS.deg_Dsep[m])
dsum['neff_up_and_Dsep_down'] = dict(M500=int(((x > 0) & (y5 < 0)).sum()), M50=int(((x > 0) & (y50 < 0)).sum()), n=int(m.sum()),
                                     neff_up=int((x > 0).sum()))
dsum['spearman_logneffratio_logDsepratio'] = dict(M500=[float(v) for v in spearmanr(x, y5)], M50=[float(v) for v in spearmanr(x, y50)])
r_ = DS.real500_Dsep.notna()
dsum['real500_Dsep_over_I_med'] = float((DS.real500_Dsep / DS.real500_I)[r_].median())
dsum['real500_sep_contrast_med'] = float(DS.real500_sep_contrast[r_].median())
dsum['real500_sep_contrast_gt1'] = int((DS.real500_sep_contrast[r_] > 1).sum())
dsum['identity_max_rel_err'] = float(np.nanmax(DS[['real500_Iid_err', 'real50_Iid_err']].values))
dsum['deg_I_vs_json_max_rel_err'] = float(np.nanmax(DS.deg_Ichk)) if DS.deg_Ichk.notna().any() else None
dsum['missing_deg'] = DS[DS.deg_R == 0][['name', 'N', 'deg_missing_reason']].to_dict('records')

# ---------------------------------------------------------------- inventory
kd = kdf.set_index('name')
INV = []
for n in names:
    o = RN.get(n, {}); mr = MR.set_index('name').loc[n]; dd = DS.set_index('name').loc[n]
    INV.append(dict(name=n, N=Nof[n], cat=r165.loc[n, 'cat'],
                    basin_census='M=500 n_eff,k (eps 19 levels); A(eps)', basin_census_present=bool(fin(r165.loc[n, 'D2_03'])),
                    A03_present=bool(fin(r165.loc[n, 'A_03'])),
                    hessian_census='lam1, PN1, soft_frac, chi_proxy (M=500)', hessian_S9_res_hess_M=500,
                    null_landscape_deg_R=int(pn[(pn.net == r165.loc[n, 'net']) & (pn.typ == 'deg')].R.iloc[0]) if len(pn[(pn.net == r165.loc[n, 'net']) & (pn.typ == 'deg')]) else 0,
                    null_landscape_M=50,
                    kappa_source=kd.loc[n, 'source'] if n in kd.index else 'missing', kappa_n_term=kd.loc[n, 'n_term'] if n in kd.index else None,
                    kappa_status=kd.loc[n, 'status'] if n in kd.index else 'missing',
                    module_partition_blocks_pl=mr.B_pl, module_partition_blocks_dc=mr.B_dc, module_real_S9_M=500 if mr.real_s9 else 0,
                    pair_split_dc=bool(fin(mr.get('dc_M500_I_intra'))), ell_sh_dc_M500_n_shell=mr.get('dc_M500_n_shell'),
                    null_R_gnm=mr.R_gnm, null_R_deg=mr.R_deg, null_R_psbm=mr.R_psbm, null_R_sbm=mr.R_sbm,
                    orientation_dc_M500=bool(fin(mr.get('dc_or500_n_eff'))), orientation_dc_M50=bool(fin(mr.get('dc_or50_n_eff'))),
                    AMI_dc=bool(fin(mr.get('dc_AMI'))), two_by_two_dc=bool(fin(mr.get('dc_2x2_b_intra'))),
                    null_spectra_deg_R=int(dd.deg_R), Dsep_real=bool(fin(dd.real500_Dsep)), Dsep_deg=bool(dd.deg_R > 0)))
pd.DataFrame(INV).to_csv(f'{H}/inventory.csv', index=False)

# ---------------------------------------------------------------- summary
MC = json.load(open(f'{H}/module_counts.json'))
BH = {}
for (ob, ty), g in pn.groupby(['obs', 'typ']):
    lt = int((g.real < g.nmed).sum()); gt = int((g.real > g.nmed).sum())
    BH[f'{ob}_{ty}'] = dict(n=len(g), real_med=float(g.real.median()), null_med=float(g.nmed.median()), lower=lt, higher=gt,
                           ties=len(g) - lt - gt, p_sign=sgn(lt, gt), below_all=int((g.real < g.nmin).sum()), above_all=int((g.real > g.nmax).sum()))
bh = pd.read_csv(f'{H}/basin_hessian63.csv')
x = bh.s9_neff50 / 50; y = bh.ne03_degmed
BH['ne03_deg_S9terminal_spectra'] = dict(n=len(bh), lower=int((x < y).sum()), higher=int((x > y).sum()), p_sign=sgn(int((x < y).sum()), int((x > y).sum())),
                                         note='real n_eff(0.03, first 50) from res_hess spectra of the nei_s9 terminals vs census degree-null median (R=50)')
BH['census_vs_S9_neff500'] = dict(k_equal=int((bh.s9_k500 == bh.k_03).sum()), rel_diff_abs_med=float((bh.s9_neff500 / bh.D2_03 - 1).abs().median()),
                                  rel_diff_abs_max=float((bh.s9_neff500 / bh.D2_03 - 1).abs().max()))
BH['basin_census'] = dict(n=len(bh), n_all_distinct_at_0p01_note='see typeB_neff_19eps.csv', A03_med=float(bh.A_03.median()), A03_n=int(bh.A_03.notna().sum()),
                          neff500_med=float(bh.D2_03.median()), chi_real_med=float(bh.chi_real.median()), PN1_med=float(bh.pr1.median()),
                          lam1_med=float(bh.lam1.median()), soft_frac_med=float(bh.soft_frac.median()))
BH['S9_terminals_with_negative_mode'] = dict(n_networks_any=int((bh.s9_frac_terms_with_neg > 0).sum()), med_frac=float(bh.s9_frac_terms_with_neg.median()),
                                             max_frac=float(bh.s9_frac_terms_with_neg.max()), argmax=str(bh.loc[bh.s9_frac_terms_with_neg.idxmax(), 'name']))
S = dict(created='2026-11-14', networks=len(names), basin_hessian=BH, module_counts=MC,
         kappa=dict(prev_all90=k_prev_all, prev_nonroad25=k_prev_nr, new_nonroad63=k_new_nr, new_all=k_new_all,
                    new_computed=[r['name'] for r in KR if r.get('source', '').startswith('kappa63') and fin(r.get('B_over_I'))],
                    not_computed=[dict(name=r['name'], N=r['N'], status=r.get('status')) for r in KR if not fin(r.get('B_over_I'))],
                    repro=rep),
         delta_sep=dsum)
json.dump(S, open(f'{H}/census63_summary.json', 'w'), indent=1, default=float)
print(json.dumps(dict(kappa={k: v for k, v in S['kappa'].items() if k not in ('repro', 'new_computed')}, delta=dsum), default=float)[:4000])
