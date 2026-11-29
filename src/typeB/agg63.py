"""agg63.py -- census63 aggregation of type B (2026-11-14).

Counts follow typeB_fill.py (tab:module, tab:module-ladder) and fill_ami_1101.py (AMI, 2x2) verbatim, applied to
  prev : NEI-typeB-skeleton-2026-10-26/typeB_module_rows.json (N<=2000, the values behind the 1101h text)
  new  : c63/out/mod/<name>.json (63 non-road, mod63.py)
plus the local residual B/I (kappa) and Delta_sep (real vs own degree null).
"""
import os, json, glob, statistics as st
import numpy as np, pandas as pd
from scipy.stats import binomtest, spearmanr

P = os.environ.get('HONE', 'data')  # project data root
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TB = f'{P}/Hessian-basin measure/data/typeB_results'
med = lambda v: float(st.median(v)) if len(v) else float('nan')
fin = lambda x: x is not None and x == x


def sign(lt, gt):
    return float(binomtest(int(min(lt, gt)), int(lt + gt), 0.5).pvalue) if lt + gt else float('nan')


def complete(o):
    return 'dc_M500' in o and all(o['null_done'][m] == 5 for m in ('deg', 'sbm'))


def module_counts(R, spec50_key='spec50', spec500_key='spec_recomp'):
    S = {}
    D = [o for o in R.values() if 'dc_M500' in o]
    rat = [o['dc_M500']['I_intra'] / o['dc_M500']['I_inter'] for o in D]
    S['pair_split'] = dict(n=len(D), n_intra_gt_inter=int(sum(r > 1 for r in rat)), ratio_med=med(rat),
                           ratio_min=float(min(rat)), ratio_max=float(max(rat)))
    ell = [o['dc_M500']['ell'] for o in D if fin(o['dc_M500']['ell'])]
    S['ell_sh'] = dict(n_with_shell=len(ell), n_pos=int(sum(e > 0 for e in ell)), med=med(ell))
    rg = [o['dc_rig'][0] / o['dc_rig'][1] for o in D if o.get('dc_rig') and fin(o['dc_rig'][0])]
    S['rigidity'] = dict(n=len(rg), ratio_med=med(rg), n_below1=int(sum(r < 1 for r in rg)))
    # ladder (M=50), typeB_fill.py
    Lr = [o for o in R.values() if complete(o) and o['Bd'] > 1 and o['B'] > 1 and all(o['null_done'][m] == 5 for m in ('gnm', 'psbm'))]
    col = {'gnm': ('null_gnm', 'pl'), 'deg': ('null_deg', 'dc'), 'SBM': ('null_psbm', 'pl'), 'DC-SBM': ('null_sbm', 'dc')}
    lad = dict(n=len(Lr))
    lad['ell'] = {k: med([o[a][p]['ell'] for o in Lr if fin(o[a][p]['ell'])]) for k, (a, p) in col.items()}
    lad['ell']['real'] = med([o['dc_M50']['ell'] for o in Lr if fin(o['dc_M50']['ell'])])
    lad['inter_over_gnm'] = {k: med([o[a][p]['I_inter'] / o['null_gnm'][p]['I_inter'] for o in Lr]) for k, (a, p) in col.items()}
    lad['inter_over_gnm']['real'] = med([o['dc_M50']['I_inter'] / o['null_gnm']['dc']['I_inter'] for o in Lr])
    lad['intra_over_gnm'] = {k: med([o[a][p]['I_intra'] / o['null_gnm'][p]['I_intra'] for o in Lr]) for k, (a, p) in col.items()}
    lad['intra_over_gnm']['real'] = med([o['dc_M50']['I_intra'] / o['null_gnm']['dc']['I_intra'] for o in Lr])
    lad['n_or_eff'] = {k: med([o[a][p]['n_eff'] for o in Lr if 'n_eff' in o[a][p]]) for k, (a, p) in col.items()}
    lad['n_or_eff']['real'] = med([o['dc_or50']['n_eff'] for o in Lr if 'dc_or50' in o])
    lad['A_or'] = {k: med([o[a][p]['A'] for o in Lr if fin(o[a][p].get('A'))]) for k, (a, p) in col.items()}
    lad['A_or']['real'] = med([o['dc_or50']['A'] for o in Lr if 'dc_or50' in o and fin(o['dc_or50'].get('A'))])
    lad['n_spec_eff03'] = {k: med([o[a]['n_eff03'] for o in Lr if 'n_eff03' in o[a]]) for k, (a, p) in col.items()}
    lad['n_spec_eff03']['real'] = med([o[spec50_key]['n_eff'] for o in Lr if spec50_key in o])
    lad['n_spec_eff03_n'] = {k: sum('n_eff03' in o[a] for o in Lr) for k, (a, p) in col.items()}
    below = {}
    for k, (a, p) in col.items():
        below[k] = dict(intra=int(sum(o[f'{p}_M50']['I_intra'] < o[a][p]['I_intra'] for o in Lr)),
                        inter=int(sum(o[f'{p}_M50']['I_inter'] < o[a][p]['I_inter'] for o in Lr)), n=len(Lr))
    lad['real_below'] = below
    lad['ns_real_gt'] = {k: dict(gt=int(sum(o[spec50_key]['n_eff'] > o[col[k][0]]['n_eff03'] for o in Lr if spec50_key in o and 'n_eff03' in o[col[k][0]])),
                                 n=int(sum(spec50_key in o and 'n_eff03' in o[col[k][0]] for o in Lr))) for k in col}
    S['ladder'] = lad
    # AMI and 2x2, fill_ami_1101.py
    A = {n: o['dc_amir'] for n, o in R.items() if o.get('dc_amir') is not None}
    X = [o['dc_2x2r'] for o in R.values() if 'dc_2x2r' in o]
    S['ami'] = dict(n=len(A), med=med(list(A.values())), max=float(max(A.values())) if A else None,
                    argmax=max(A, key=A.get) if A else None)
    S['or_vs_spec_M500'] = dict(n_or_eff_med=med([R[n]['dc_or500']['n_eff'] for n in A]),
                                n_spec_eff_med=med([R[n][spec500_key]['n_eff'] for n in A if spec500_key in R[n]]))
    m2 = lambda k: med([p[k] for p in X])
    S['two_by_two'] = dict(n=len(X), b_intra=m2('b_intra'), w_intra=m2('w_intra'), b_inter=m2('b_inter'), w_inter=m2('w_inter'),
                           f_intra=m2('f_intra'), n_conc=int(sum(p['b_intra'] / (p['b_intra'] + p['b_inter']) > p['f_intra'] for p in X)))
    return S


def kappa_counts(kdf):
    r = kdf['B'] / kdf['I']
    return dict(n=int(r.notna().sum()), med=float(r.median()), max=float(r.max()), argmax=str(kdf.loc[r.idxmax(), 'name']),
                n_below_1e6=int((r < 1e-6).sum()), n_fail_terms=int(kdf['n_fail'].sum()))


if __name__ == '__main__':
    man = json.load(open(f'{P}/NEI-trackA-2026-11-10/hess_pdim_nonroad/manifest63.json'))
    names = [m['name'] for m in man]
    R0 = json.load(open(f'{P}/NEI-typeB-skeleton-2026-10-26/typeB_module_rows.json'))
    RN = {n: json.load(open(f'{HERE}/out/mod/{n}.json')) for n in names if os.path.exists(f'{HERE}/out/mod/{n}.json')}
    for o in RN.values():
        o['spec_recomp'] = o.get('spec500')            # new spec500 = spectra of the same recomputed terminals (= old spec_recomp)
    r165 = pd.read_csv(f'{TB}/typeB_results_165.csv').set_index('net').rename(index={'ca-sandi auths': 'ca-sandi_auths'})
    for n, o in RN.items():                            # census-terminal M=50 n_eff (= old spec50 definition)
        o['spec50_census'] = dict(n_eff=float(r165.loc[n, 'D2_03_50']), k=int(r165.loc[n, 'k_03_50']))
    out = dict(prev=module_counts(R0), new=module_counts(RN, spec50_key='spec50_census'),
               new_spec50_S9terminals=module_counts(RN)['ladder']['n_spec_eff03']['real'])
    out['new']['ladder']['ns_real_gt_S9terminals'] = module_counts(RN)['ladder']['ns_real_gt']
    Nof = {m['name']: m['N'] for m in man}
    out['new_N_le_2000'] = module_counts({n: o for n, o in RN.items() if Nof[n] <= 2000}, spec50_key='spec50_census')
    out['new_N_gt_2000'] = module_counts({n: o for n, o in RN.items() if Nof[n] > 2000}, spec50_key='spec50_census')
    json.dump(out, open(f'{HERE}/out/module_counts.json', 'w'), indent=1, default=float)
    print(json.dumps(out, default=float)[:3000])
