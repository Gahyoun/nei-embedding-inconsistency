"""mod63.py NAME [NAME ...] -- module resolution of type B and Delta_sep for the 63 non-road networks (2026-11-14).

Definitions are those of NEI-typeB-skeleton-2026-10-26/typeB_module.py (s9_lib: pair_split, orientation,
between_within, adjusted_share, n_eff_of, dspec_matrix, classes). Sources:
  real   : nei_s9/res/<stem>__real__r00.json (M50, M500, rigidity, orientation incl. its 500-terminal state partition)
           and nei_s9/X/<stem>__real__r00.npy (500 terminals, seeds 1000..1499, float32 -> float64)
  nulls  : nei_s9/res/<stem>__{gnm,deg,psbm,sbm}__rNN.json (R=5, M=50); degree null terminals nei_s9/X/<stem>__deg__rNN.npy
  real spectral classes: res_hess/<stem>__bNN.npz of NEI-trackA-2026-11-10/hess_pdim_nonroad (projected Hessian of the
           same nei_s9 real terminals, 10 blocks x 50, terminal index = 50 b + row), lam_tilde = lam[:64] / mean_pos,
           complete linkage of D_spec at eps = 0.03 -- the original definition (64 softest log10 lam_tilde).
  null spectral classes: 'spectral'.part03 of the null json (S9_SPEC=1 runs; present only for N <= 2000).
The between-class part and Delta_sep are accumulated in one pass over node pairs; for a terminal partition with class
sums s_k = sum_{a in k} y_a, y_a = (d^(a) - mu)/mu (mu = mean over the terminals of the group):
  I_b(pair) = (1/M) sum_k |s_k|^2 / n_k        (= s9_lib.between_within)
  sum_{a,b} |zeta_a - zeta_b|^2 = 2 M sum_a |y_a|^2,  sum_{a,b same class} = sum_k (2 n_k T_k - 2 |s_k|^2)
  Delta_sep = E[|zeta_a - zeta_b|^2 / (2Q) | different class], Delta_within = same over a != b in one class,
  with 2Q = N(N-1) (pairs with mu > 0). Identity check: I = (1/M^2) sum_{a,b} |zeta_a - zeta_b|^2 / 2Q.
Output: c63/out/mod/<name>.json
"""
import os, sys, json, time
import numpy as np
P = os.environ.get('HONE', 'data')  # project data root
S9 = f'{P}/nei_s9'; HA = f'{P}/NEI-trackA-2026-11-10/hess_pdim_nonroad'
os.environ.setdefault('NEI_ARCH', f'{S9}/arch')
sys.path[:0] = [S9]
import s9_lib as L
from t3_common import stem_of
from sklearn.metrics import adjusted_mutual_info_score as ami
OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out', 'mod')
os.makedirs(OUTD, exist_ok=True)
man = {m['name']: m for m in json.load(open(f'{HA}/manifest63.json'))}
NULLS = ('gnm', 'deg', 'psbm', 'sbm')


def real_spec(hstem):
    zs = [np.load(f'{HA}/res_hess/{hstem}__b{b:02d}.npz', allow_pickle=True) for b in range(10)]
    t = np.concatenate([z['terminals'] for z in zs]); assert (t == np.arange(500)).all()
    assert all(str(z['X_source']) == 'nei_s9/X' for z in zs) or True
    lam = np.concatenate([z['lam'][:, :64] for z in zs]); mp = np.concatenate([z['mean_pos'] for z in zs])
    return lam / mp[:, None], str(zs[0]['X_source'])


def pass_stats(Xs, groups, labs, target=3e7):
    """groups: list of dict(idx=terminal indices, parts={pname: labels over idx}). labs: {key: node labels}.
    Returns per group: Q, sum r (all / intra per key), and per part: I_b sums (all / intra per key), Delta sums."""
    M, N, _ = Xs.shape
    acc = []
    for g in groups:
        idx = np.asarray(g['idx']); m = idx.size
        a = dict(Q=0, sr=0.0, sr_in={k: 0.0 for k in labs}, nin={k: 0 for k in labs}, parts={})
        for pn, lab in g['parts'].items():
            lab = np.asarray(lab); o = np.argsort(lab, kind='stable'); u, st, cnt = np.unique(lab[o], return_index=True, return_counts=True)
            a['parts'][pn] = dict(order=o, starts=st, n=cnt, sb=0.0, sb_in={k: 0.0 for k in labs}, T=np.zeros(cnt.size), Ssq=np.zeros(cnt.size))
        a['Ta'] = np.zeros(m); acc.append(a)
    b = max(1, int(target // (M * N)))
    for i0 in range(0, N - 1, b):
        I = np.arange(i0, min(N - 1, i0 + b))
        D = np.sqrt(((Xs[:, I, None, :] - Xs[:, None, :, :]) ** 2).sum(-1))       # (M, b, N)
        mask = np.arange(N)[None, :] > I[:, None]
        d = D[:, mask]                                                             # (M, p) pairs (i, j>i), row-major
        ii, jj = np.nonzero(mask); ii = I[ii]
        same = {k: lab[ii] == lab[jj] for k, lab in labs.items()}
        for g, a in zip(groups, acc):
            dg = d[np.asarray(g['idx'])]; m = dg.shape[0]
            mu = dg.mean(0); ok = mu > 0
            dc = dg[:, ok] - mu[ok]; muo = mu[ok]
            var = (dc * dc).mean(0); r = var / muo ** 2
            a['Q'] += int(ok.sum()); a['sr'] += float(r.sum())
            for k in labs:
                s_ = same[k][ok]; a['sr_in'][k] += float(r[s_].sum()); a['nin'][k] += int(s_.sum())
            y = dc / muo
            a['Ta'] += (y * y).sum(1)
            for pn, pp in a['parts'].items():
                ys = y[pp['order']]
                sk = np.add.reduceat(ys, pp['starts'], axis=0)                 # (K, p) class sums of y
                sk2 = sk * sk
                rb = (sk2 / pp['n'][:, None]).sum(0) / m
                pp['sb'] += float(rb.sum())
                for k in labs:
                    pp['sb_in'][k] += float(rb[same[k][ok]].sum())
                pp['Ssq'] += sk2.sum(1)
    out = []
    for g, a in zip(groups, acc):
        m = len(g['idx']); Q = a['Q']; res = dict(M=m, Q=Q, I=a['sr'] / Q, parts={})
        res['I_in_sum'] = {k: a['sr_in'][k] / Q for k in labs}; res['f_intra'] = {k: a['nin'][k] / Q for k in labs}
        for pn, pp in a['parts'].items():
            T = np.add.reduceat(a['Ta'][pp['order']], pp['starts'])
            n = pp['n'].astype(float)
            tot = 2 * m * a['Ta'].sum(); same_ = float((2 * n * T - 2 * pp['Ssq']).sum())
            ncross = m * m - float((n * n).sum()); nsame = float((n * (n - 1)).sum())
            res['parts'][pn] = dict(k=int(n.size), n_eff=float(1 / ((n / m) ** 2).sum()), I_b=pp['sb'] / Q,
                                    I_b_in={k: pp['sb_in'][k] / Q for k in labs},
                                    D_sep=(tot - same_) / ncross / (2 * Q) if ncross > 0 else float('nan'),
                                    D_within=same_ / nsame / (2 * Q) if nsame > 0 else float('nan'),
                                    I_identity=tot / (m * m) / (2 * Q))
        out.append(res)
    return out


def run(name):
    t0 = time.time(); mf = man[name]; s = stem_of(mf['path'])
    o = dict(name=name, stem=s, hstem=mf['stem'], N=mf['N'])
    lab = {}
    for key, d in (('pl', 'part_plain'), ('dc', 'part')):
        f = f'{S9}/{d}/{s}.npz'
        if os.path.exists(f):
            lab[key] = np.load(f)['lab']
    o['B'] = int(lab['pl'].max() + 1) if 'pl' in lab else None; o['Bd'] = int(lab['dc'].max() + 1) if 'dc' in lab else None
    fr = f'{S9}/res/{s}__real__r00.json'
    o['null_done'] = {m: sum(os.path.exists(f'{S9}/res/{s}__{m}__r{r:02d}.json') for r in range(5)) for m in NULLS}
    # real spectral classes from res_hess (same terminals as nei_s9/X real)
    lt, xsrc = real_spec(mf['stem']); o['hess_X_source'] = xsrc
    c500 = L.classes(L.dspec_matrix(lt), 500, (0.03,))[0.03]; c50 = L.classes(L.dspec_matrix(lt[:50]), 50, (0.03,))[0.03]
    o['spec500'] = dict(k=int(c500.max() + 1), n_eff=L.n_eff_of(c500)); o['spec50'] = dict(k=int(c50.max() + 1), n_eff=L.n_eff_of(c50))
    if not os.path.exists(fr):
        o['real_missing'] = True
        json.dump(o, open(f'{OUTD}/{name}.json', 'w'), default=float); return o
    rj = json.load(open(fr))
    X = np.load(f'{S9}/X/{s}__real__r00.npy').astype(np.float64); assert X.shape == (500, mf['N'], 2)
    labs = {k: v for k, v in lab.items() if v.max() > 0}
    for key in labs:
        for Mx in (50, 500):
            b_ = rj[f'M{Mx}'][key]
            o[f'{key}_M{Mx}'] = dict(f_inter=b_['f_inter'], I_intra=b_['I_intra'], I_inter=b_['I_inter'], ell=b_['ell_sh'], n_shell=b_['n_shell'], I=rj[f'M{Mx}']['I'])
        rg = rj['rigidity'].get(key); o[f'{key}_rig'] = (rg['rho_mod'], rg['rho_all']) if rg else None
        orr = rj['orientation'].get(key)
        if orr:
            o[f'{key}_or500'] = {k: orr.get(k) for k in ('B_prime', 'n_st', 'n_eff', 'A', 'I_b', 'I_b_intra', 'I_b_inter')}
    # orientation on the first 50 terminals
    or50 = {}
    for key in labs:
        if f'{key}_or500' in o:
            o50, p50 = L.orientation(X[:50], lab[key]); o[f'{key}_or50'] = o50; or50[key] = p50
    # one pass: group 500 (spectral classes c500 -> 2x2, Delta), group 50 (c50 -> Delta; orientation-50 parts -> A_or50)
    g500 = dict(idx=np.arange(500), parts={'spec': c500})
    g50 = dict(idx=np.arange(50), parts={'spec': c50, **{f'or_{k}': p for k, p in or50.items() if p.max() > 0}})
    r500, r50 = pass_stats(X, [g500, g50], labs)
    o['chk_I500'] = (r500['I'], rj['M500']['I']); o['chk_I50'] = (r50['I'], rj['M50']['I'])
    o['real_D500'] = dict(D_sep=r500['parts']['spec']['D_sep'], D_within=r500['parts']['spec']['D_within'], I=r500['I'],
                          I_identity=r500['parts']['spec']['I_identity'], k=r500['parts']['spec']['k'], n_eff=r500['parts']['spec']['n_eff'])
    o['real_D50'] = dict(D_sep=r50['parts']['spec']['D_sep'], D_within=r50['parts']['spec']['D_within'], I=r50['I'],
                         I_identity=r50['parts']['spec']['I_identity'], k=r50['parts']['spec']['k'], n_eff=r50['parts']['spec']['n_eff'])
    for key in labs:
        if f'{key}_or50' in o and o[f'{key}_or50']['n_st'] > 1:
            pp = r50['parts'][f'or_{key}']
            o[f'{key}_or50']['A'] = L.adjusted_share(pp['I_b'], rj['M50']['I'], o[f'{key}_or50']['n_st'], 50)
        if f'{key}_or500' not in o:
            continue
        I = r500['I']; sp = r500['parts']['spec']
        if c500.max() > 0:
            tot_in = r500['I_in_sum'][key]; tot_out = I - tot_in
            o[f'{key}_2x2r'] = dict(b_intra=sp['I_b_in'][key] / I, w_intra=(tot_in - sp['I_b_in'][key]) / I,
                                    b_inter=(sp['I_b'] - sp['I_b_in'][key]) / I, w_inter=(tot_out - (sp['I_b'] - sp['I_b_in'][key])) / I,
                                    f_intra=r500['f_intra'][key], A=L.adjusted_share(sp['I_b'], I, sp['k'], 500))
        part_or = np.asarray(rj['orientation'][key]['part'])
        o[f'{key}_amir'] = float(ami(c500, part_or)) if part_or.max() > 0 and c500.max() > 0 else None
    # nulls (M=50) from json, as typeB_module.py
    for m in NULLS:
        v = [json.load(open(f'{S9}/res/{s}__{m}__r{r:02d}.json')) if os.path.exists(f'{S9}/res/{s}__{m}__r{r:02d}.json') else None for r in range(5)]
        if any(x is None for x in v):
            continue
        o[f'null_{m}'] = {}
        for kk in labs:
            o[f'null_{m}'][kk] = dict(I_intra=float(np.mean([x['M50'][kk]['I_intra'] for x in v])), I_inter=float(np.mean([x['M50'][kk]['I_inter'] for x in v])),
                                      ell=float(np.nanmean([x['M50'][kk]['ell_sh'] for x in v])), I=float(np.mean([x['M50']['I'] for x in v])))
            ors = [x['orientation'].get(kk) for x in v]
            if all(ors):
                o[f'null_{m}'][kk].update(n_eff=float(np.mean([q['n_eff'] for q in ors])), A=float(np.nanmean([q.get('A', np.nan) for q in ors])))
        sp = [x.get('spectral') for x in v]
        if all(sp):
            o[f'null_{m}']['n_eff03'] = float(np.mean([q['n_eff']['0.03'] for q in sp]))
            for kk in ('pl', 'dc'):
                a_ = [q.get(f'AMI_{kk}') for q in sp]
                if all(x is not None for x in a_):
                    o[f'null_{m}'][f'AMI_{kk}'] = float(np.mean(a_))
        if m == 'deg':   # Delta_sep of the degree null realizations
            dl = []
            for r, x in enumerate(v):
                fx = f'{S9}/X/{s}__deg__r{r:02d}.npy'
                if not x.get('spectral') or not os.path.exists(fx):
                    dl.append(None); continue
                Xn = np.load(fx).astype(np.float64); p3 = np.asarray(x['spectral']['part03'])
                rr = pass_stats(Xn, [dict(idx=np.arange(Xn.shape[0]), parts={'spec': p3})], {})[0]
                dl.append(dict(r=r, D_sep=rr['parts']['spec']['D_sep'], D_within=rr['parts']['spec']['D_within'], I=rr['I'],
                               I_json=x['M50']['I'], k=rr['parts']['spec']['k'], n_eff=rr['parts']['spec']['n_eff'],
                               n_eff_json=x['spectral']['n_eff']['0.03']))
            o['deg_D'] = dl
    o['secs'] = round(time.time() - t0, 1)
    json.dump(o, open(f'{OUTD}/{name}.json', 'w'), default=float)
    return o


if __name__ == '__main__':
    for nm in sys.argv[1:]:
        if os.path.exists(f'{OUTD}/{nm}.json'):
            continue
        try:
            o = run(nm); print(time.strftime('%H:%M:%S'), nm, o.get('secs'), flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(time.strftime('%H:%M:%S'), nm, 'ERROR', ex, flush=True)
    print('MOD63_DONE', flush=True)
