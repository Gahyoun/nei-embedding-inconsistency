"""clu_gen.py [R] [NPROC] -- generate the clustering-matched nulls for the 63 non-road networks of manifest63.json
(2026-11-14). Output: OUT/graphs/<stem>__clu__rNN.npz (existing files are never overwritten), OUT/log/gen_<stem>.log,
OUT/clu_gen_rows.csv (one row per realization) and OUT/clu_gen_summary.csv (per network). Tasks run largest E first
(load balance), one numba thread per process. A realization that exceeds clu_null.WALL seconds is saved with
timed_out=True, reached=False and leaves OUT/graphs/<stem>.TIMEOUT, after which the remaining realizations of that
network are not started (task item 5)."""
import os, sys, json, time, traceback
for v in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import clu_null as CN

OUT = os.environ.get('CLU_OUT') or os.path.join(CN.HONE, 'NEI-clunull-2026-11-14')
GD = os.path.join(OUT, 'graphs'); LD = os.path.join(OUT, 'log')


def task(t):
    stem, r = t
    fo = os.path.join(GD, f'{stem}__clu__r{r:02d}.npz')
    if os.path.exists(fo):
        return dict(stem=stem, r=r, status='exists')
    if os.path.exists(os.path.join(GD, f'{stem}.TIMEOUT')):
        return dict(stem=stem, r=r, status='skipped_after_timeout')
    lf = open(os.path.join(LD, f'gen_{stem}.log'), 'a')
    lg = lambda s: (lf.write(f'{time.strftime("%H:%M:%S")} r{r:02d} {s}\n'), lf.flush())
    try:
        t0 = time.time(); cg = CN.census_graph(stem); tl = time.time() - t0
        fo, m = CN.generate(stem, r, GD, log=None, cg=cg)
        lg(f"N={m['N']} E={m['E']} C {m['C_null']:.6g}/{m['C_real']:.6g} T {m['T_null']}/{m['T_real']} relC={m['relC']:.4g} "
           f"relT={m['relT']:.4g} reached={m['reached']} hit@{m['props_to_hit_per_E']:.1f}E secs={m['secs']:.1f} load={tl:.1f}")
        if m['timed_out']:
            open(os.path.join(GD, f'{stem}.TIMEOUT'), 'w').write(f'r{r:02d} exceeded {CN.WALL} s\n')
        m.pop('phase_stats', None); m.pop('params', None); m['status'] = 'ok'; m['load_secs'] = tl
        return m
    except Exception:
        lg('FAIL ' + traceback.format_exc().replace('\n', ' | '))
        return dict(stem=stem, r=r, status='fail', error=traceback.format_exc()[-500:])
    finally:
        lf.close()


def rows_from_npz():
    rows = []
    for f in sorted(os.listdir(GD)):
        if f.endswith('.npz') and '__clu__r' in f and '.tmp' not in f:
            m = json.loads(str(np.load(os.path.join(GD, f))['meta']))
            m.pop('phase_stats', None); m.update(m.pop('params', {}))
            rows.append(m)
    return rows


def summarize():
    import pandas as pd
    man = json.load(open(CN.MANIFEST)); df = pd.DataFrame(rows_from_npz())
    df.sort_values(['N', 'stem', 'r']).to_csv(os.path.join(OUT, 'clu_gen_rows.csv'), index=False)
    S = []
    for x in sorted(man, key=lambda x: x['N']):
        d = df[df.stem == x['stem']] if len(df) else df
        row = dict(network=x['name'], stem=x['stem'], N=x['N'], E=x['E'], R_done=len(d))
        if len(d):
            row.update(C_real=d.C_real.iloc[0], T_real=int(d.T_real.iloc[0]), T_small=bool(d.T_small.iloc[0]),
                       tolC=d.tolC.iloc[0], tolT=d.tolT.iloc[0], n_reached=int(d.reached.sum()), n_timed_out=int(d.timed_out.sum()),
                       relC_median=d.relC.median(), relC_max=d.relC.max(), relT_median=d.relT.median(), relT_max=d.relT.max(),
                       C_null_mean=d.C_null.mean(), T_null_mean=d.T_null.mean(), trans_real=d.trans_real.iloc[0],
                       trans_null_mean=d.trans_null.mean(), props_to_hit_per_E_median=d.props_to_hit_per_E.median(),
                       acc_burn_median=d.acc_burn.median(), acc_anneal_median=d.acc_anneal.median(), acc_eq_median=d.acc_eq.median(),
                       jaccard_real_median=d.jaccard_real.median(), jaccard_real_max=d.jaccard_real.max(),
                       secs_median=d.secs.median(), secs_max=d.secs.max(), secs_total=d.secs.sum(), beta_scale=d.beta_scale.iloc[0],
                       maxf_values='/'.join(str(int(v)) for v in sorted(d.maxf.unique())),
                       n_regen=int(d['regen'].fillna(False).astype(bool).sum()) if 'regen' in d else 0,
                       flag=('' if d.reached.all() and len(d) == 10 else
                             ('TIMEOUT' if d.timed_out.any() else ('NOT_REACHED' if (~d.reached).any() else 'INCOMPLETE'))))
            if os.path.exists(os.path.join(GD, f"{x['stem']}.UNREACHABLE")):
                row['flag'] = 'UNREACHABLE'
        else:
            row['flag'] = 'MISSING'
        S.append(row)
    pd.DataFrame(S).to_csv(os.path.join(OUT, 'clu_gen_summary.csv'), index=False)
    return pd.DataFrame(S)


if __name__ == '__main__':
    from multiprocessing import Pool
    os.makedirs(GD, exist_ok=True); os.makedirs(LD, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == 'summary':
        print(summarize().to_string()); sys.exit(0)
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 10; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    man = json.load(open(CN.MANIFEST))
    T = [(x['stem'], r) for x in sorted(man, key=lambda x: -x['E']) for r in range(R)]
    t0 = time.time(); n = 0
    with Pool(NP, maxtasksperchild=20) as P:
        for m in P.imap_unordered(task, T):
            n += 1
            print(time.strftime('%H:%M:%S'), n, len(T), m.get('stem'), m.get('r'), m.get('status'), m.get('reached'),
                  round(m.get('secs', 0), 1), flush=True)
    summarize(); print('all done', round(time.time() - t0), 's')
