"""audit2.py -- review table recomputed with the 55 guarded reruns substituted (all 3421 rank-3 cells then have M=120),
plus a guard-vs-original control on 12 complete cells."""
import os, sys, json, numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'NEI-typeC-p1p5-review-2026-11-27')
if __name__ == '__main__':
    r = json.load(open(f'{R0}/survey_rank.json')); p = {**json.load(open(f'{R0}/survey_p2.json')), **json.load(open(f'{R0}/restarts_p2p5.json'))['survey']}
    new = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rerun55.json')))
    for k, v in new.items(): p[k] = {**p[k], **{a: v[a] for a in ('M', 'F_min', 'share_gs', 'nei_terminal')}}
    cells = [k for k in r if r[k]['rank'] == 3]; print('rank-3 cells', len(cells), 'all M=120:', all(p[k]['M'] == 120 for k in cells))
    n, kk = np.array([list(map(int, t.split(','))) for t in cells]).T
    def q(n, k):
        i, j = np.triu_indices(n, 1); d = np.minimum(j-i, i+1+np.abs(j-k)); return (d*d).sum()
    Q = np.array([q(a, b) for a, b in zip(n, kk)]); f = np.array([r[t]['F_global'] for t in cells])
    g = np.array([p[t]['F_min'] for t in cells]) - f; h = np.array([p[t]['share_gs'] for t in cells]); I = np.array([p[t]['nei_terminal'] for t in cells])
    print('relative gap median, max (%)', np.median(100*g/f), np.max(100*g/f))
    tab = {}
    for y, lab in ((h, 'hit'), (I, 'NEI'), (np.where(I < 1e-12, 0, I), 'NEI_tied')):
        tab[lab] = [round(float(spearmanr(v, y).statistic), 4) for v in (g, g/Q, g/f)]
        print(lab, tab[lab])
    out = dict(n_cells=len(cells), table=tab)
    if '--control' in sys.argv:
        sys.path.insert(0, R0); os.chdir(R0)
        from multiprocessing import Pool
        import restarts_p2p5 as RR
        from rerun55 import cell
        rng = np.random.default_rng(0); comp = [k for k in cells if p[k]['M'] == 120 and int(k.split(',')[0]) in (75, 85, 97) and k not in new]
        pick = list(rng.choice(comp, 12, replace=False)); ctl = {}
        with Pool(3) as pool:
            for k in pick:
                a, b = map(int, k.split(',')); c = cell(RR.Dmat(a, b), pool)
                ctl[k] = dict(dF=c['F_min'] - p[k]['F_min'], share_new=c['share_gs'], share_old=p[k]['share_gs'], nei_new=c['nei_terminal'], nei_old=p[k]['nei_terminal'], M=c['M'])
                print(k, {x: (float('%.3g' % y) if isinstance(y, float) else y) for x, y in ctl[k].items()}, flush=True)
        out['control'] = ctl
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'audit2.json'), 'w'), indent=1)
