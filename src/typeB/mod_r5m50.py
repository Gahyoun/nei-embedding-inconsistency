"""mod_r5m50.py NAME [NAME ...] -- module resolution of the REAL network per disjoint block of M=50 terminals (2026-11-17).
Same definitions and sources as NEI-typeB-census63-2026-11-14/scripts/mod63.py (s9_lib: pair_moments, pair_split, rigidity,
orientation, between_within, adjusted_share, dspec_matrix, classes), but every terminal-dependent quantity is computed INSIDE
each of the ten disjoint blocks b = 0..9 of the 500 census terminals (seeds 1000+50b .. 1049+50b, nei_s9/X real r00):
  pair moments of the block -> I, f_inter, I_intra, I_inter, ell_sh (shells >= 5 pairs of each kind; graph property)
  rigidity on the 50 terminals of the block -> rho_mod (median over modules >= 10 nodes), rho_all
  orientation states among the 50 terminals (reference = first terminal of the block) -> B', n_st, n_eff, A^or (1 < n_st < 50)
  spectral classes at eps = 0.03 from res_hess block b (the same 50 terminals, complete linkage WITHIN the block, as the null
  realizations of S9_SPEC) -> k, n_eff_spec, and AMI(orientation states, spectral classes) when both partitions are
  nontrivial (1 < n_st < 50 and 1 < k < 50; sklearn returns 1 when both are all-singletons, so that case is undefined).
Aggregation (mean over blocks 0..4 = R=5, the sampling of the null realizations; and over 0..9 = R=10) is done by the table
builder.  Env: NEI_P = Project-HONE folder (default: parent of the current directory); NEI_OUT = output folder.
"""
import os, sys, json, time
import numpy as np
P = os.path.realpath(os.environ.get('NEI_P', os.path.join(os.getcwd(), '..')))
S9 = os.path.join(P, 'nei_s9'); HA = os.path.join(P, 'NEI-trackA-2026-11-10', 'hess_pdim_nonroad')
os.environ.setdefault('NEI_ARCH', os.path.join(S9, 'arch'))
sys.path[:0] = [S9]
import s9_lib as L
from t3_common import load_real, stem_of, delta_of
import t3_common
from sklearn.metrics import adjusted_mutual_info_score as ami


def _mmread_tolerant(path):
    """scipy >= 1.11 rejects the single-'%' header ('%MatrixMarket ...') of 15 archived .mtx files that the older scipy of
    the census hosts accepted; read the same content with the header completed."""
    import io
    from scipy.io import mmread as _mm
    raw = open(path, 'rb').read()
    return _mm(path) if raw.startswith(b'%%MatrixMarket') else _mm(io.BytesIO(b'%' + raw if raw.startswith(b'%MatrixMarket') else raw))


t3_common.U.mmread = _mmread_tolerant
OUT = os.environ.get('NEI_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'))
os.makedirs(OUT, exist_ok=True)
man = {m['name']: m for m in json.load(open(os.path.join(HA, 'manifest63.json')))}
UNWEIGHTED = {'the_reduced_Chilean_power_grid_Seung-Woo_Son'}   # census input: the reduced Chilean grid is unweighted (s9_run.py)
MB, NB = 50, 10


def spec_block(hstem, b):
    z = np.load(os.path.join(HA, 'res_hess', f'{hstem}__b{b:02d}.npz'), allow_pickle=True)
    assert (z['terminals'] == np.arange(MB * b, MB * (b + 1))).all(), (hstem, b)
    lt = z['lam'][:, :64] / z['mean_pos'][:, None]
    return L.classes(L.dspec_matrix(lt), MB, (0.03,))[0.03]


def run(name):
    t0 = time.time(); mf = man[name]; s = stem_of(mf['path']); N = mf['N']
    o = dict(name=name, stem=s, N=N, M=MB, blocks=[])
    lab_pl = np.load(os.path.join(S9, 'part_plain', f'{s}.npz'))['lab']; lab = np.load(os.path.join(S9, 'part', f'{s}.npz'))['lab']
    o['B'] = int(lab_pl.max() + 1); o['Bd'] = int(lab.max() + 1)
    if lab.max() == 0:
        o['single_block'] = True; json.dump(o, open(os.path.join(OUT, name + '.json'), 'w')); return o
    G, w = load_real(os.path.join(S9, mf['path']))
    if s in UNWEIGHTED:
        w = None
    nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}; assert len(nodes) == N == lab.size, (len(nodes), N, lab.size)
    edges = np.asarray([(idx[a], idx[b]) for a, b in G.edges()], np.int64)
    Ln = np.asarray([G[a][b][w] for a, b in G.edges()], float) if w is not None else np.zeros(0)
    D = delta_of(N, edges, Ln); iu = L.iu_of(N); dl = np.round(D[iu], 9); del D
    X = np.load(os.path.join(S9, 'X', f'{s}__real__r00.npy')).astype(np.float64); assert X.shape == (NB * MB, N, 2), X.shape
    o['weighted'] = w is not None
    for b in range(NB):
        Xb = X[MB * b:MB * (b + 1)]
        mu, rr, ok = L.pair_moments(Xb); I = float(rr[ok].mean())
        ps = L.pair_split(rr, ok, lab, dl, iu); ps.pop('shells', None)
        rg = L.rigidity(Xb, lab)
        orr, part = L.orientation(Xb, lab)
        A = float('nan'); Ib = float('nan')
        if 1 < orr['n_st'] < MB:
            bw, _ = L.between_within(Xb, mu, ok, part, lab, iu); Ib = bw['I_b']; A = L.adjusted_share(Ib, I, orr['n_st'], MB)
        c = spec_block(mf['stem'], b); k = int(c.max() + 1)
        am = float(ami(c, part)) if (1 < orr['n_st'] < MB and 1 < k < MB) else float('nan')
        o['blocks'].append(dict(b=b, I=I, f_intra=ps['f_intra'], f_inter=ps['f_inter'], I_intra=ps['I_intra'], I_inter=ps['I_inter'],
                                ell_sh=ps['ell_sh'], n_shell=ps['n_shell'], rho_mod=rg['rho_mod'], rho_all=rg['rho_all'], n_mod=rg['n_mod'],
                                B_prime=orr['B_prime'], n_st=orr['n_st'], n_eff=orr['n_eff'], I_b=Ib, A=A, spec_k=k, spec_neff=L.n_eff_of(c), AMI=am))
        print(time.strftime('%H:%M:%S'), name, 'block', b, f'{time.time() - t0:.0f}s', flush=True)
    o['secs'] = round(time.time() - t0, 1)
    json.dump(o, open(os.path.join(OUT, name + '.json'), 'w'), default=float); return o


if __name__ == '__main__':
    for nm in sys.argv[1:]:
        if os.path.exists(os.path.join(OUT, nm + '.json')):
            continue
        try:
            o = run(nm); print(time.strftime('%H:%M:%S'), nm, 'DONE', o.get('secs'), flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(time.strftime('%H:%M:%S'), nm, 'ERROR', ex, flush=True)
    print('R5M50_DONE', flush=True)
