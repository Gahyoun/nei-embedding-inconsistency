"""s9_spec.py NAME PATH MODEL R -- spectra of the STORED census null terminals (2026-11-17, Vast V1).

The census (nei_s9/s9_run.py) computed the projected-Hessian spectra of the null terminals (S9_SPEC=1) only for N<=2000.
This script fills the networks with N>2000 without re-embedding:
  1. it executes s9_run.py's own source up to `D = delta_of(...)`, so the null graph r and its metric D are rebuilt by the
     archived code (null_census.make_null for gnm/deg, the archived chains for sbm/psbm; same graph_seed);
  2. it loads the stored float32 terminals X/<stem>__<model>__rNN.npy (M=50) and the stored result res/<tag>.json
     (orientation partitions);
  3. it runs the S9_SPEC block of s9_run.py verbatim (spectrum_soft[_torch], dspec_matrix, classes, between_within,
     adjusted_share, AMI against the stored orientation partition).
Nothing in res/ or spec/ is overwritten.  Output (OUT_DIR, default ./out):
  spec/<tag>.npz  (lam_low, mean_pos)   and   spectral/<tag>.json  ({'spectral': sp, 'N', 'M', 'secs', 'engine', 'host'}).
Env: S9_DIR (default ../../nei_s9), NEI_DEVICE=cuda:0 for the GPU spectrum, OUT_DIR.
"""
import io, os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
S9 = os.path.realpath(os.environ.get('S9_DIR') or os.path.join(HERE, '..', '..', 'nei_s9'))
OUT = os.path.realpath(os.environ.get('OUT_DIR') or os.path.join(HERE, 'out'))
os.chdir(S9)   # manifest paths are relative to nei_s9, as for s9_run.py
os.environ.setdefault('NEI_ARCH', os.path.join(S9, 'arch'))
sys.path.insert(0, S9)
import t3_common as T
from scipy.io import mmread as _mm


def _mmread(path):   # scipy >= 1.11 rejects the single-'%' header of some archived .mtx files
    raw = open(path, 'rb').read()
    return _mm(path) if raw.startswith(b'%%MatrixMarket') else _mm(io.BytesIO(b'%' + raw if raw.startswith(b'%MatrixMarket') else raw))


T.U.mmread = _mmread
name, path, model, r = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
assert model in ('gnm', 'deg', 'sbm', 'psbm')
src = open(os.path.join(S9, 's9_run.py'), encoding='utf-8').read()
head = src[src.index('import sys, os, json, time, random'):src.index("fx = os.path.join(ROOT, 'X', tag + '.npy')")]
guard = "if os.path.exists(fo):\n    sys.exit(0)\n"
assert head.count(guard) == 1; head = head.replace(guard, '')
os.environ.setdefault('S9_ROOT', S9)
sys.argv = ['s9_run.py', name, path, model, str(r)]
ns = {'__name__': 's9_run_head', '__file__': os.path.join(S9, 's9_run.py')}
exec(compile(head, os.path.join(S9, 's9_run.py'), 'exec'), ns)
tag, stem, D, Nn, N, ROOT, dev = ns['tag'], ns['stem'], ns['D'], ns['Nn'], ns['N'], ns['ROOT'], ns['dev']
L, labels_for, graph_seed = ns['L'], ns['labels_for'], ns['graph_seed']
fo = os.path.join(OUT, 'spectral', tag + '.json')
if os.path.exists(fo):
    sys.exit(0)
for d in ('spec', 'spectral'):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)
t0 = time.time()
M = 50
Xs = np.load(os.path.join(ROOT, 'X', tag + '.npy')).astype(np.float64); assert Xs.shape == (M, Nn, 2), Xs.shape
res = json.load(open(os.path.join(ROOT, 'res', tag + '.json'))); assert res['N'] == Nn and res['M'] == M
orient = res['orientation']
labs = labels_for(stem, N, Nn, seed=graph_seed(stem, model, r))
iu = L.iu_of(Nn)
mu, rr, ok = L.pair_moments(Xs)
assert abs(float(rr[ok].mean()) - res['M50']['I']) <= 1e-6 * max(1.0, abs(res['M50']['I'])), 'terminals do not reproduce the stored I'
# ---- verbatim S9_SPEC block of s9_run.py
ls, mp = [], []
for m in range(M):
    lam, mpos = L.spectrum_soft_torch(Xs[m], D, device=dev) if dev else L.spectrum_soft(Xs[m], D)
    ls.append(lam); mp.append(mpos)
ls = np.asarray(ls); mp = np.asarray(mp); lt = ls / mp[:, None]
np.savez_compressed(os.path.join(OUT, 'spec', tag + '.npz'), lam_low=ls, mean_pos=mp)
dv = L.dspec_matrix(lt); cl = L.classes(dv, M)
sp = dict(Delta_spec=float(dv.mean()), n_c={str(e): int(p.max() + 1) for e, p in cl.items()},
          n_eff={str(e): L.n_eff_of(p) for e, p in cl.items()})
p3 = cl[0.03]
if p3.max() > 0:
    for key, lab in labs.items():
        bw, _ = L.between_within(Xs, mu, ok, p3, lab, iu)
        sp[f'bw_{key}'] = bw; sp[f'A_{key}'] = L.adjusted_share(bw['I_b'], res['M50']['I'], bw['k'], M)
        if key in orient:
            from sklearn.metrics import adjusted_mutual_info_score as ami
            sp[f'AMI_{key}'] = float(ami(p3, np.asarray(orient[key]['part'])))
sp['part03'] = p3.tolist()
# ----
out = dict(network=name, stem=stem, model=model, r=r, N=Nn, M=M, spectral=sp, engine=dev or 'cpu', host=os.uname().nodename,
           secs=round(time.time() - t0, 1))
tmp = fo + '.tmp'; json.dump(out, open(tmp, 'w')); os.replace(tmp, fo)
print(f"{time.strftime('%H:%M:%S')} {tag} N={Nn} n_eff(0.03)={sp['n_eff']['0.03']:.3g} {out['secs']:.0f}s", flush=True)
