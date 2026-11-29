"""clu_embed.py -- census-protocol embedding of one clustering-matched null graph (2026-11-14).

  python clu_embed.py STEM R [--device cpu|cuda:0] [--M 50] [--force]
      reads  OUT/graphs/<STEM>__clu__rNN.npz, writes OUT/res/<STEM>__clu__rNN.json (never overwrites an existing json)
  python clu_embed.py --deg STEM R [--device ...] [--out FILE]
      verification mode: regenerates census deg null r exactly as nei_s9/s9_run.py does (t3_common.load_real + UNWEIGHTED,
      null_census.make_null with fastswitch, same graph_seed) and embeds it with the same code path.

Protocol (census = nei_s9/s9_lib.embed, reused, not copied): Delta = shortest-path distances on the null graph with its
re-assigned edge lengths (t3_common.delta_of; hop counts if unweighted); p = 2; M = 50 terminals with seeds 1000..1049
(deg-null terminal-seed convention, seed0 = 1000); each terminal = SMACOF (<=500 it, eps 1e-10, random init from the
seed; nei_gpu StressCPU + archived sklearn smacof on CPU, StressGPU + its port on CUDA; fp64) followed by L-BFGS-B
(maxiter 1e5, ftol 1e-18, gtol 1e-12) on f = F = sum_{i<j}(d_ij - Delta_ij)^2 / 2 with gradient grad F / 2 (archived
convention). I = mean over pairs (mu_ij > 0) of var_ij / mu_ij^2 (variance divisor M), S = variance of the same ratio
(s9_lib.pair_moments).
"""
import os, sys, json, time, argparse, hashlib, socket
# BLAS threads = 1 by default: with 3 threads the census deg-null check on Chilean (with tap) r00 moved 6/50 terminals
# to other minima (I rel. diff 2.8e-5); with 1 thread all 50 F and I agree exactly (I rel. diff 0). Override with
# CLU_BLAS_THREADS only if bit-level agreement with the census is not needed.
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = os.environ.get('CLU_BLAS_THREADS', '1')
import numpy as np
HONE = os.environ.get('HONE', 'data')
S9 = os.path.join(HONE, 'nei_s9'); OUT = os.environ.get('CLU_OUT') or os.path.join(HONE, 'NEI-clunull-2026-11-14')
os.environ.setdefault('NEI_ARCH', os.path.join(S9, 'arch'))
if S9 not in sys.path:
    sys.path.insert(0, S9)


def embed_delta(D, M, device):
    import s9_lib as L
    Xs, F, cap = L.embed(D, M, device=device, seed0=1000, p=2)
    mu, r, ok = L.pair_moments(Xs)
    return float(r[ok].mean()), float(r[ok].var()), int(ok.sum()), F, cap


def deg_delta(stem, r):
    import json as _j
    from t3_common import load_real, delta_of
    import null_census as NC, fastswitch
    man = {x['stem']: x for x in _j.load(open(os.path.join(HONE, 'NEI-trackA-2026-11-10', 'hess_pdim_nonroad', 'manifest63.json')))}
    p = os.path.join(S9, man[stem]['path'])
    G, w = load_real(p)
    if stem in {'the_reduced_Chilean_power_grid_Seung-Woo_Son'}:
        w = None
    fastswitch.install()
    edges, Ln, m_ = NC.make_null(G, w, 'deg', r, stem)
    return delta_of(m_['N'], np.asarray(edges, np.int64), np.asarray(Ln, float)), int(len(edges))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stem'); ap.add_argument('r', type=int)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--M', type=int, default=50)
    ap.add_argument('--deg', action='store_true'); ap.add_argument('--out'); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    dev = None if a.device == 'cpu' else a.device
    t0 = time.time()
    from t3_common import delta_of
    if a.deg:
        D, E = deg_delta(a.stem, a.r); info = dict(model='deg')
        fo = a.out or os.path.join(OUT, 'log', f'verify_{a.stem}__deg__r{a.r:02d}.json')
    else:
        fg = os.path.join(OUT, 'graphs', f'{a.stem}__clu__r{a.r:02d}.npz')
        fo = a.out or os.path.join(OUT, 'res', f'{a.stem}__clu__r{a.r:02d}.json')
        if os.path.exists(fo):
            print('exists', fo); sys.exit(0)
        Z = np.load(fg)
        if not bool(Z['reached']) and not a.force:
            raise SystemExit(f'{fg}: target window not reached (use --force to embed anyway)')
        edges = Z['edges'].astype(np.int64); L_ = Z['lengths'].astype(float); N = int(Z['N']); E = len(edges)
        D = delta_of(N, edges, L_)
        info = dict(model='clu', graph_file=os.path.basename(fg), graph_sha256=hashlib.sha256(open(fg, 'rb').read()).hexdigest(),
                    C_null=float(Z['C_null']), T_null=int(Z['T_null']), C_real=float(Z['C_real']), T_real=int(Z['T_real']),
                    reached=bool(Z['reached']), weighted=bool(L_.size))
    t_g = time.time() - t0
    I, S, npair, F, cap = embed_delta(D, a.M, dev)
    out = dict(stem=a.stem, r=a.r, N=int(D.shape[0]), E=E, p=2, M=a.M, seed0=1000, I=I, S=S, n_pair=npair, F=F.tolist(),
               frac_smacof_cap=cap, engine=a.device, host=socket.gethostname(), secs_graph=round(t_g, 1),
               secs=round(time.time() - t0, 1), protocol='s9_lib.embed (SMACOF<=500,1e-10 -> L-BFGS-B 1e5/1e-18/1e-12, f=F, g=gradF/2)', **info)
    tmp = fo + '.tmp'; json.dump(out, open(tmp, 'w')); os.replace(tmp, fo)
    print(f"{a.stem} {info['model']} r{a.r:02d} I={I:.10g} S={S:.6g} secs={out['secs']}")
