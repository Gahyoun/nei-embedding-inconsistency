"""clu_regen.py [NPROC] -- re-generate the realizations whose 500E run did not reach the window (2026-11-14).
Same seed (graph_seed(stem,'clu',r)), same chain and energy; only the annealing budget is escalated,
MAXF in TIERS = 5000E, 50000E (the geometric beta schedule is stretched over the larger budget), each attempt
a fresh chain from the real graph with wall cap clu_null.WALL; the first attempt that reaches the window is kept.
Escalation of a realization stops at a timed-out attempt. If the first realization processed for a network reaches
at no tier, the network is marked UNREACHABLE and its other realizations are not retried.
reached=True files are never touched. A replaced reached=False file is moved (not deleted) to graphs_v1_notreached/.
The kept npz meta has maxf, regen=True and the list of attempts."""
import os, sys, json, time, traceback
for v in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import clu_null as CN
OUT = os.path.join(CN.HONE, 'NEI-clunull-2026-11-14'); GD = os.path.join(OUT, 'graphs'); V1 = os.path.join(OUT, 'graphs_v1_notreached')
LD = os.path.join(OUT, "log"); TIERS = (5000, 50000)


def targets():
    T = []
    for f in sorted(os.listdir(GD)):
        if f.endswith('.npz') and '__clu__r' in f and '.tmp' not in f:
            Z = np.load(os.path.join(GD, f))
            if not bool(Z['reached']):
                stem, r = f[:-4].split('__clu__r'); T.append((stem, int(r)))
    return T


def run_stem(args):
    stem, rs = args
    cg = CN.census_graph(stem); out = []; unreachable = False
    lf = open(os.path.join(LD, f'regen_{stem}.log'), 'a')
    for r in rs:
        if unreachable:
            out.append(dict(stem=stem, r=r, status='skipped_unreachable')); continue
        att = []; tmpd = os.path.join(OUT, 'tmp_regen'); os.makedirs(tmpd, exist_ok=True)
        for mf in TIERS:
            fo, m = CN.generate(stem, r, tmpd, cg=cg, maxf=mf)
            att.append(dict(maxf=mf, reached=m['reached'], relC=m['relC'], relT=m['relT'], secs=m['secs'], timed_out=m['timed_out']))
            lf.write(f"{time.strftime('%H:%M:%S')} r{r:02d} maxf={mf} reached={m['reached']} relC={m['relC']:.4g} relT={m['relT']:.4g} "
                     f"secs={m['secs']:.0f} timed_out={m['timed_out']}\n"); lf.flush()
            if m['reached'] or m['timed_out']:
                break
        dst = os.path.join(GD, f'{stem}__clu__r{r:02d}.npz')
        if m['reached']:
            Zd = np.load(dst); assert not bool(Zd['reached'])
            os.makedirs(V1, exist_ok=True); os.replace(dst, os.path.join(V1, os.path.basename(dst)))
            fo, m = CN.generate(stem, r, GD, cg=cg, maxf=att[-1]['maxf'], extra_meta=dict(regen=True, attempts=att))
            out.append(dict(stem=stem, r=r, status='regenerated', maxf=att[-1]['maxf'], reached=m['reached'], relC=m['relC'], relT=m['relT']))
        else:
            # keep the 500E file; record the attempts next to it
            json.dump(att, open(os.path.join(LD, f'regen_attempts_{stem}__r{r:02d}.json'), 'w'), default=float)
            out.append(dict(stem=stem, r=r, status='not_reached', attempts=att))
            if r == rs[0]:
                unreachable = True
                open(os.path.join(GD, f'{stem}.UNREACHABLE'), 'w').write(json.dumps(att, default=float))
    lf.close()
    return out


if __name__ == '__main__':
    from multiprocessing import Pool
    NP = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    only = set(sys.argv[2:])
    T = targets(); by = {}
    for s, r in T:
        if not only or s in only:
            by.setdefault(s, []).append(r)
    print('targets', {s: v for s, v in by.items()}, flush=True)
    with Pool(NP) as P:
        for res in P.imap_unordered(run_stem, sorted(by.items(), key=lambda x: len(x[1]))):
            for x in res:
                print(time.strftime('%H:%M:%S'), json.dumps(x, default=float), flush=True)
    print('regen done', flush=True)
