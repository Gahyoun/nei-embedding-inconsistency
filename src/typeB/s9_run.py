"""s9_run.py NAME PATH MODEL R -- one task of the module-resolution census (2026-11-01).

MODEL real : the empirical graph with its own edge lengths, M=500 terminals with the census seeds 1000..1499 (batch 0);
             the pair split is reported for the first 50, for all 500 (type B), and as the mean over ten disjoint blocks of 50 (B10, Table S9).
MODEL real50 : the same graph and seeds as real but only the first M=50 terminals (seeds 1000..1049), for Table S9;
             a later 'real' task reuses these 50 terminals and embeds seeds 1050..1499.
MODEL realc : chunk r of the real task, CH=25 terminals with seeds 1000+25r .. 1000+25r+24 (2026-11-07, for the large
             retweet graphs); a later 'real' task assembles chunks 0..19 into its M=500 terminals instead of embedding them.
MODEL gnm, deg : census null graph r (null_census.make_null, same graph_seed), M=50.
MODEL sbm  : microcanonical DC-SBM null r, the connected switch chain of t3_sample.py (degree-corrected partition).
MODEL psbm : microcanonical plain SBM null r, the chain of t3_sample_plain.py (plain partition).
The two chains are executed from the archived sampler sources (text slice from 'rng = random.Random(seed)' to
'edges = np.asarray(edges_l'), so realization r is the same graph as in Table S8.
Labels: the REAL partitions part/<stem>.npz (dc) and part_plain/<stem>.npz (pl), as in dec_lib.labels_for.
Env: NEI_DEVICE=cuda:0 for the GPU evaluator; S9_SPEC=1 computes the projected-Hessian spectra of the null terminals.
Output: res/<stem>__<model>__rNN.json, X/<stem>__<model>__rNN.npy (float32 terminals), spec/... .npz (null spectra)
"""
import sys, os, json, time, random
import numpy as np
import networkx as nx
from t3_common import HERE, load_real, stem_of, graph_seed, lengths_rule, delta_of
from dec_lib import labels_for
import s9_lib as L

name, path, model, r = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
ROOT = os.environ.get('S9_ROOT', HERE)
CK = None   # null-model chunk 'sbm.c2of5' = terminals 10*2..10*2+9 of the M=50 null task (2026-11-08); same graph (graph_seed), same seeds
if '.c' in model:
    model, ck = model.split('.c'); CK = tuple(map(int, ck.split('of')))
stem = stem_of(path); tag0 = f'{stem}__{model}__r{r:02d}'; tag = tag0 + (f'__c{CK[0]}of{CK[1]}' if CK else '')
for d in ('res', 'X', 'spec'):
    os.makedirs(os.path.join(ROOT, d), exist_ok=True)
fo = os.path.join(ROOT, 'res', tag + '.json')
if os.path.exists(fo):
    sys.exit(0)
t0 = time.time(); dev = os.environ.get('NEI_DEVICE') or None
log = lambda s: print(f'{time.strftime("%H:%M:%S")} {tag} {s}', flush=True)
UNWEIGHTED = {'the_reduced_Chilean_power_grid_Seung-Woo_Son'}   # census input: 'the reduced Chilean power grid (Seung-Woo Son) unweighted'
G, w = load_real(path)
if stem in UNWEIGHTED:
    w = None
N, E = G.number_of_nodes(), G.number_of_edges()
nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}
meta = dict(sampler=model)


def chain(src_file, part_dir, model_key):
    """Run the archived chain verbatim and return the edge array."""
    src = open(os.path.join(HERE, src_file), encoding='utf-8').read()
    body = src[src.index('rng = random.Random(seed)'):src.index('edges = np.asarray(edges_l')]
    Z = np.load(os.path.join(HERE, part_dir, f'{stem}.npz')); lab = Z['lab']
    assert lab.size == N
    seed = graph_seed(stem, model_key, r); np.random.seed(seed)
    H = nx.Graph(); H.add_nodes_from(range(N)); H.add_edges_from((idx[a], idx[b]) for a, b in G.edges())
    edges_l = [tuple(sorted(e)) for e in H.edges()]
    members = [np.where(lab == b)[0].tolist() for b in range(int(lab.max()) + 1)]
    ns = dict(np=np, nx=nx, random=random, G=G, H=H, edges_l=edges_l, lab=lab, idx=idx, E=E, N=N, seed=seed, members=members)
    exec(body, ns)
    el = ns['edges_l']; assert nx.is_connected(ns['H']) and len(set(el)) == E
    meta.update(seed=seed, attempts=ns['att'], accepted=ns['acc'], accept_per_edge=ns['acc'] / E)
    return np.asarray(el, dtype=np.int64), seed



BIG_N = 7000   # embeddings at or above this N take a one-at-a-time GPU lock (two N~1e4 runs plus a third do not fit in 10 GB)


def gpu_embed(D, M, seed0=1000):
    """L.embed; on the GPU, N >= BIG_N runs hold an exclusive lock so at most one large embedding shares the card with
    smaller ones; on CUDA OOM wait and retry. The embedding itself is unchanged."""
    if not dev:
        return L.embed(D, M, device=dev, seed0=seed0, log=log)
    import fcntl
    lk = open(os.environ.get('S9_GPU_LOCK') or os.path.join(ROOT, 'gpu_big.lock'), 'a')   # per-GPU lock on multi-GPU hosts (2026-11-06)
    if D.shape[0] >= BIG_N:
        t_l = time.time(); fcntl.flock(lk, fcntl.LOCK_EX)
        meta['gpu_lock_wait_s'] = round(time.time() - t_l, 1); log(f"big-N gpu lock after {meta['gpu_lock_wait_s']} s")
    try:
        for attempt in range(240):
            try:
                return L.embed(D, M, device=dev, seed0=seed0, log=log)
            except Exception as e:
                if 'out of memory' not in str(e).lower():
                    raise
                import nei_gpu as GP, torch; GP._G.clear(); torch.cuda.empty_cache()
                log(f'GPU out of memory, retry {attempt + 1} in 120 s'); time.sleep(120)
        raise SystemExit('GPU memory not available after 8 h')
    finally:
        if D.shape[0] >= BIG_N:
            fcntl.flock(lk, fcntl.LOCK_UN)
        lk.close()


CH, NCH = 25, 20   # realc chunk size and count (NCH * CH = 500)
if model in ('real', 'real50', 'realc'):
    edges = np.asarray([(idx[a], idx[b]) for a, b in G.edges()], np.int64)
    Ln = np.asarray([G[a][b][w] for a, b in G.edges()], float) if w is not None else np.zeros(0); Nn = N
    M = {'real': 500, 'real50': 50, 'realc': CH}[model]
elif model in ('gnm', 'deg'):
    import null_census as NC
    import fastswitch; fastswitch.install(); meta.update(null_chain='fastswitch (exact: same graph per seed, trace off)')
    edges, Ln, m_ = NC.make_null(G, w, model, r, stem); Nn = m_['N']; meta.update(N=Nn); M = 50
    edges = np.asarray(edges, np.int64)
elif model == 'sbm':
    edges, sd = chain('t3_sample.py', 'part', 'sbm'); Ln = lengths_rule(G, w, len(edges), sd); Nn = N; M = 50
elif model == 'psbm':
    edges, sd = chain('t3_sample_plain.py', 'part_plain', 'psbm'); Ln = lengths_rule(G, w, len(edges), sd); Nn = N; M = 50
else:
    raise SystemExit(f'unknown model {model}')

D = delta_of(Nn, edges, Ln)
log(f'N={Nn} E={len(edges)} M={M} graph {time.time() - t0:.1f}s')
fx = os.path.join(ROOT, 'X', tag + '.npy')
if CK:   # one null chunk: embed, save terminals + F, stop (pair statistics come with the plain task, which assembles)
    assert model not in ('real', 'real50', 'realc') and M % CK[1] == 0
    mc = M // CK[1]; s0 = 1000 + mc * CK[0]
    Xc, Fc, capc = gpu_embed(D, mc, seed0=s0)
    np.save(fx, Xc.astype(np.float32))
    oc = dict(network=name, stem=stem, model=model, r=r, chunk=CK, N=Nn, E=int(len(edges)), M=mc, seed0=s0, F=Fc.tolist(),
              frac_smacof_cap=capc, meta=meta, engine=dev or 'cpu', host=os.uname().nodename, secs=round(time.time() - t0, 1))
    tmp = fo + '.tmp'; json.dump(oc, open(tmp, 'w')); os.replace(tmp, fo)
    log(f'null chunk seeds {s0}..{s0 + mc - 1} done {oc["secs"]:.0f}s'); sys.exit(0)
import glob
nck = sorted(glob.glob(os.path.join(ROOT, 'res', tag0 + '__c*of*.json')))
if nck and not os.path.exists(fx):   # wait (up to 4 h) for the other chunks, then assemble
    K = int(nck[0].rsplit('of', 1)[1][:-5])
    nx_ = [os.path.join(ROOT, 'X', f'{tag0}__c{c}of{K}.npy') for c in range(K)]
    nj_ = [os.path.join(ROOT, 'res', f'{tag0}__c{c}of{K}.json') for c in range(K)]
    for _ in range(240):
        if all(map(os.path.exists, nx_ + nj_)): break
        time.sleep(60)
    else:
        raise SystemExit(f'null chunks incomplete: {sum(map(os.path.exists, nj_))}/{K}')
    js = [json.load(open(f)) for f in nj_]; assert [j['seed0'] for j in js] == [1000 + (M // K) * c for c in range(K)]
    Xs = np.concatenate([np.load(f) for f in nx_]).astype(np.float64); assert Xs.shape == (M, Nn, 2)
    np.save(fx, Xs.astype(np.float32))
    meta['assembled_from_null_chunks'] = f'{K} chunks of {M // K} (hosts: {sorted({j["host"] for j in js})})'
    Fa = np.concatenate([j['F'] for j in js]); capa = float(np.mean([j['frac_smacof_cap'] for j in js])); log('assembled from null chunks')
if model == 'realc':   # one chunk: embed, save terminals + F, stop (pair statistics come with the assembling 'real' task)
    Xc, Fc, capc = gpu_embed(D, CH, seed0=1000 + CH * r)
    np.save(fx, Xc.astype(np.float32))
    oc = dict(network=name, stem=stem, model=model, r=r, N=Nn, E=int(len(edges)), M=CH, seed0=1000 + CH * r, F=Fc.tolist(),
              frac_smacof_cap=capc, meta=meta, engine=dev or 'cpu', host=os.uname().nodename, secs=round(time.time() - t0, 1))
    tmp = fo + '.tmp'; json.dump(oc, open(tmp, 'w')); os.replace(tmp, fo)
    log(f'chunk seeds {1000 + CH * r}..{1000 + CH * r + CH - 1} done {oc["secs"]:.0f}s'); sys.exit(0)
chx = [os.path.join(ROOT, 'X', f'{stem}__realc__r{c:02d}.npy') for c in range(NCH)]
chj = [os.path.join(ROOT, 'res', f'{stem}__realc__r{c:02d}.json') for c in range(NCH)]
if model == 'real' and any(map(os.path.exists, chj)) and not all(map(os.path.exists, chx + chj)):
    raise SystemExit(f'realc chunks incomplete: {sum(map(os.path.exists, chj))}/{NCH}')
if model == 'real' and all(map(os.path.exists, chx + chj)) and not os.path.exists(fx):
    js = [json.load(open(f)) for f in chj]; assert [j['seed0'] for j in js] == [1000 + CH * c for c in range(NCH)]
    Xs = np.concatenate([np.load(f) for f in chx]).astype(np.float64); assert Xs.shape == (M, Nn, 2)
    F = np.concatenate([j['F'] for j in js]); capf = float(np.mean([j['frac_smacof_cap'] for j in js]))
    meta['assembled_from_realc'] = f'{NCH} chunks of {CH} (hosts: {sorted({j["host"] for j in js})})'; log('assembled from realc chunks')
elif os.path.exists(fx) and np.load(fx, mmap_mode='r').shape == (M, Nn, 2):
    Xs = np.load(fx).astype(np.float64); F = np.full(M, np.nan); capf = float('nan'); meta['resumed_from_saved_X'] = True   # float32 terminals
    log('resumed from saved terminals')
elif model == 'real' and os.path.exists(os.path.join(ROOT, 'X', f'{stem}__real50__r{r:02d}.npy')) and \
        np.load(os.path.join(ROOT, 'X', f'{stem}__real50__r{r:02d}.npy'), mmap_mode='r').shape == (50, Nn, 2):
    X50 = np.load(os.path.join(ROOT, 'X', f'{stem}__real50__r{r:02d}.npy')).astype(np.float64)
    Xr, Fr, capr = gpu_embed(D, M - 50, seed0=1050)
    Xs = np.concatenate([X50, Xr]); F = np.concatenate([np.full(50, np.nan), Fr]); capf = capr * (M - 50) / M
    meta['reused_real50_terminals'] = 'first 50 terminals from the real50 task (float32)'; log('reused 50 terminals from real50')
else:
    Xs, F, capf = gpu_embed(D, M)
if 'assembled_from_null_chunks' in meta:
    F, capf = Fa, capa; meta.pop('resumed_from_saved_X', None)
if not meta.get('resumed_from_saved_X'):
    np.save(os.path.join(ROOT, 'X', tag + '.npy'), Xs.astype(np.float32))
t_emb = time.time() - t0
labs = labels_for(stem, N, Nn, seed=graph_seed(stem, model, r))
iu = L.iu_of(Nn); dl = np.round(D[iu], 9)
out = dict(network=name, stem=stem, model=model, r=r, N=Nn, E=int(len(edges)), N_real=N, E_real=E, weighted=w is not None, M=M,
           frac_smacof_cap=capf, F=F.tolist(), meta=meta, engine=dev or 'cpu', host=os.uname().nodename)
for Mx in ((50, 500) if M == 500 else (50,)):
    mu, rr, ok = L.pair_moments(Xs[:Mx])
    blk = dict(I=float(rr[ok].mean()), S=float(rr[ok].var()), n_pair=int(ok.sum()))
    for key, lab in labs.items():
        blk[key] = L.pair_split(rr, ok, lab, dl, iu)
    out[f'M{Mx}'] = blk
if M == 500:   # ten disjoint blocks of 50 terminals (Table S9 real columns: block mean, as for Ibar_real of Table S8)
    out['B10'] = L.block_split(Xs, labs, dl, iu, nb=10)
mu, rr, ok = L.pair_moments(Xs)
out['rigidity'] = {k: L.rigidity(Xs, lab) for k, lab in labs.items() if lab.max() > 0}
orient = {}
for key, lab in labs.items():
    if lab.max() == 0:
        continue
    o, part = L.orientation(Xs, lab)
    if o['n_st'] > 1:
        bw, _ = L.between_within(Xs, mu, ok, part, lab, iu); o.update(bw); o['A'] = L.adjusted_share(bw['I_b'], out[f'M{M}']['I'], o['n_st'], M)
    o['part'] = part.tolist(); orient[key] = o
out['orientation'] = orient
log(f'pair/orient done {time.time() - t0:.0f}s')
if model not in ('real', 'real50') and os.environ.get('S9_SPEC') == '1':
    ls, mp = [], []
    for m in range(M):
        lam, mpos = L.spectrum_soft_torch(Xs[m], D, device=dev) if dev else L.spectrum_soft(Xs[m], D)
        ls.append(lam); mp.append(mpos)
    ls = np.asarray(ls); mp = np.asarray(mp); lt = ls / mp[:, None]
    np.savez_compressed(os.path.join(ROOT, 'spec', tag + '.npz'), lam_low=ls, mean_pos=mp)
    dv = L.dspec_matrix(lt); cl = L.classes(dv, M)
    sp = dict(Delta_spec=float(dv.mean()), n_c={str(e): int(p.max() + 1) for e, p in cl.items()},
              n_eff={str(e): L.n_eff_of(p) for e, p in cl.items()})
    p3 = cl[0.03]
    if p3.max() > 0:
        for key, lab in labs.items():
            bw, _ = L.between_within(Xs, mu, ok, p3, lab, iu)
            sp[f'bw_{key}'] = bw; sp[f'A_{key}'] = L.adjusted_share(bw['I_b'], out['M50']['I'], bw['k'], M)
            if key in orient:
                from sklearn.metrics import adjusted_mutual_info_score as ami
                sp[f'AMI_{key}'] = float(ami(p3, np.asarray(orient[key]['part'])))
    sp['part03'] = p3.tolist(); out['spectral'] = sp
out.update(secs=round(time.time() - t0, 1), secs_embed=round(t_emb, 1))
tmp = fo + '.tmp'; json.dump(out, open(tmp, 'w')); os.replace(tmp, fo)
log(f"I={out['M50']['I']:.5f} done {out['secs']:.0f}s")
