"""clu_null.py -- degree-preserving, connected, clustering-matched null (C-bar AND T jointly), NEI type A/B (2026-11-14).

Extends NEI-trackA-2026-11-10/pilot_N1000/clustered_null.py (target C-bar only, dense N x N arrays) to

  target      mean local clustering C-bar (networkx.average_clustering convention, k<2 nodes contribute 0) AND
              triangle count T, jointly.  Energy  eps = |C - C*|/dC + |T - T*|/dT,  dC = C* (1 if C*=0), dT = T* (1 if T*=0).
  window      T* >= 50 : |C-C*|/C* <= 0.02 and |T-T*|/T* <= 0.02.
              T* <  50 : T = T* exactly and |C-C*|/C* <= 0.05 (C* = 0 -> T = 0, which forces C = 0).
  chain       one Markov chain of double-edge switches (a,b),(c,d) -> (a,d),(c,b) on edge slots, started from the real graph:
              (0) burn-in   BURN*E proposals, accept iff simple and connected (no energy)            [BURN = 5]
              (1) anneal    <= MAXF*E proposals, Metropolis min(1, exp(-beta_t d eps)),
                            beta_t = BETA0 (BETA1/BETA0)^(t / (MAXF*E))  [pilot recommendation: 500E, beta1 = 3e5];
                            stops at the first state inside the window ("hit")
              (2) equilib.  EQ*E proposals at the fixed beta of the hit, Metropolis on eps, every move that leaves the
                            window is rejected; the sample is the state after phase 2                   [EQ = 2]
              A proposal = draw two edge slots e1, e2 (uniform, with replacement) and an orientation bit; e1 = e2,
              self-loops, multi-edges, disconnecting moves and energy rejections all count as proposals.
  data        bitset adjacency (N x ceil(N/64) uint64, 12.5 MB at N = 1e4) for O(1) membership; CSR neighbour lists of
              fixed length k_u (degree is invariant), each edge slot stores the positions of its two endpoints in those
              lists, so a switch rewrites 4 list entries in place (no N x N arrays).
  triangles   exact dT per switch from common-neighbour counts, O(min(k_u,k_v)) per edge operation, sequentially
              remove ab, remove cd, add ad, add cb on the bitset; per-node t_i kept in integers, so
              C = sum_i t_i / binom(k_i,2) / N is exact up to summation round-off (re-summed from t_i every chunk).
  connected   after the switch the graph is connected iff a still reaches b (the argument of nei_s9/fastswitch.py:
              every vertex reaches one of {a,b,c,d} after deleting the two old edges, and the new edges join a-d, c-b);
              one early-exit bidirectional BFS.
  checks      (assert) degree sequence unchanged, simple, connected, chain C and T equal a from-scratch recount
              (blocked sparse A^2 o A) to 1e-9 and exactly.
  lengths     same rule as null_census.make_null for model 'deg': rng = default_rng(seed), the real multiset of edge
              lengths (G.edges() order) permuted and assigned to the null edge array in slot order; none if unweighted.
  seed        seed = graph_seed(stem, 'clu', r) = sha256(f'{stem}|clu|{r}')[:4] & 0x7fffffff -- the census hash with its
              own model key (deg uses 'deg'); the chain RNG is xorshift64 started from seed*2654435761 + 88172645463325252
              (mod 2^64), as in the pilot.
"""
import os, sys, time, json, hashlib
import numpy as np
from numba import njit

BURN, MAXF, EQ, BETA0, BETA1 = 5, 500, 2, 30.0, 3.0e5
TOL, TOL_C_SMALL, T_SMALL = 0.02, 0.05, 50
TREF = 1.0e2     # beta scale: beta_{0,1} = BETA_{0,1} * max(1, T*/TREF)
WALL = 3600.0    # seconds per realization (task item 5)
U64 = np.uint64


def graph_seed(stem, model, r):   # = nei_s9/t3_common.graph_seed
    return int.from_bytes(hashlib.sha256(f'{stem}|{model}|{r}'.encode()).digest()[:4], 'big') & 0x7fffffff


def rng_init(seed):
    return (seed * 2654435761 + 88172645463325252) & 0xFFFFFFFFFFFFFFFF


@njit(cache=True, inline='always')
def _xs(s):
    s ^= (s << U64(13))
    s ^= s >> U64(7)
    s ^= (s << U64(17))
    return s


@njit(cache=True, inline='always')
def _bit(bits, u, v):
    return (bits[u, v >> 6] >> U64(v & 63)) & U64(1)


@njit(cache=True, inline='always')
def _set(bits, u, v):
    bits[u, v >> 6] |= U64(1) << U64(v & 63)
    bits[v, u >> 6] |= U64(1) << U64(u & 63)


@njit(cache=True, inline='always')
def _clr(bits, u, v):
    bits[u, v >> 6] &= ~(U64(1) << U64(v & 63))
    bits[v, u >> 6] &= ~(U64(1) << U64(u & 63))


@njit(cache=True)
def _build(edges, N):
    E = edges.shape[0]
    deg = np.zeros(N, np.int64)
    for e in range(E):
        deg[edges[e, 0]] += 1; deg[edges[e, 1]] += 1
    off = np.zeros(N + 1, np.int64)
    for u in range(N):
        off[u + 1] = off[u] + deg[u]
    fill = np.zeros(N, np.int64); lst = np.zeros(2 * E, np.int64); epos = np.zeros((E, 2), np.int64)
    W = (N + 63) // 64; bits = np.zeros((N, W), np.uint64)
    eid = edges.copy()
    for e in range(E):
        u = eid[e, 0]; v = eid[e, 1]
        epos[e, 0] = fill[u]; lst[off[u] + fill[u]] = v; fill[u] += 1
        epos[e, 1] = fill[v]; lst[off[v] + fill[v]] = u; fill[v] += 1
        _set(bits, u, v)
    return eid, epos, off, lst, bits


@njit(cache=True)
def _tri_init(off, lst, bits, N):
    """per-node triangle counts t_u = (1/2) sum_{v in N(u)} |N(u) & N(v)|, via the smaller list of each edge."""
    tri = np.zeros(N, np.int64)
    for u in range(N):
        for i in range(off[u], off[u + 1]):
            v = lst[i]
            if v <= u:
                continue
            x, y = (u, v) if off[u + 1] - off[u] <= off[v + 1] - off[v] else (v, u)
            c = 0
            for j in range(off[x], off[x + 1]):
                w = lst[j]
                if _bit(bits, y, w):
                    c += 1
            tri[u] += c; tri[v] += c
    for u in range(N):
        tri[u] //= 2
    return tri


@njit(cache=True, inline='always')
def _cn(off, lst, bits, u, v, sgn, bw, bs, nb):
    """common neighbours of (u,v) in the current bitset graph, iterating the shorter (possibly stale) list;
    records (w, sgn) for each common neighbour and (u, sgn*c), (v, sgn*c). Returns (c, nb)."""
    x, y = (u, v) if off[u + 1] - off[u] <= off[v + 1] - off[v] else (v, u)
    c = 0
    for j in range(off[x], off[x + 1]):
        w = lst[j]
        if w != y and _bit(bits, x, w) and _bit(bits, y, w):
            c += 1; bw[nb] = w; bs[nb] = sgn; nb += 1
    bw[nb] = u; bs[nb] = sgn * c; nb += 1
    bw[nb] = v; bs[nb] = sgn * c; nb += 1
    return c, nb


@njit(cache=True)
def _reach(off, lst, s, t, mark, stamp, qa, qb):
    if s == t:
        return True
    A = stamp; B = stamp + 1
    mark[s] = A; mark[t] = B
    qa[0] = s; qb[0] = t; ha = 0; ta = 1; hb = 0; tb = 1
    while ha < ta and hb < tb:
        if ta - ha <= tb - hb:
            x = qa[ha]; ha += 1
            for j in range(off[x], off[x + 1]):
                y = lst[j]
                if mark[y] == B:
                    return True
                if mark[y] != A:
                    mark[y] = A; qa[ta] = y; ta += 1
        else:
            x = qb[hb]; hb += 1
            for j in range(off[x], off[x + 1]):
                y = lst[j]
                if mark[y] == A:
                    return True
                if mark[y] != B:
                    mark[y] = B; qb[tb] = y; tb += 1
    return False


@njit(cache=True)
def _run(eid, epos, off, lst, bits, tri, inv, mark, qa, qb, bw, bs, rs, ic, fc,
         phase, n_props, t0, n_anneal, Cs, dC, Ts, dT, tolC, tolT, beta0, beta1, beta_fix):
    """phase 0 burn-in, 1 anneal (stop at hit), 2 equilibration inside the window.
    ic = [stamp, T, accepted, proposals_done, hit, t_hit, rej_simple, rej_conn, rej_energy]; fc = [C, beta_last]."""
    E = eid.shape[0]; N = tri.shape[0]
    st = rs[0]; stamp = ic[0]; T = ic[1]; C = fc[0]
    eps = abs(C - Cs) / dC + abs(T - Ts) / dT
    for i in range(n_props):
        if phase == 1:
            if abs(C - Cs) / dC <= tolC + 1e-12 and abs(T - Ts) <= tolT * dT + 1e-9:
                ic[4] = 1; ic[5] = t0 + i; break
        st = _xs(st); e1 = np.int64(st % U64(E))
        st = _xs(st); e2 = np.int64(st % U64(E))
        st = _xs(st); flip = (st >> U64(11)) & U64(1)
        ic[3] += 1
        if e1 == e2:
            ic[6] += 1; continue
        a = eid[e1, 0]; b = eid[e1, 1]; pa = epos[e1, 0]; pb = epos[e1, 1]
        if flip:
            c = eid[e2, 1]; d = eid[e2, 0]; pc = epos[e2, 1]; pd = epos[e2, 0]
        else:
            c = eid[e2, 0]; d = eid[e2, 1]; pc = epos[e2, 0]; pd = epos[e2, 1]
        if a == d or c == b or a == c or b == d or _bit(bits, a, d) or _bit(bits, c, b):
            ic[6] += 1; continue
        dTi = 0; nb = 0
        if phase > 0:
            x, nb = _cn(off, lst, bits, a, b, -1, bw, bs, nb); dTi -= x; _clr(bits, a, b)
            x, nb = _cn(off, lst, bits, c, d, -1, bw, bs, nb); dTi -= x; _clr(bits, c, d)
            x, nb = _cn(off, lst, bits, a, d, 1, bw, bs, nb); dTi += x; _set(bits, a, d)
            x, nb = _cn(off, lst, bits, c, b, 1, bw, bs, nb); dTi += x; _set(bits, c, b)
            dCN = 0.0
            for k in range(nb):
                dCN += bs[k] * inv[bw[k]]
            C_new = C + dCN / N; T_new = T + dTi
            eps_new = abs(C_new - Cs) / dC + abs(T_new - Ts) / dT
            ok = True
            if phase == 2 and (abs(C_new - Cs) / dC > tolC + 1e-12 or abs(T_new - Ts) > tolT * dT + 1e-9):
                ok = False
            if ok and eps_new > eps:
                beta = beta_fix if phase == 2 else beta0 * (beta1 / beta0) ** ((t0 + i) / n_anneal)
                fc[1] = beta
                st = _xs(st); uu = (st >> U64(11)) * (1.0 / 9007199254740992.0)
                if uu >= np.exp(-beta * (eps_new - eps)):
                    ok = False
            if not ok:
                _clr(bits, c, b); _clr(bits, a, d); _set(bits, c, d); _set(bits, a, b)
                ic[8] += 1; continue
        else:
            _clr(bits, a, b); _clr(bits, c, d); _set(bits, a, d); _set(bits, c, b)
            C_new = C; T_new = T; eps_new = eps
        lst[off[a] + pa] = d; lst[off[b] + pb] = c; lst[off[c] + pc] = b; lst[off[d] + pd] = a
        conn = _reach(off, lst, a, b, mark, stamp, qa, qb); stamp += 2
        if stamp > 4611686018427387000:
            mark[:] = 0; stamp = 2
        if not conn:
            lst[off[a] + pa] = b; lst[off[b] + pb] = a; lst[off[c] + pc] = d; lst[off[d] + pd] = c
            _clr(bits, c, b); _clr(bits, a, d); _set(bits, c, d); _set(bits, a, b)
            ic[7] += 1; continue
        for k in range(nb):
            tri[bw[k]] += bs[k]
        eid[e1, 0] = a; eid[e1, 1] = d; epos[e1, 0] = pa; epos[e1, 1] = pd
        eid[e2, 0] = c; eid[e2, 1] = b; epos[e2, 0] = pc; epos[e2, 1] = pb
        C = C_new; T = T_new; eps = eps_new; ic[2] += 1
    if phase == 1 and ic[4] == 0:
        if abs(C - Cs) / dC <= tolC + 1e-12 and abs(T - Ts) <= tolT * dT + 1e-9:
            ic[4] = 1; ic[5] = t0 + n_props
    rs[0] = st; ic[0] = stamp; ic[1] = T; fc[0] = C


# ------------------------------------------------------------------ scratch statistics (independent of the chain)
def scratch_stats(edges, N, block=512):
    """degree, per-node triangles, C-bar, T from the sparse adjacency, (A[rows] @ A) o A[rows] in row blocks."""
    import scipy.sparse as sp
    E = len(edges)
    A = sp.csr_matrix((np.ones(2 * E), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(N, N))
    k = np.asarray(A.sum(1)).ravel().astype(np.int64)
    t = np.zeros(N)
    for s in range(0, N, block):
        Ab = A[s:s + block]
        t[s:s + block] = np.asarray((Ab @ A).multiply(Ab).sum(1)).ravel() / 2
    t = np.rint(t).astype(np.int64)
    c = np.where(k > 1, t / np.maximum(k * (k - 1) / 2, 1), 0.0)
    return k, t, float(c.mean()), int(t.sum() // 3), A


def targets(C_real, T_real):
    small = T_real < T_SMALL
    return dict(dC=C_real if C_real > 0 else 1.0, dT=float(T_real) if T_real > 0 else 1.0,
                tolC=TOL_C_SMALL if small else TOL, tolT=0.0 if small else TOL, T_small=bool(small))


def clu_null(edges, N, seed, burn=BURN, maxf=MAXF, eq=EQ, beta0=BETA0, beta1=BETA1, wall=WALL, log=None, tref=None):
    """returns (edge array in slot order, metrics dict). edges: (E,2) int, nodes 0..N-1, connected simple graph."""
    from scipy.sparse.csgraph import connected_components
    edges = np.ascontiguousarray(edges, dtype=np.int64); E = len(edges)
    k0, t0_, C_real, T_real, _ = scratch_stats(edges, N)
    tg = targets(C_real, T_real)
    tref = TREF if tref is None else tref
    bscale = max(1.0, T_real / tref)       # per-triangle energy ~ 1/T*: keep beta * d eps per triangle >= pilot level
    beta0 = beta0 * bscale; beta1 = beta1 * bscale
    inv = np.where(k0 > 1, 1.0 / np.maximum(k0 * (k0 - 1) / 2, 1), 0.0)
    eid, epos, off, lst, bits = _build(edges, N)
    tri = _tri_init(off, lst, bits, N)
    assert np.array_equal(tri, t0_), 'initial triangle count mismatch'
    kmax = int(k0.max())
    mark = np.zeros(N, np.int64); qa = np.zeros(N, np.int64); qb = np.zeros(N, np.int64)
    bw = np.zeros(4 * kmax + 16, np.int64); bs = np.zeros(4 * kmax + 16, np.int64)
    rs = np.array([rng_init(seed)], np.uint64)
    ic = np.zeros(9, np.int64); ic[0] = 2; ic[1] = int(tri.sum() // 3); fc = np.array([float(tri @ inv) / N, beta0])
    T0 = time.time(); chunk = int(max(E, 500_000)); out = dict(timed_out=False)
    stats = {}

    def phase_run(ph, total, stop_on_hit):
        done = 0; ic[2:4] = 0; ic[6:9] = 0; t_ph = time.time()
        while done < total:
            n = min(chunk, total - done)
            _run(eid, epos, off, lst, bits, tri, inv, mark, qa, qb, bw, bs, rs, ic, fc, ph, n, done, maxf * E,
                 C_real, tg['dC'], float(T_real), tg['dT'], tg['tolC'], tg['tolT'], beta0, beta1, fc[1])
            fc[0] = float(tri @ inv) / N          # re-sum C from the integer t_i (no drift)
            done = int(ic[3])
            if stop_on_hit and ic[4]:
                break
            if time.time() - T0 > wall:
                out['timed_out'] = True; break
            if log and ph == 1:
                log(f'anneal {done / E:.0f}E C={fc[0]:.5g}/{C_real:.5g} T={ic[1]}/{T_real} beta={fc[1]:.3g}')
        stats[ph] = dict(props=int(ic[3]), acc=int(ic[2]), rej_simple=int(ic[6]), rej_conn=int(ic[7]), rej_energy=int(ic[8]),
                         secs=time.time() - t_ph)

    phase_run(0, burn * E, False)
    tri[:] = _tri_init(off, lst, bits, N)     # burn-in does no triangle bookkeeping: recount exactly
    ic[1] = int(tri.sum() // 3); fc[0] = float(tri @ inv) / N
    C_burn, T_burn = fc[0], int(ic[1])
    hit = False; t_hit = -1; beta_hit = np.nan
    if not out['timed_out']:
        ic[4] = 0; ic[5] = -1
        phase_run(1, maxf * E, True)
        hit = bool(ic[4]); t_hit = int(ic[5]); beta_hit = float(fc[1])
        if hit:
            beta_hit = beta0 * (beta1 / beta0) ** (t_hit / (maxf * E))
            fc[1] = beta_hit
            if not out['timed_out']:
                phase_run(2, eq * E, False)
    secs = time.time() - T0
    # ---------------- independent checks
    k1, t1, C1, T1, A = scratch_stats(eid, N)
    assert np.array_equal(k1, k0), 'degree sequence changed'
    s = np.sort(eid, 1)
    assert np.all(s[:, 0] != s[:, 1]) and len(np.unique(s[:, 0] * N + s[:, 1])) == E, 'not simple'
    assert connected_components(A, directed=False)[0] == 1, 'disconnected'
    C_chain = float(tri @ inv) / N; T_chain = int(ic[1])
    assert np.array_equal(t1, tri) and T1 == T_chain and abs(C1 - C_chain) < 1e-9, ('bookkeeping drift', C1, C_chain, T1, T_chain)
    relC = abs(C1 - C_real) / tg['dC']; relT = abs(T1 - T_real) / tg['dT']
    in_win = relC <= tg['tolC'] + 1e-12 and abs(T1 - T_real) <= tg['tolT'] * tg['dT'] + 1e-9
    k0r = np.sort(edges, 1); key0 = k0r[:, 0] * N + k0r[:, 1]; key1 = s[:, 0] * N + s[:, 1]
    inter = len(np.intersect1d(key0, key1)); jac = inter / (2 * E - inter)
    P = float((k0 * (k0 - 1) / 2).sum())
    out.update(N=N, E=E, seed=seed, C_real=C_real, T_real=int(T_real), C_null=C1, T_null=int(T1), relC=relC, relT=relT,
               C_burn=C_burn, T_burn=T_burn, trans_real=3 * T_real / P, trans_null=3 * T1 / P, **tg,
               reached=bool(hit and in_win), hit=hit, in_window_final=bool(in_win), props_to_hit=t_hit,
               props_to_hit_per_E=(t_hit / E if hit else np.nan), beta_hit=beta_hit,
               props_burn=stats.get(0, {}).get('props', 0), props_anneal=stats.get(1, {}).get('props', 0),
               props_eq=stats.get(2, {}).get('props', 0),
               acc_burn=stats[0]['acc'] / max(stats[0]['props'], 1) if 0 in stats else np.nan,
               acc_anneal=stats[1]['acc'] / max(stats[1]['props'], 1) if 1 in stats else np.nan,
               acc_eq=stats[2]['acc'] / max(stats[2]['props'], 1) if 2 in stats else np.nan,
               phase_stats={str(k_): v for k_, v in stats.items()},
               jaccard_real=jac, overlap_real=inter / E, secs=secs, kmax=kmax,
               params=dict(burn=burn, maxf=maxf, eq=eq, beta0=beta0, beta1=beta1, wall=wall, tref=tref, beta_scale=bscale))
    return eid, out


# ------------------------------------------------------------------ census graph + edge lengths
HERE = os.path.dirname(os.path.abspath(__file__))
HONE = os.environ.get('HONE', 'data')
S9 = os.path.join(HONE, 'nei_s9')
MANIFEST = os.path.join(HONE, 'NEI-trackA-2026-11-10', 'hess_pdim_nonroad', 'manifest63.json')
UNWEIGHTED = {'the_reduced_Chilean_power_grid_Seung-Woo_Son'}                    # as s9_run.py / hd_lib.py
CONV = {'inf-USAir97': 'weight', 'ia-primary-school-proximity': None}           # census l=w, l=1 (fix_conv.py)


def census_graph(stem):
    """G (census loader incl. its first-line behaviour, GCC), length key w (census convention), integer edges in
    G.edges() order (node k = list(G)[k]) and the real length multiset in the same order."""
    os.environ.setdefault('NEI_ARCH', os.path.join(S9, 'arch'))
    if S9 not in sys.path:
        sys.path.insert(0, S9)
    from t3_common import load_real, stem_of
    man = {r['stem']: r for r in json.load(open(MANIFEST))}[stem]
    p = man['path']; p = p if os.path.isabs(p) else os.path.join(S9, p)
    assert stem_of(p) == stem, (stem_of(p), stem)
    G, w = load_real(p)
    if stem in UNWEIGHTED:
        w = None
    if stem in CONV:
        w = CONV[stem]
    nodes = list(G); idx = {u: k for k, u in enumerate(nodes)}
    edges = np.asarray([(idx[a], idx[b]) for a, b in G.edges()], np.int64)
    vals = np.asarray([G[a][b][w] for a, b in G.edges()], float) if w is not None else np.zeros(0)
    assert G.number_of_nodes() == man['N'] and len(edges) == man['E'], (stem, G.number_of_nodes(), len(edges), man['N'], man['E'])
    return dict(G=G, w=w, edges=edges, vals=vals, N=G.number_of_nodes(), name=man['name'])


def lengths_rule(vals, En, seed):
    """null_census.make_null, model 'deg': permutation of the real multiset with default_rng(seed)."""
    if vals.size == 0:
        return np.zeros(0)
    E = len(vals); rg = np.random.default_rng(seed)
    L = rg.permutation(vals)[:En] if En <= E else np.r_[rg.permutation(vals), rg.choice(vals, En - E)]
    assert np.all(L > 0)
    return L


def generate(stem, r, outdir, wall=WALL, log=None, cg=None, extra_meta=None, **kw):
    cg = cg or census_graph(stem)
    seed = graph_seed(stem, 'clu', r)
    eid, m = clu_null(cg['edges'], cg['N'], seed, wall=wall, log=log, **kw)
    L = lengths_rule(cg['vals'], len(eid), seed)
    m.update(stem=stem, network=cg['name'], r=r, model='clu', length_key=str(cg['w']), weighted=cg['w'] is not None)
    m.update(extra_meta or {})
    fo = os.path.join(outdir, f'{stem}__clu__r{r:02d}.npz')
    tmp = fo[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, edges=eid.astype(np.int32), lengths=L, N=np.int64(cg['N']),
                        C_null=m['C_null'], T_null=m['T_null'], C_real=m['C_real'], T_real=m['T_real'],
                        relC=m['relC'], relT=m['relT'], reached=m['reached'], timed_out=m['timed_out'],
                        acc_burn=m['acc_burn'], acc_anneal=m['acc_anneal'], acc_eq=m['acc_eq'],
                        jaccard_real=m['jaccard_real'], props_anneal=m['props_anneal'], props_to_hit=m['props_to_hit'],
                        secs=m['secs'], seed=np.int64(seed), meta=json.dumps(m, default=float))
    os.replace(tmp, fo)
    return fo, m
