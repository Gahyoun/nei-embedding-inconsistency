#!/usr/bin/env python3
"""null_census.py — frame 84 x (degree 보존, 연결 G(n,m)) x R 개 null graph 의 terminal 과 Hessian.

한 과제는 (network, model, r) 이다. 과제 하나가 하는 일은 다음과 같다.

  1. real graph 를 sweep 과 같은 loader 로 읽는다 (load_network -> get_gcc). 그래서 N, E,
     edge 길이 가중치와 노드 순서가 real 의 Delta · terminal 과 같다.
  2. null graph 를 만든다.
       deg  graph_null_ensemble.degree_preserving_connected_null.
            연결을 유지하는 대칭 double-edge switch 사슬, burn-in 6E.
       gnm  연결된 (n,m) graph 가 희소 망에서는 거절 표집으로 뽑히지 않는다
            (frame 84 중 41망에서 P(연결) < 1e-3). 그래서 두 갈래로 나눈다.
            조밀 (P(연결) >= 0.05)  graph_null_ensemble.connected_gnm_null 의 거절 표집.
                                    N, E 가 real 과 정확히 같다.
            희소 (P(연결) <  0.05)  G(n0, m0) 을 뽑아 최대 연결 성분(GCC)을 쓰되, GCC 의 N, E 가
                                    real 과 오차범위(상대 1%, 최소 ±1) 안일 때만 받는다.
                                    n0, m0 는 ER GCC 의 평균장 관계 N = n0 S, E = m0 (1-(1-S)^2),
                                    S = 1 - exp(-c S), c = 2 m0 / n0 로 시작점을 잡고 표본 평균으로
                                    보정한다. 법칙은 'real 과 크기가 맞는 ER 의 GCC' 이며 N, E 는
                                    real 과 오차범위만큼 다를 수 있다. 실제 편차를 기록한다.
            어느 쪽을 썼는지 sampler 로 남긴다.
       가중 망은 위상만 섞고 real 의 edge 길이 다중집합을 무작위로 다시 배정한다.
  3. Delta 를 구한다. unweighted 는 BFS, weighted 는 Dijkstra.
  4. terminal M 개를 real 과 같은 protocol 로 만든다 (nei_gpu.one_run: SMACOF + L-BFGS-B
     polish, p=2, max_iter=500, eps=1e-10, gtol=1e-12, seed 1000+m).
  5. terminal 마다 projected Hessian 스펙트럼을 real T=500 과 같은 커널로 구한다
     (hess_spec_gpu.analyse, soft-k 12, 고유벡터 포함). 입력은 real 과 같이 float32 로
     반올림한 좌표다.
  6. 한 npz 로 저장한다. basin 분해 · 유효 basin 수 · I 는 저장된 좌표에서 real 과 같은
     분석 스크립트로 나중에 계산한다. 이 파일은 terminal 과 곡률만 책임진다.

과제 목록은 노드마다 queue/ 디렉터리의 빈 파일 하나씩이다. 작업자는 rename 으로 과제를
가져가므로 같은 노드의 GPU 작업자들이 겹치지 않는다. 출력이 이미 있으면 건너뛴다.

--gen-only 는 2 단계까지만 하고 graph 를 캐시에 쓴다. 생성이 비싼 조밀 망의 degree 보존
사슬을 남는 CPU 에서 미리 만들어 GPU 가 기다리지 않게 하는 용도다.

사용
  python null_census.py --root ~/nullcensus --device cuda:0            # GPU 작업자
  python null_census.py --root ~/nullcensus --gen-only                 # CPU 선생성
  python null_census.py --root ~/nullcensus --device cuda:0 --one TASK # 한 과제만 (시험)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import socket
import sys
import time
import traceback

import numpy as np

HOME = os.path.expanduser('~')
for d in (f'{HOME}/Real_network_NEI', f'{HOME}/Real_network_NEI/census'):
    if d not in sys.path:
        sys.path.append(d)
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)

import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

P_DIM, MAX_ITER, EPS, GTOL = 2, 500, 1e-10, 1e-12
BURNIN_FACTOR = 6          # burn-in = 6E 번의 시도. 두 사슬 모두
GNM_EXACT_MIN_P = 0.05     # 이보다 연결 확률이 작으면 GCC 표집
GCC_TOL = 0.01             # 희소 망 GCC 의 N, E 허용 상대 오차 (최소 ±1)
CUDA_RETRY = 3             # 같은 과제가 CUDA 오류로 쓰러진 횟수 상한


# ---------------------------------------------------------------- 과제 이름

def stem_of(path):
    b = os.path.basename(path)
    for suf in ('.edges.cleaned.ts', '.cleaned.ts', '.edges.cleaned', '.cleaned', '.edges',
                '.mtx', '.txt', '.csv'):
        if b.endswith(suf):
            b = b[:-len(suf)]
            break
    return re.sub(r'[^A-Za-z0-9._-]+', '_', b).strip('_')


def task_id(stem, model, r):
    return f'{stem}__{model}__r{r:02d}'


def parse_task(tid):
    m = re.match(r'^(.*)__(deg|gnm)__r(\d+)$', tid)
    return m.group(1), m.group(2), int(m.group(3))


def graph_seed(stem, model, r):
    return int.from_bytes(hashlib.sha256(f'{stem}|{model}|{r}'.encode()).digest()[:4], 'big') & 0x7fffffff


# ---------------------------------------------------------------- real graph

def load_real(path):
    """nei_sweep_chunk.prep 와 같은 순서 · 같은 규칙."""
    import run_nei_unified as U
    from census_observables import force_unweighted
    G_raw, meta = U.load_network(path)
    G = U.get_gcc(G_raw)
    w = meta.get('weight_for_nei', None)
    if w is not None and meta.get('dataset_type') == 'generic' and force_unweighted(path):
        w = None
    return G, w


# ---------------------------------------------------------------- null graph

def p_connected_gnm(n, m):
    c = 2.0 * m / n - math.log(n)
    return math.exp(-math.exp(-c)) if c > -30 else 0.0


def _connected_after_removal(adj, u, v):
    """edge (u,v) 를 뺀 뒤 u 와 v 가 이어져 있는가. 작은 쪽 frontier 부터 넓히는 양방향 BFS."""
    if u == v:
        return True
    seen = [{u}, {v}]
    front = [[u], [v]]
    while front[0] and front[1]:
        k = 0 if len(front[0]) <= len(front[1]) else 1
        nxt = []
        for x in front[k]:
            for y in adj[x]:
                if y in seen[1 - k]:
                    return True
                if y not in seen[k]:
                    seen[k].add(y)
                    nxt.append(y)
        front[k] = nxt
    return False


def gnm_edge_move_chain(n, edges, attempts, seed):
    """연결 (n,m) graph 위 균등분포를 겨냥하는 edge 이동 사슬. edges: (u,v) int 목록, 연결."""
    rng = random.Random(seed)
    E = [tuple(sorted(e)) for e in edges]
    S = set(E)
    adj = [set() for _ in range(n)]
    for u, v in E:
        adj[u].add(v); adj[v].add(u)
    acc = rej_edge = rej_cut = 0
    m = len(E)
    for _ in range(attempts):
        i = rng.randrange(m)
        a, b = rng.randrange(n), rng.randrange(n)
        if a == b:
            rej_edge += 1; continue
        if a > b:
            a, b = b, a
        if (a, b) in S:
            rej_edge += 1; continue
        u, v = E[i]
        adj[u].discard(v); adj[v].discard(u)
        adj[a].add(b); adj[b].add(a)
        if _connected_after_removal(adj, u, v):
            S.discard((u, v)); S.add((a, b)); E[i] = (a, b); acc += 1
        else:
            adj[a].discard(b); adj[b].discard(a)
            adj[u].add(v); adj[v].add(u)
            rej_cut += 1
    return E, dict(accepted=acc, rejected_existing_or_loop=rej_edge, rejected_disconnect=rej_cut,
                   attempts=attempts)


def _gcc_draw(n, m, rng):
    """G(n, m) 한 번 뽑고 GCC 를 (N', E', edges) 로. edge 는 0..N'-1 로 다시 번호."""
    from scipy.sparse.csgraph import connected_components
    need, got = m, set()
    while len(got) < need:
        k = int((need - len(got)) * 1.05) + 8
        a = rng.integers(0, n, k); b = rng.integers(0, n, k)
        ok = a != b
        lo, hi = np.minimum(a[ok], b[ok]), np.maximum(a[ok], b[ok])
        for x in (lo.astype(np.int64) * n + hi).tolist():
            if len(got) < need:
                got.add(x)
    code = np.fromiter(got, dtype=np.int64, count=len(got))
    u, v = code // n, code % n
    A = csr_matrix((np.ones(m), (u, v)), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    big = np.bincount(lab).argmax()
    keep = lab[u] == big
    nodes = np.flatnonzero(lab == big)
    ren = np.full(n, -1, dtype=np.int64); ren[nodes] = np.arange(nodes.size)
    E = np.stack([ren[u[keep]], ren[v[keep]]], axis=1)
    return nodes.size, int(keep.sum()), E


def _er_gcc_start(N, E):
    """평균장으로 n0, m0 의 시작점. GCC 평균 차수 = c (2 - S)."""
    kbar = 2.0 * E / N
    S_of = lambda c: _fix_S(c)
    lo, hi = 1.0 + 1e-6, 50.0
    for _ in range(100):
        c = 0.5 * (lo + hi)
        if c * (2 - S_of(c)) < kbar:
            lo = c
        else:
            hi = c
    S = S_of(c)
    n0 = N / S
    return max(n0, N + 1), max(c * n0 / 2, E + 1), c, S


def _fix_S(c):
    S = 0.8
    for _ in range(500):
        S = 1 - math.exp(-c * S)
    return S


def gnm_gcc_within_tol(N, E, seed, tol=GCC_TOL, max_draws=200000):
    """GCC 의 N, E 가 real 과 허용 오차 안인 ER 을 뽑는다."""
    rng = np.random.default_rng(seed)
    dN, dE = max(1, round(tol * N)), max(1, round(tol * E))
    n0, m0, c, S = _er_gcc_start(N, E)
    draws = 0
    # 평균 차수 c 는 평균장 해로 고정하고 n0 만 비례로 맞춘다. c 가 고정이면 GCC 의 N, E 가
    # n0 에 선형이라 한 번에 수렴한다. c 까지 움직이면 임계점 근처에서 GCC 크기가 c 에 너무
    # 민감해 보정이 진동하며 발산한다 (rt-libya r29 에서 확인).
    for _ in range(4):
        st = [_gcc_draw(int(round(n0)), int(round(m0)), rng)[:2] for _ in range(24)]
        draws += 24
        mN = float(np.mean([a for a, _ in st])); mE = float(np.mean([b for _, b in st]))
        if abs(mN - N) <= dN / 2 and abs(mE - E) <= dE / 2:
            break
        n0 *= 0.5 * (N / mN + E / mE)
        m0 = c * n0 / 2
    while draws < max_draws:
        Nn, En, edges = _gcc_draw(int(round(n0)), int(round(m0)), rng)
        draws += 1
        if abs(Nn - N) <= dN and abs(En - E) <= dE:
            return Nn, edges, dict(calibration='c_fixed_mean_field', n0=int(round(n0)), m0=int(round(m0)), c_start=c, S_start=S,
                                   draws=draws, tol=tol, dN_allowed=dN, dE_allowed=dE,
                                   N_real=N, E_real=E, N_null=Nn, E_null=En)
    raise RuntimeError(f'GCC 표집 실패: {max_draws} 번 안에 N={N}±{dN}, E={E}±{dE} 를 못 맞춤')


def make_null(G, w, model, r, stem):
    """null graph 를 정수 노드 0..N-1 의 edge 배열과 길이 배열로. 노드 k 는 list(G)[k]."""
    import graph_null_ensemble as GN
    nodes = list(G)
    idx = {x: k for k, x in enumerate(nodes)}
    N, E = G.number_of_nodes(), G.number_of_edges()
    real_edges = [(idx[a], idx[b]) for a, b in G.edges()]
    seed = graph_seed(stem, model, r)
    t0 = time.time()
    if model == 'deg':
        Gu = nx.Graph(); Gu.add_nodes_from(range(N)); Gu.add_edges_from(real_edges)
        res = GN.degree_preserving_connected_null(Gu, n_samples=1, burnin_attempts=BURNIN_FACTOR * E,
                                                  thinning_attempts=0, seed=seed)
        H = res['graphs'][0]
        edges = [(int(a), int(b)) for a, b in H.edges()]
        sampler = 'degree_preserving_switch_chain'
        chain = {k: v for k, v in res['metadata'].items() if isinstance(v, (int, float, str, bool))}
    else:
        pc = p_connected_gnm(N, E)
        if pc >= GNM_EXACT_MIN_P:
            cap = int(min(10 ** 6, math.ceil(200.0 / pc)))
            res = GN.connected_gnm_null(N, E, n_samples=1, seed=seed, max_attempts_per_sample=cap)
            H = res['graphs'][0]
            edges = [(int(a), int(b)) for a, b in H.edges()]
            sampler = 'connected_gnm_rejection'
            chain = {'p_connected': pc, 'max_attempts_per_sample': cap}
        else:
            Nn, edges, chain = gnm_gcc_within_tol(N, E, seed)
            sampler = 'gnm_gcc_within_tolerance'
            chain['p_connected'] = pc
    edges = np.asarray(edges, dtype=np.int32)
    Nn = int(edges.max()) + 1 if sampler == 'gnm_gcc_within_tolerance' else N
    En = len(edges)
    if sampler != 'gnm_gcc_within_tolerance':
        assert edges.shape == (E, 2), (edges.shape, E)
    lengths = np.zeros(0)
    if w is not None:
        vals = np.asarray([G[a][b][w] for a, b in G.edges()], dtype=np.float64)
        rg = np.random.default_rng(seed)
        if En <= E:            # GCC 가 real 보다 edge 가 적으면 real 다중집합에서 비복원 추출
            lengths = rg.permutation(vals)[:En]
        else:                  # 많으면 전부 쓰고 모자란 만큼 복원 추출
            lengths = np.r_[rg.permutation(vals), rg.choice(vals, En - E)]
        assert np.all(lengths > 0), 'edge 길이가 0 이하 — Dijkstra 규약과 맞지 않음'
    ov = (len({tuple(sorted(e)) for e in edges.tolist()} & {tuple(sorted(e)) for e in real_edges}) / E
          if sampler != 'gnm_gcc_within_tolerance' else None)
    meta = dict(model=model, r=r, seed=seed, sampler=sampler, N=Nn, E=En, N_real=N, E_real=E,
                weighted=w is not None, edge_overlap_with_real=ov, gen_secs=time.time() - t0, chain=chain)
    return edges, lengths, meta


def delta_of(N, edges, lengths):
    data = lengths if lengths.size else np.ones(len(edges))
    A = csr_matrix((np.r_[data, data], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                   shape=(N, N))
    D = shortest_path(A, method='D', directed=False, unweighted=not lengths.size)
    D = np.asarray(D, dtype=np.float64)
    if not np.isfinite(D).all():
        raise RuntimeError('null graph 가 연결되어 있지 않음')
    return D


# ---------------------------------------------------------------- 과제 실행

def graph_cache(root, tid):
    return os.path.join(root, 'graphs', tid + '.npz')


def get_graph(root, tid, path, gen_only=False):
    stem, model, r = parse_task(tid)
    gp = graph_cache(root, tid)
    if os.path.exists(gp):
        z = np.load(gp, allow_pickle=False)
        return z['edges'], z['lengths'], json.loads(str(z['meta']))
    G, w = load_real(path)
    edges, lengths, meta = make_null(G, w, model, r, stem)
    tmp = gp[:-4] + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, edges=edges, lengths=lengths, meta=json.dumps(meta))
    os.replace(tmp, gp)
    return edges, lengths, meta


def run_task(root, tid, path, M, device):
    import torch
    import nei_gpu as GP
    import hess_spec_gpu as HS

    t0 = time.time()
    edges, lengths, meta = get_graph(root, tid, path)
    t_gen = time.time() - t0
    N, E = meta['N'], meta['E']
    Delta = delta_of(N, edges, lengths)
    iu = np.triu_indices(N, 1)
    dv = Delta[iu]
    S_Delta = float((dv ** 2).sum()); s_Delta = float(np.sqrt((dv ** 2).mean()))
    del iu, dv
    t1 = time.time()

    GP._init(Delta, P_DIM, MAX_ITER, EPS, GTOL, device=device, gpu_smacof=True)
    seeds = np.arange(M) + 1000
    X = np.empty((M, N, P_DIM), dtype=np.float32)
    F0, F1, g0, g1, nit, dmin = (np.empty(M) for _ in range(6))
    for m in range(M):
        X[m], F0[m], F1[m], g0[m], g1[m], nit[m], dmin[m] = GP.one_run(int(seeds[m]))
    GP._G['ev'].close(); GP._G.clear()
    torch.cuda.empty_cache()
    t2 = time.time()

    recs = [HS.analyse(X[m].astype(np.float64), Delta, 12, True, device) for m in range(M)]
    t3 = time.time()
    K = min(256, recs[0]['dim'])
    out = dict(
        X=X, stress_raw=F0, stress_pol=F1, g_raw=g0, g_pol=g1, n_iter=nit.astype(int), dmin=dmin,
        seeds=seeds, eta_pol=g1 / math.sqrt(S_Delta), chi_coll=dmin / s_Delta,
        S_Delta=S_Delta, s_Delta=s_Delta, N=N, E=E, M=M, p=P_DIM,
        max_iter=MAX_ITER, eps=EPS, gtol=GTOL,
        lam_min=np.array([r['lam_min'] for r in recs]),
        lam_tilde_min=np.array([r['lam_tilde_min'] for r in recs]),
        n_neg=np.array([r['n_neg_rel'] for r in recs]),
        n_neg_raw=np.array([r['n_neg'] for r in recs]),
        frac_short=np.array([r['frac_short'] for r in recs]),
        soft_frac=np.array([r['soft_frac'] for r in recs]),
        lam_low=np.array([r['lam_low'][:K] for r in recs]),
        lam_q=np.array([r['lam_q'] for r in recs]),
        mean_pos=np.array([r['mean_pos'] for r in recs]),
        tr_pos=np.array([r['tr_pos'] for r in recs]),
        dim=np.array([r['dim'] for r in recs]),
        leverage=np.array([r['leverage'] for r in recs], dtype=np.float32),
        pr=np.array([r['pr'] for r in recs]),
        null_meta=json.dumps(meta), path=path, task=tid,
        host=socket.gethostname(), device=device,
        secs=np.array([t_gen, t1 - t0 - t_gen, t2 - t1, t3 - t2]),
    )
    op = os.path.join(root, 'out', tid + '.npz')
    tmp = op[:-4] + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, **out)
    os.replace(tmp, op)
    return t_gen, t1 - t0 - t_gen, t2 - t1, t3 - t2


def claim(root, tid, who):
    src = os.path.join(root, 'queue', tid)
    dst = os.path.join(root, 'running', f'{tid}@{who}')
    try:
        os.rename(src, dst)
        return dst
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=f'{HOME}/nullcensus')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--M', type=int, default=50)
    ap.add_argument('--gen-only', action='store_true')
    ap.add_argument('--one', default=None, help='과제 하나만 (queue 를 쓰지 않음)')
    a = ap.parse_args()
    root = a.root
    for d in ('queue', 'running', 'out', 'graphs', 'log', 'failed'):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    paths = json.load(open(os.path.join(root, 'paths.json')))      # stem -> 원본 경로
    who = f'{socket.gethostname()}.{a.device.replace(":", "")}.{os.getpid()}'
    log = open(os.path.join(root, 'log', f'{socket.gethostname()}.{"gen" if a.gen_only else a.device.replace(":", "")}.log'), 'a')

    def say(msg):
        log.write(time.strftime('%m-%d %H:%M:%S ') + msg + '\n'); log.flush()

    if a.one:
        stem = parse_task(a.one)[0]
        if a.gen_only:
            get_graph(root, a.one, paths[stem]); say(f'gen {a.one}'); return
        s = run_task(root, a.one, paths[stem], a.M, a.device)
        say(f'done {a.one} gen {s[0]:.1f}s delta {s[1]:.1f}s term {s[2]:.1f}s hess {s[3]:.1f}s')
        print(f'{a.one}: gen {s[0]:.1f}s  delta {s[1]:.1f}s  terminal {s[2]:.1f}s  hessian {s[3]:.1f}s')
        return

    if a.gen_only:
        # 생성이 비싼 과제만 미리 만든다. 목록은 root/pregen.txt (비싼 순)
        todo = [l.strip() for l in open(os.path.join(root, 'pregen.txt')) if l.strip()]
        for tid in todo:
            gp = graph_cache(root, tid)
            lock = gp + '.lock'
            if os.path.exists(gp) or os.path.exists(os.path.join(root, 'out', tid + '.npz')):
                continue
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
            except FileExistsError:
                continue
            try:
                t = time.time(); get_graph(root, tid, paths[parse_task(tid)[0]], gen_only=True)
                say(f'gen {tid} {time.time() - t:.0f}s')
            except Exception as e:
                say(f'GENFAIL {tid} {type(e).__name__}: {e}')
            finally:
                os.remove(lock)
        say('gen worker finished')
        return

    say(f'start worker {who}')
    # 큰 과제부터 (root/order.txt, 노드 배정 때 비용 내림차순으로 씀). 없으면 이름 순
    op = os.path.join(root, 'order.txt')
    order, order_mtime = None, None
    idle_rounds = 0
    while True:
        # order.txt 가 바뀌면 다시 읽는다 — 작업자를 재시작하지 않고 우선순위를 바꿀 수 있다
        if os.path.exists(op) and os.path.getmtime(op) != order_mtime:
            order_mtime = os.path.getmtime(op)
            order = [l.strip() for l in open(op) if l.strip()]
            say(f'order.txt 읽음 ({len(order)}개)')
        qs = set(os.listdir(os.path.join(root, 'queue')))
        q = [t for t in order if t in qs] + sorted(qs - set(order)) if order else sorted(qs)
        if not q:
            say('queue empty — worker finished'); break
        # 조밀 망 degree 보존 과제는 graph 가 선생성돼 있을 때만 먼저 잡는다
        pre = set(l.strip() for l in open(os.path.join(root, 'pregen.txt'))) \
            if os.path.exists(os.path.join(root, 'pregen.txt')) else set()
        ready = [t for t in q if t not in pre or os.path.exists(graph_cache(root, t))]
        pick = ready[0] if ready else (q[0] if idle_rounds > 3 else None)
        if pick is None:
            idle_rounds += 1; time.sleep(60); continue
        idle_rounds = 0
        held = claim(root, pick, who)
        if held is None:
            continue
        stem = parse_task(pick)[0]
        try:
            if os.path.exists(os.path.join(root, 'out', pick + '.npz')):
                os.remove(held); continue
            s = run_task(root, pick, paths[stem], a.M, a.device)
            say(f'done {pick} gen {s[0]:.1f}s delta {s[1]:.1f}s term {s[2]:.1f}s hess {s[3]:.1f}s')
            os.remove(held)
        except Exception as e:
            say(f'FAIL {pick} {type(e).__name__}: {e}')
            traceback.print_exc(file=log)
            if 'CUDA error' in str(e) or type(e).__name__ == 'AcceleratorError':
                # CUDA context 가 망가지면 이 process 의 이후 호출이 전부 실패한다.
                # 과제를 queue 로 돌리고 끝낸다 — supervise.sh 가 새 process 로 다시 띄운다.
                # 같은 과제가 CUDA_RETRY 번 넘게 이러면 그때 failed 로 보낸다.
                rp = os.path.join(root, 'failed', pick + '.cuda_retry')
                n = int(open(rp).read()) + 1 if os.path.exists(rp) else 1
                open(rp, 'w').write(str(n))
                dest = 'failed' if n > CUDA_RETRY else 'queue'
                os.replace(held, os.path.join(root, dest, pick))
                say(f'CUDA context 손상 ({n}회째) → {dest}/ 로 돌리고 worker 종료')
                sys.exit(75)
            os.replace(held, os.path.join(root, 'failed', pick))
            try:
                import torch; torch.cuda.empty_cache()
            except Exception:
                pass


if __name__ == '__main__':
    main()
