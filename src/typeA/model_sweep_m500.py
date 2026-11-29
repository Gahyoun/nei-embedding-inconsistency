#!/usr/bin/env python3
"""모형 network 9종을 census 와 같은 protocol 로, M=500, 차원 p 를 바꿔 가며.

protocol (code/cluster/nei_gpu.py 와 같음)
  initial condition  RandomState(1000+m).uniform(size=N*p)  ([0,1] 균등)
  SMACOF             X <- B(X) X / N, d=0 은 1e-5, 최대 500회,
                     (F_{k-1}-F_k) / sum_{i<j} d_ij^2 < 1e-10 이면 멈춤
  polish             L-BFGS-B (gtol 1e-12, ftol 1e-18, maxiter 1e5), 해석적 gradient
GPU 판 StressGPU.smacof 를 numpy 로 그대로 옮겼다 (sklearn 판본 차이를 피하려고).
모형 생성기는 밀도 맞춤 판 (N=100, 모두 E~400, seed 42; model_matched_table1.csv 와 같은 정의).

출력  data/model_sweep_m500.jsonl  (model, p, M, I, S, stress 통계)
      data/model_rij_p2_m500.npz    (p=2 의 모형별 r_ij — violin 용)
사용  python3 code/model_sweep_m500.py [--procs 9] [--dims 1 2 3 ...]
"""
import argparse, json, os, sys, time
import numpy as np
import networkx as nx
from multiprocessing import Pool
from scipy.optimize import minimize

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(R, 'code', 'cluster')]
import nei_gpu as GP                                   # StressCPU (같은 fg)
import ens_moments as EM

N_NODES, N_EDGES, SEED = 100, 400, 42
DIMS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
M, MAX_ITER, EPS, GTOL = 500, 500, 1e-10, 1e-12


def matched_probs(ratio, e=N_EDGES, b=50):
    """두 블록 SBM 에서 within/between 비를 지키며 edge 수를 e 로 맞춘 p_in, p_out."""
    p_out = e / (2 * (b * (b - 1) // 2) * ratio + b * b)
    return ratio * p_out, p_out


def build_models(seed=SEED):
    """model_dimensionality 노트북 (nei-verification/pipeline/figures/build_nb_model_dimensionality.py)
    의 밀도 맞춤 판 — 모든 모형 E~400. model_matched_table1.csv 와 같은 정의."""
    N = N_NODES
    pis, pos = matched_probs(0.6 / 0.1)
    piw, pow_ = matched_probs(0.3 / 0.2)
    nets = {
        "ER": nx.gnm_random_graph(N, N_EDGES, seed=seed),
        "BA": nx.barabasi_albert_graph(N, 4, seed=seed),
        "HK (Strong)": nx.powerlaw_cluster_graph(N, 4, 0.4, seed=seed),
        "HK (Weak)": nx.powerlaw_cluster_graph(N, 4, 0.1, seed=seed),
        "SBM (Strong)": nx.stochastic_block_model([50, 50], [[pis, pos], [pos, pis]], seed=seed),
        "SBM (Weak)": nx.stochastic_block_model([50, 50], [[piw, pow_], [pow_, piw]], seed=seed),
        "Random geometric": nx.random_geometric_graph(N, 0.18, seed=seed),
        "2D square Lattice Grid": nx.convert_node_labels_to_integers(nx.grid_2d_graph(10, 10)),
        "1D ring Circular Lattice": nx.watts_strogatz_graph(N, 8, 0, seed=seed),
    }
    out = {}
    for k, g in nets.items():
        g = nx.Graph(g); g.remove_edges_from(nx.selfloop_edges(g))
        comp = max(nx.connected_components(g), key=len)
        out[k] = nx.convert_node_labels_to_integers(g.subgraph(comp).copy())
    return out


def smacof_np(Delta, p, seed):
    """StressGPU.smacof 의 numpy 판."""
    n = Delta.shape[0]
    X = np.random.RandomState(seed).uniform(size=n * p).reshape(n, p)
    def euclid(X):
        return np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    dis = euclid(X); old = None; it = 0
    for it in range(MAX_ITER):
        dis[dis == 0] = 1e-5
        B = Delta / dis
        rs = B.sum(1); B = -B; B[np.diag_indices(n)] += rs
        X = B @ X / n
        dis = euclid(X)
        t = dis - Delta
        stress = 0.5 * float((t * t).sum())
        if old is not None and (old - stress) / (0.5 * float((dis * dis).sum())) < EPS:
            break
        old = stress
    return X, it + 1


def job(args):
    name, p, Delta = args
    ev = GP.StressCPU(Delta, p)
    n = Delta.shape[0]
    X = np.empty((M, n, p)); F1 = np.empty(M); nit = np.empty(M, int)
    t0 = time.time()
    for m in range(M):
        Y, nit[m] = smacof_np(Delta, p, 1000 + m)
        res = minimize(ev.fg, Y.ravel(), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=100000, ftol=1e-18, gtol=GTOL))
        Xm = res.x.reshape(n, p); X[m] = Xm - Xm.mean(0, keepdims=True)
        F1[m] = ev.fg(res.x, grad=False)[0]
    I, S, Q = EM.moments(X)
    out = dict(model=name, p=p, M=M, N=n, I=I, S=S, F_min=float(F1.min()), F_med=float(np.median(F1)),
               F_iqr=float(np.subtract(*np.percentile(F1, [75, 25]))), smacof_cap_frac=float(np.mean(nit >= MAX_ITER)),
               secs=time.time() - t0)
    rij = None
    if p == 2:
        iu = np.triu_indices(n, 1)
        D = np.linalg.norm(X[:, :, None, :] - X[:, None, :, :], axis=-1)[:, iu[0], iu[1]]
        rij = (D.var(0) / D.mean(0) ** 2).astype(np.float64)
    return out, rij


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=9)
    ap.add_argument('--dims', type=int, nargs='*', default=DIMS)
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--out', default=os.path.join(R, 'data', 'model_sweep_m500.jsonl'))
    a = ap.parse_args()
    nets = build_models()
    if a.models:
        nets = {k: v for k, v in nets.items() if k in a.models}
    jobs = []
    for name, g in nets.items():
        Delta = np.asarray(nx.floyd_warshall_numpy(g, nodelist=range(g.number_of_nodes())), dtype=np.float64)
        jobs += [(name, p, Delta) for p in a.dims]
    # 이어 돌리기: 이미 결과가 있는 (model, p) 는 건너뛴다
    done = set()
    if os.path.exists(a.out):
        done = {(json.loads(l)['model'], json.loads(l)['p']) for l in open(a.out) if l.strip()}
    rdir = os.path.join(R, 'data', 'model_rij_p2_m500')
    os.makedirs(rdir, exist_ok=True)
    jobs = [j for j in jobs if (j[0], j[1]) not in done
            or (j[1] == 2 and not os.path.exists(os.path.join(rdir, j[0] + '.npy')))]
    jobs.sort(key=lambda j: -j[1])                      # 큰 p 부터
    with Pool(a.procs) as pool, open(a.out, 'a') as fo:
        for out, r in pool.imap_unordered(job, jobs):
            if (out['model'], out['p']) not in done:
                fo.write(json.dumps(out) + '\n'); fo.flush()
            print(f"{out['model']:26s} p={out['p']:2d}  I={out['I']:.3e}  S={out['S']:.3e}  {out['secs']:.0f}s", flush=True)
            if r is not None:
                np.save(os.path.join(rdir, out['model'] + '.npy'), r)
    rij = {f[:-4]: np.load(os.path.join(rdir, f)) for f in os.listdir(rdir) if f.endswith('.npy')}
    if rij:
        np.savez_compressed(os.path.join(R, 'data', 'model_rij_p2_m500.npz'), **rij)
    print('sweep done', flush=True)


if __name__ == '__main__':
    main()
