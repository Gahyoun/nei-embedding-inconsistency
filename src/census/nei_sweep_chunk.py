#!/usr/bin/env python3
"""nei_sweep_chunk.py — nei_sweep_v2 를 seed 구간 · chunk 단위로 실행.

protocol 은 nei_sweep_v2 그대로 (_init · _one_run 을 import 해 호출). seed 규칙도 같음:
seed_m = 10_000_000*batch + 1000 + m,  m = 0..M-1.

바뀌는 것은 실행 단위뿐.
1. 과제 한 줄 = "path<TAB>m0<TAB>m1" — seed 번호 구간 [m0, m1). 구간이 없으면 [0, M).
   한 망을 여러 노드가 구간으로 나눠 맡음.
2. chunk (기본 25 run) 가 끝날 때마다 part npz 저장. 중단돼도 잃는 것은 진행 중 chunk 뿐.
   다시 띄우면 저장된 part 는 건너뜀.
3. worker 는 쌍거리 벡터를 돌려보내지 않음 (N=10^4 에서 run 당 0.4 GB IPC).
   쌍별 모먼트는 병합 때 X 로 다시 계산 (nei_sweep_merge.py).
4. chunk 를 열 때마다 과제 파일을 다시 읽음 — 구간을 줄이거나 다른 노드로 넘기면 다음 chunk 부터 반영.
5. worker 수 기본값 = 물리 코어 수, run 당 메모리 약 66 N^2 byte 로 상한. BLAS thread 는 1 로 두고 띄울 것.
"""
from __future__ import annotations

import argparse, glob, os, re, socket, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import nei_sweep_v2 as V   # protocol 원본 — 수정하지 않음


def _run(seed):
    X, F0, F1, g0, g1, nit, dm, _dv = V._one_run(seed)
    return X, F0, F1, g0, g1, nit, dm


def physical_cores():
    seen = set()
    try:
        for blk in open("/proc/cpuinfo").read().split("\n\n"):
            f = {}
            for l in blk.splitlines():
                if ":" in l:
                    k, v = l.split(":", 1); f[k.strip()] = v.strip()
            if "core id" in f:
                seen.add((f.get("physical id", "0"), f["core id"]))
    except OSError:
        pass
    return len(seen) or os.cpu_count()


def mem_available():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable:"):
                return int(l.split()[1]) * 1024
    except OSError:
        pass
    return None


def read_tasks(fn, M):
    out = []
    for l in open(fn):
        l = l.split("#", 1)[0].rstrip("\n")
        if not l.strip():
            continue
        if "\t" in l:
            f = [x.strip() for x in l.split("\t")]
            out.append((f[0], int(f[1]) if len(f) > 1 else 0, int(f[2]) if len(f) > 2 else M))
        else:
            out.append((l.strip(), 0, M))
    return out


def name_of(path):
    return os.path.basename(str(path)).rsplit(".", 1)[0]


def seed_of(batch, m):
    return 10_000_000 * batch + 1000 + m


def covered(part_dir, name, batch):
    s = set()
    for f in glob.glob(os.path.join(part_dir, f"{glob.escape(name)}__b{batch}__m*.npz")):
        mm = re.search(r"__m(\d+)-(\d+)\.npz$", f)
        if mm:
            s.update(range(int(mm.group(1)), int(mm.group(2))))
    return s


def plan(m0, m1, K, have):
    """[m0, m1) 에서 저장 안 된 m 을 K 배수 경계로 끊은 chunk 목록."""
    out = []
    for m in range(m0, m1):
        if m in have:
            continue
        if out and out[-1][1] == m and m % K != 0:
            out[-1][1] = m + 1
        else:
            out.append([m, m + 1])
    return [tuple(c) for c in out]


def prep(path, n_max):
    """nei_sweep_v2.analyze 의 앞부분과 같은 순서 · 같은 규칙."""
    G_raw, meta = V.U.load_network(path)
    G = V.U.get_gcc(G_raw)
    N, E = G.number_of_nodes(), G.number_of_edges()
    if N < 20 or N > n_max:
        return N, E, None, None
    w = meta.get("weight_for_nei", None)
    if w is not None and meta.get("dataset_type") == "generic" and V.force_unweighted(path):
        w = None
    Delta = V.shortest_path_matrix(G, weight=w)
    if not np.all(np.isfinite(Delta)):
        return N, E, None, w
    return N, E, Delta, w


def log(a, msg):
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)


def still_assigned(a, path, c0, c1):
    try:
        return any(p == path and m0 <= c0 and c1 <= m1 for p, m0, m1 in read_tasks(a.tasks, a.M))
    except OSError:
        return True


def run_task(a, path, m0, m1):
    name = name_of(path)
    have = covered(a.part_dir, name, a.batch)
    todo = plan(m0, m1, a.chunk, have)
    if not todo:
        return
    N, E, Delta, w = prep(path, a.n_max)
    if Delta is None:
        log(a, f"skip {name}: N={N}, E={E}")
        return
    iu = np.triu_indices(N, 1)
    dv = Delta[iu]
    S_Delta = float((dv ** 2).sum()); s_Delta = float(np.sqrt((dv ** 2).mean()))
    del iu, dv
    wk = a.workers or physical_cores()
    mav = mem_available()
    if mav:
        wk = max(1, min(wk, int(a.mem_frac * mav / (66.0 * N * N))))
    log(a, f"start {name} N={N} E={E} m=[{m0},{m1}) chunks={len(todo)} workers={wk}")

    queue, nxt, inflight, res, t_open = list(todo), [], {}, {}, {}

    def open_next():
        while queue:
            c = queue.pop(0)
            if not still_assigned(a, path, *c):
                log(a, f"  {name} m{c[0]}-{c[1]} 과제에서 빠짐 → 건너뜀")
                continue
            if set(range(*c)) <= covered(a.part_dir, name, a.batch):
                continue
            res[c] = {}; t_open[c] = time.time()
            nxt.extend((c, m) for m in range(*c))
            return True
        return False

    with ProcessPoolExecutor(max_workers=wk, initializer=V._init,
                             initargs=(Delta, a.p, a.max_iter, a.eps, a.gtol)) as ex:
        while True:
            while len(inflight) < wk and (nxt or open_next()):
                c, m = nxt.pop(0)
                inflight[ex.submit(_run, seed_of(a.batch, m))] = (c, m)
            if not inflight:
                break
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for f in done:
                c, m = inflight.pop(f)
                res[c][m] = f.result()
                if len(res[c]) == c[1] - c[0]:
                    save_part(a, path, name, N, E, S_Delta, s_Delta, w, c, res.pop(c), t_open.pop(c), wk)


def save_part(a, path, name, N, E, S_Delta, s_Delta, w, c, outs, t0, wk):
    ms = sorted(outs)
    col = lambda k: np.array([outs[m][k] for m in ms])
    os.makedirs(a.part_dir, exist_ok=True)
    fn = os.path.join(a.part_dir, f"{name}__b{a.batch}__m{c[0]:03d}-{c[1]:03d}.npz")
    tmp = fn[:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp, X=np.stack([outs[m][0] for m in ms]), stress_raw=col(1), stress_pol=col(2),
        g_raw=col(3), g_pol=col(4), n_iter=col(5).astype(int), dmin=col(6),
        m=np.array(ms), seeds=np.array([seed_of(a.batch, m) for m in ms]),
        N=N, E=E, M=a.M, p=a.p, batch=a.batch, max_iter=a.max_iter, eps=a.eps, gtol=a.gtol,
        path=str(path), weighted=w is not None, S_Delta=S_Delta, s_Delta=s_Delta,
        host=socket.gethostname(), workers=wk, secs=time.time() - t0, t_end=time.time())
    os.replace(tmp, fn)
    log(a, f"  {name} m{c[0]}-{c[1]} 저장 ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="줄마다 path<TAB>m0<TAB>m1")
    ap.add_argument("--part-dir", default="artifacts_v2/parts")
    ap.add_argument("-M", type=int, default=500)
    ap.add_argument("-p", type=int, default=2)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--eps", type=float, default=1e-10)
    ap.add_argument("--gtol", type=float, default=1e-12)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--workers", type=int, default=None, help="기본: 물리 코어 수")
    ap.add_argument("--mem-frac", type=float, default=0.8)
    ap.add_argument("--n-max", type=int, default=12000)
    ap.add_argument("--loop", type=int, default=0, help=">0 이면 과제를 다 한 뒤 이 초마다 과제 파일을 다시 읽음")
    a = ap.parse_args()
    log(a, f"host={socket.gethostname()} cores={physical_cores()} M={a.M} chunk={a.chunk} tasks={a.tasks}")
    while True:
        for path, m0, m1 in read_tasks(a.tasks, a.M):
            try:
                run_task(a, path, m0, m1)
            except Exception as e:
                log(a, f"FAIL {name_of(path)}: {type(e).__name__}: {e}")
                traceback.print_exc()
        if a.loop <= 0:
            break
        time.sleep(a.loop)
    log(a, "done")


if __name__ == "__main__":
    main()
