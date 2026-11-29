#!/usr/bin/env python3
"""nei_sweep_chunk_gpu.py — nei_sweep_chunk 과 같은 과제 · 같은 part 형식, 평가만 GPU.

nei_sweep_chunk.py 의 과제 읽기 · chunk 계획 · part 저장 · resume 논리를 그대로
import 해서 쓴다. 바뀌는 것은 두 곳뿐이다.

  1. worker 가 nei_gpu._init 으로 뜨고 device 를 하나씩 배정받는다.
     GPU 하나에 worker 를 --per-gpu 개까지 올린다. 평가가 bandwidth bound 라
     PCIe 전송과 scipy 쪽 CPU 구간이 서로 겹쳐 2~3 개까지는 거의 선형으로 붙는다.
  2. run 이 nei_gpu.one_run 으로 간다. 반환 순서는 원본 _run 과 같다.

start method 는 spawn 을 쓴다. fork 된 child 에서는 CUDA context 를 못 만든다.
Delta 가 worker 마다 pickle 로 한 번 건너가므로 N=8000 이면 worker 당 약 0.5 GB 다.

CPU 제한: worker 하나가 코어 하나를 쓴다 (scipy L-BFGS-B 의 bookkeeping).
taskset 으로 허용 범위에 묶고 --per-gpu 로 총 worker 수를 범위 안에 둘 것.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]

import numpy as np

import nei_sweep_chunk as C          # 과제 · chunk · part 논리 원본
import nei_gpu as GP


def _slot_index():
    """worker 고유 번호. pool 이 worker 를 교체해도 새 번호를 받는다."""
    try:
        return mp.current_process()._identity[0] - 1
    except (AttributeError, IndexError):
        return os.getpid()


def _init_worker(Delta, p, max_iter, eps, gtol, slots):
    """worker 번호로 device 를 정한다. 큐를 쓰면 교체 worker 가 빈 큐에서 막힌다."""
    dev = slots[_slot_index() % len(slots)]
    if dev != "cpu":
        import torch
        torch.set_num_threads(1)
        torch.cuda.set_device(dev)
    GP._init(Delta, p, max_iter, eps, gtol, device=dev)


def _run(seed):
    return GP.one_run(seed)


def detect_devices(spec, per_gpu):
    """--devices auto 면 별도 process 로 GPU 수를 센다 (부모는 CUDA 를 건드리지 않는다)."""
    if spec != "auto":
        return GP.pick_devices(spec)
    out = subprocess.run(
        [sys.executable, "-c", "import torch;print(torch.cuda.device_count())"],
        capture_output=True, text=True)
    try:
        k = int(out.stdout.strip())
    except ValueError:
        k = 0
    if not k:
        print("GPU 없음 → CPU 평가기로 내려감", flush=True)
        return ["cpu"]
    return [f"cuda:{i}" for i in range(k)]


def run_task(a, path, m0, m1, devices):
    name = C.name_of(path)
    have = C.covered(a.part_dir, name, a.batch)
    todo = C.plan(m0, m1, a.chunk, have)
    if not todo:
        return
    N, E, Delta, w = C.prep(path, a.n_max)
    if Delta is None:
        C.log(a, f"skip {name}: N={N}, E={E}")
        return
    iu = np.triu_indices(N, 1)
    dv = Delta[iu]
    S_Delta = float((dv ** 2).sum())
    s_Delta = float(np.sqrt((dv ** 2).mean()))
    del iu, dv

    slots = [d for d in devices for _ in range(a.per_gpu)]
    if a.workers:
        slots = slots[:a.workers]
    wk = len(slots)
    C.log(a, f"start {name} N={N} E={E} m=[{m0},{m1}) chunks={len(todo)} "
             f"workers={wk} devices={','.join(devices)}")

    ctx = mp.get_context("spawn")
    queue, nxt, inflight, res, t_open = list(todo), [], {}, {}, {}

    def open_next():
        while queue:
            c = queue.pop(0)
            if not C.still_assigned(a, path, *c):
                C.log(a, f"  {name} m{c[0]}-{c[1]} 과제에서 빠짐 → 건너뜀")
                continue
            if set(range(*c)) <= C.covered(a.part_dir, name, a.batch):
                continue
            res[c] = {}; t_open[c] = time.time()
            nxt.extend((c, m) for m in range(*c))
            return True
        return False

    with ProcessPoolExecutor(max_workers=wk, mp_context=ctx,
                             initializer=_init_worker,
                             initargs=(Delta, a.p, a.max_iter, a.eps, a.gtol, slots)) as ex:
        while True:
            while len(inflight) < wk and (nxt or open_next()):
                c, m = nxt.pop(0)
                inflight[ex.submit(_run, C.seed_of(a.batch, m))] = (c, m)
            if not inflight:
                break
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for f in done:
                c, m = inflight.pop(f)
                res[c][m] = f.result()
                if len(res[c]) == c[1] - c[0]:
                    C.save_part(a, path, name, N, E, S_Delta, s_Delta, w,
                                c, res.pop(c), t_open.pop(c), wk)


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
    ap.add_argument("--devices", default="auto", help="auto | cpu | cuda:0,cuda:1")
    ap.add_argument("--per-gpu", type=int, default=2, help="GPU 하나에 올릴 worker 수")
    ap.add_argument("--workers", type=int, default=None, help="총 worker 상한 (CPU 제한용)")
    ap.add_argument("--n-max", type=int, default=12000)
    ap.add_argument("--loop", type=int, default=0)
    a = ap.parse_args()

    devices = detect_devices(a.devices, a.per_gpu)
    C.log(a, f"host={socket.gethostname()} devices={','.join(devices)} "
             f"per_gpu={a.per_gpu} M={a.M} chunk={a.chunk} tasks={a.tasks}")
    while True:
        for path, m0, m1 in C.read_tasks(a.tasks, a.M):
            try:
                run_task(a, path, m0, m1, devices)
            except Exception as e:
                C.log(a, f"FAIL {C.name_of(path)}: {type(e).__name__}: {e}")
                traceback.print_exc()
        if a.loop <= 0:
            break
        time.sleep(a.loop)
    C.log(a, "done")


if __name__ == "__main__":
    main()
