"""The worker pool of the CPU experts with and without spinning: equal results, sleeping workers, a fixed place.

BIGRABBIT_CPU_MOE_SPIN is read at import, so every pool runs in a process of its own."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

import pytest
import torch

from bigrabbit.moe.expert_format import ExpertLayout, ExpertMath, GgufExpertState, bind_expert_method

from .test_cpu_moe import _make_cache
from .test_hybrid_prefill_cpu import SPLIT_REL_ERR, E, H, I, K, _gguf_banks, _gguf_reference, _rel

CORES = len(os.sched_getaffinity(0)) // 2 if os.path.exists("/proc/self/schedstat") else 0
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(CORES < 4, reason="needs four physical cores and thread times in /proc"),
]


def _with_spin(monkeypatch, spin, work, *args):
    monkeypatch.setenv("BIGRABBIT_CPU_MOE_SPIN", spin)
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as process:
        return process.submit(work, *args).result()


def _prefill_inputs():
    """200 rows each: all on one expert, on two, all but one row on one expert, and a single route in all."""
    rows, gen = 200, torch.Generator().manual_seed(1)
    ids = torch.full((4, rows, K), -1, dtype=torch.int32)
    ids[0, :, 0] = 3
    ids[1] = torch.tensor([3, 5])
    ids[2, :, 0] = 3
    ids[2, -1, 0] = 6
    ids[3, 0, 0] = 2
    return torch.randn(rows, H, generator=gen).bfloat16(), torch.rand(rows, K, generator=gen) * 0.6 + 0.2, ids


def _prefill_outputs(threads):
    from bigrabbit.moe.cpu_executor import CpuMoeExecutor

    device, math = torch.device("cuda"), ExpertMath()
    banks, *_ = _gguf_banks(torch.Generator().manual_seed(0))
    cache = SimpleNamespace(quant_format="gguf", bank_sources={name: [bank.pin_memory()] for name, bank in banks.items()},
                            host_shared={}, num_layers=1, num_experts=E, decode_target="cpu", cpu_executor=None)
    method = bind_expert_method(math, ExpertLayout("gguf", H, I, E), GgufExpertState(((8, 8),), H, I),
                                device=device, backend="hybrid")
    pool = CpuMoeExecutor(cache, top_k=K, math=math, num_threads=threads, max_tokens=64, device=device, expert_method=method)
    x, weights, ids = _prefill_inputs()
    out = [pool.decode_sync(pool.submit_rows(0, x.to(device), weights.to(device), chunk.to(device)))[:len(x)]
           for _ in range(5) for chunk in ids]
    return torch.stack(out).float().cpu()


def test_grouped_prefill_is_the_same_for_every_pool(monkeypatch):
    """One worker computes everything, or most of the workers find nothing to do."""
    alone = _with_spin(monkeypatch, "1", _prefill_outputs, 1)
    _, gate_up, down = _gguf_banks(torch.Generator().manual_seed(0))
    x, weights, chunks = _prefill_inputs()
    for out, ids in zip(alone, chunks):
        used = (ids >= 0).any(1)
        assert _rel(out[used], _gguf_reference(x, weights * (ids >= 0), ids, gate_up, down)[used]) < SPLIT_REL_ERR
        assert not out[~used].any()
    for spin in "10":
        assert torch.equal(_with_spin(monkeypatch, spin, _prefill_outputs, CORES), alone), f"{CORES} threads, spin {spin}"


def _workers():
    """The threads bound to one core, with that core."""
    found = {}
    for tid in map(int, os.listdir("/proc/self/task")):
        cores = os.sched_getaffinity(tid)
        if len(cores) == 1:
            found[tid] = cores.pop()
    return found


def _awake(tid):
    """Seconds that a thread was running or waiting for a CPU."""
    with open(f"/proc/self/task/{tid}/schedstat") as f:
        running, waiting, _ = map(int, f.read().split())
    return (running + waiting) / 1e9


def _awake_shares():
    """Awake time over wall time: of the other workers in tasks whose last piece took long, and of all workers at rest.

    Every worker shares its core with a busy process. The slow one has the lowest priority and gets almost no CPU time."""
    from bigrabbit.moe.cpu_executor import CpuMoeExecutor

    hidden, device = 2048, torch.device("cuda")
    pool = CpuMoeExecutor(_make_cache(1, 4, hidden, 1024), top_k=1, math=ExpertMath(), num_threads=4, max_tokens=64, device=device)
    x = torch.randn(64, hidden, device=device).bfloat16()
    weights, ids = torch.ones(64, 1, device=device), torch.ones(64, 1, device=device, dtype=torch.int32)
    slow, *others = workers = _workers()
    os.sched_setscheduler(slow, os.SCHED_IDLE, os.sched_param(0))
    loop = "import os, sys\nos.sched_setaffinity(0, [int(sys.argv[1])])\nwhile True: pass"
    busy = [subprocess.Popen([sys.executable, "-c", loop, str(core)]) for core in _workers().values()]
    waiting = []
    try:
        for _ in range(40):
            before, start = [_awake(t) for t in others], time.perf_counter()
            pool.decode_sync(pool.submit_rows(0, x, weights, ids))
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
            if wall > 0.3:
                waiting.append(max(_awake(t) - b for t, b in zip(others, before)) / wall)
                if len(waiting) == 5:
                    break
    finally:
        for process in busy:
            process.kill()
    time.sleep(0.5)
    before = [_awake(t) for t in workers]
    time.sleep(1)
    return waiting, max(_awake(t) - b for t, b in zip(workers, before))


def test_workers_without_work_sleep(monkeypatch):
    waiting, resting = _with_spin(monkeypatch, "0", _awake_shares)
    assert resting < 0.05
    if not waiting:
        pytest.skip("the slow worker never held up a task")
    assert max(waiting) < 0.5, f"awake for these shares of the task: {waiting}"


def _coordinator_moves(rounds):
    """How often the thread that hands out the tasks changed its core. It is awake far longer than any worker."""
    from bigrabbit.moe.cpu_executor import CpuMoeExecutor

    hidden, device = 2048, torch.device("cuda")
    pool = CpuMoeExecutor(_make_cache(1, 4, hidden, 1024), top_k=1, math=ExpertMath(), num_threads=0, max_tokens=64, device=device)
    x = torch.randn(64, hidden, device=device).bfloat16()
    weights, ids = torch.ones(64, 1, device=device), torch.ones(64, 1, device=device, dtype=torch.int32)
    before = {tid: _awake(tid) for tid in _workers()}
    places = []
    for _ in range(rounds + 1):
        pool.decode_sync(pool.submit_rows(0, x, weights, ids))
        torch.cuda.synchronize()
        places.append({tid: os.sched_getaffinity(tid) for tid in before})
        time.sleep(0.01)
    coordinator = max(before, key=lambda tid: _awake(tid) - before[tid])
    return sum(old[coordinator] != new[coordinator] for old, new in zip(places, places[1:]))


def test_the_coordinator_keeps_its_core(monkeypatch):
    """A process that takes its core may move it now and then."""
    moves = _with_spin(monkeypatch, "0", _coordinator_moves, 100)
    assert moves < 20, f"{moves} moves in 100 rounds"
