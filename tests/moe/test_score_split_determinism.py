"""Fix A: a prefill batch carrying a /v1/score request skips the hybrid CPU split
(copy-all), so the score's logits are bitwise deterministic under concurrent cache churn.

The fix lives in ``OffloadMoELayer._prefill_routed`` (python/bigrabbit/layers/moe.py):
``prefill_cpu_split`` picks the CPU's experts from transient GPU-cache residency
(``slot_for_id``, offload_cache.py), and the GGUF CPU kernel differs from the GPU kernel
by a documented <=0.8%/row (tests/moe/test_hybrid_prefill_cpu.py). Under concurrent cache
churn the split of an identical probe could see different residency -> a different
CPU/GPU kernel mix -> a few ULPs of drift in the score's logits. Copy-all (split=None)
runs the single GPU kernel regardless of residency -- the configuration E2(c') proved
bitwise deterministic on real hardware (``--disable-moe-hybrid-prefill-cpu``, max|d|=0).

Verification levels (honest labeling -- this box has no torch and no GPU):

Part 1 -- pure-Python mirror of the split decision and its numerical consequence. Runs
  anywhere (no torch/pytest needed: ``python3 tests/moe/test_score_split_determinism.py``).
  Shows: without the fix a score prefill's output drifts with churn of residency; with the
  fix it is bitwise constant; ordinary traffic's decision is byte-identical to pre-fix.
  This is a logic mirror, NOT a real-kernel run -- the real numerical proof is Part 4.

Part 2 -- source-level guards over the shipped Python (no torch): the gate exists in
  ``_prefill_routed`` and ``prefill_cpu_split`` itself is untouched (the fix bypasses the
  residency read for score batches; it does not delete the read ordinary traffic needs).

Part 3 -- the REAL ``_prefill_routed`` decision with stubbed cache/executor/GEMM (torch,
  CPU-only): a score-carrying batch never consults ``prefill_cpu_split`` and takes the
  copy-all movement (``ensure_experts``), an ordinary batch still consults it and submits
  CPU routes, a mixed batch is batch-level copy-all, and an empty score list does not
  trigger (matching ``gather_score_readout``'s truthiness).

Part 4 -- real-kernel numerical determinism (torch + CUDA; skipped otherwise): through the
  GGUF hybrid cache, the same score prefill under two different residency states yields
  BITWISE identical outputs and zero CPU routes, and equals the copy-all reference; an
  ordinary prefill still splits (no regression for normal traffic). Final GPU-window
  acceptance belongs to the orchestrator.
"""

from __future__ import annotations

import importlib.util
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MOE_SRC = REPO / "python" / "bigrabbit" / "layers" / "moe.py"
CACHE_SRC = REPO / "python" / "bigrabbit" / "moe" / "offload_cache.py"

try:
    import torch
except ImportError:  # dependency-free boxes run Parts 1-2 only
    torch = None

# ---------------------------------------------------------------------------
# Part 1 -- pure-Python mirror of the split decision (no torch)
# ---------------------------------------------------------------------------

# The documented CPU-vs-GPU kernel gap (tests/moe/test_hybrid_prefill_cpu.py: the GGUF CPU
# kernel quantizes activations to 8 bits in its own blocks and order, 0.008 at most). The
# mirror models each route's expert output with a deterministic 0.8% relative offset on the
# CPU kernel so a changed CPU/GPU mix moves the layer output measurably.
CPU_KERNEL_DELTA = 0.008
E, K = 8, 2
ROUTES = [[1, 2], [2, 3]]  # a short chunk: 2 tokens, top_k 2


def _split_for_chunk(routes, resident, has_score, fix_enabled, hybrid=True):
    """Mirror of the decision chain: ``_prefill_routed``'s gate (with Fix A's score_batch
    term) then ``prefill_cpu_split`` (offload_cache.py). Under the black-box tests'
    CPU-cheap costs every miss goes to the CPU, so the split is modeled as "every missing
    (non-resident) routed expert to the CPU". Returns ``(gpu_rows, cpu_rows)`` with -1 for
    the other side's routes, or None for copy-all."""
    if fix_enabled and has_score:
        return None  # Fix A: a score batch never consults the residency-reading split
    if not hybrid:
        return None  # --disable-moe-hybrid-prefill-cpu
    misses = {e for row in routes for e in row} - set(resident)
    if not misses:
        return [list(row) for row in routes], [[] for _ in routes]
    gpu = [[e for e in row if e not in misses] for row in routes]
    cpu = [[e if e in misses else -1 for e in row] for row in routes]
    return gpu, cpu


def _layer_out(routes, weights, split):
    """sum_k w_k * expert_e(x) with each route's expert computed on the GPU kernel or the
    CPU kernel (the latter carrying the documented relative offset)."""
    out = []
    for i, row in enumerate(routes):
        acc = 0.0
        for j, e in enumerate(row):
            base = (e + 1) * weights[i][j]
            on_cpu = split is not None and split[1][i][j] >= 0
            acc += base * (1.0 + CPU_KERNEL_DELTA) if on_cpu else base
        out.append(acc)
    return out


def test_mirror_without_fix_score_drifts_under_churn():
    """Reproduces the instability: without the gate, an identical score probe sees churned
    residency -> a different CPU/GPU mix -> a different output (the few-ULP drift the fix
    removes; the mirror's 0.8% kernel gap stands in for it)."""
    weights = [[0.5, 0.4], [0.3, 0.6]]
    out_cold = _layer_out(ROUTES, weights, _split_for_chunk(ROUTES, set(), True, fix_enabled=False))
    out_warm = _layer_out(ROUTES, weights, _split_for_chunk(ROUTES, {2}, True, fix_enabled=False))
    assert out_cold != out_warm, "mirror must reproduce the churn sensitivity"


def test_mirror_with_fix_score_bitwise_deterministic_under_churn():
    """Fix A's purpose, at logic level: with the gate, a score prefill is copy-all whatever
    the churn -- the two residency states yield bitwise identical outputs."""
    weights = [[0.5, 0.4], [0.3, 0.6]]
    out_cold = _layer_out(ROUTES, weights, _split_for_chunk(ROUTES, set(), True, fix_enabled=True))
    out_warm = _layer_out(ROUTES, weights, _split_for_chunk(ROUTES, {2}, True, fix_enabled=True))
    assert out_cold == out_warm, "a score prefill must be copy-all under any churn"
    # ... and it really is copy-all: the split is never produced, so no route goes to the
    # CPU kernel (every value carries the GPU kernel's plain base, no 1.008 factor).
    assert _split_for_chunk(ROUTES, set(), True, fix_enabled=True) is None
    assert _split_for_chunk(ROUTES, {2}, True, fix_enabled=True) is None


def test_mirror_ordinary_traffic_decision_unchanged_by_fix():
    """No regression for normal traffic: with no score request the fix changes nothing --
    the split decision is identical to the pre-fix one, under both residency states."""
    for resident in (set(), {2}, {1, 2, 3}):
        pre = _split_for_chunk(ROUTES, resident, has_score=False, fix_enabled=False)
        post = _split_for_chunk(ROUTES, resident, has_score=False, fix_enabled=True)
        assert pre == post, f"ordinary split changed for resident={resident}"
    # and the ordinary split is still residency-sensitive (the throughput behavior lives on)
    assert _split_for_chunk(ROUTES, set(), False, True) != \
        _split_for_chunk(ROUTES, {1, 2, 3}, False, True)


# ---------------------------------------------------------------------------
# Part 2 -- source guards over the shipped Python (no torch)
# ---------------------------------------------------------------------------

def test_source_gate_present_in_prefill_routed():
    """_prefill_routed must detect score_token_ids on the batch and gate the
    prefill_cpu_split call on it (the fix must not be silently dropped in a refactor)."""
    src = MOE_SRC.read_text()
    m = re.search(r"def _prefill_routed\(.*", src, re.S)
    assert m, "_prefill_routed not found"
    body = m.group(0)
    assert re.search(r"score_batch\s*=\s*any\(getattr\(r,\s*\"score_token_ids\"", body), \
        "_prefill_routed no longer detects score-carrying batches"
    cond = re.search(r"if \((.*?)\):\s*\n\s*split = cache\.prefill_cpu_split", body, re.S)
    assert cond, "prefill_cpu_split is no longer guarded by a batch-level condition"
    assert "score_batch" in cond.group(1), \
        "prefill_cpu_split is called without the score_batch guard -- score determinism gone"


def test_source_split_itself_untouched():
    """Fix A bypasses the residency read for score batches; it must NOT delete it -- the
    ordinary path still splits on transient residency (throughput behavior by design)."""
    src = CACHE_SRC.read_text()
    m = re.search(r"def prefill_cpu_split\(.*?\n    def ", src, re.S)
    assert m, "prefill_cpu_split not found"
    body = m.group(0)
    assert "self.slot_for_id[layer_id] < 0" in body, \
        "prefill_cpu_split lost its residency read -- ordinary-traffic splitting changed"
    assert "hybrid_prefill_cpu" in body, "the hybrid_prefill_cpu master switch is gone"


# ---------------------------------------------------------------------------
# Part 3 -- the real _prefill_routed decision (torch, CPU-only; stubbed cache)
# ---------------------------------------------------------------------------

def _require_torch():
    if torch is None:
        raise unittest.SkipTest("torch not installed")


class _StubExecutor:
    """Records what the layer hands the CPU executor (submit_rows / decode_sync)."""

    def __init__(self):
        self.submits = []

    def submit_rows(self, layer_id, hidden_states, topk_weights, topk_ids):
        self.submits.append(topk_ids.clone())
        return ("pending", layer_id)

    def decode_sync(self, pending):
        return torch.zeros(64, 16)


class _StubCache:
    """The cache surface _prefill_routed touches, with the split recorder in place of the
    real residency-reading decision (that is the unit under test: whether it is consulted)."""

    def __init__(self):
        self.cache_policy = "fifo"  # not lrfu: the count_decode_routes branch stays out
        self.prefill_overlap = False
        self.prefill_group_size = 0
        self.cache_size = E
        self.cpu_executor = _StubExecutor()
        self.split_calls = []
        self.ensure_calls = []

    def has_resident_prefill_layer(self, layer_id):
        return False

    def prefill_cpu_split(self, layer_id, topk_ids):
        self.split_calls.append(topk_ids.clone())
        # A representative split: route row 0's experts to the CPU, the rest to the GPU
        # (each side holds topk_ids with the other side's routes at -1, as the real one).
        gpu_ids = topk_ids.clone()
        gpu_ids[0].fill_(-1)
        cpu_ids = torch.where(gpu_ids < 0, topk_ids, topk_ids.new_tensor(-1))
        return gpu_ids, cpu_ids

    def ensure_experts(self, layer_id, topk_ids):
        self.ensure_calls.append(layer_id)

    def copy_missing(self):
        pass

    def bank_views(self, layer_id):
        return ()

    def alphas_for_slots(self, layer_id):
        return None


def _run_stub_prefill(reqs):
    """Run the REAL OffloadMoELayer._prefill_routed over a stubbed cache with `reqs`
    (real core.Req objects) as the batch. Returns (stub cache, executor)."""
    import bigrabbit.core as core
    from bigrabbit.core import Batch, Req, SamplingParams
    from bigrabbit.distributed import set_tp_info, try_get_tp_info
    from bigrabbit.layers.moe import OffloadMoELayer
    from types import SimpleNamespace

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    layer = OffloadMoELayer(layer_id=0, num_experts=E, top_k=K, hidden_size=16,
                            intermediate_size=32)
    layer.expert_method = SimpleNamespace(prefill_skips_empty_routes=True, logical_sort=False)
    cache = _StubCache()
    layer.offload_cache = cache
    layer._expert_gemm = lambda c, hidden_states, *a, **kw: torch.zeros(
        hidden_states.shape[0], 16)
    batch = Batch(reqs=reqs, decode_size=0)
    ctx = core.Context(page_size=1)
    saved = core._GLOBAL_CTX
    core._GLOBAL_CTX = ctx
    try:
        x = torch.randn(2, 16)
        w = torch.rand(2, K)
        ids = torch.tensor([[1, 2], [2, 3]], dtype=torch.int32)
        with torch.inference_mode():
            with ctx.forward_batch(batch):
                layer.routed_forward(x, w, ids.clone())
        return cache
    finally:
        core._GLOBAL_CTX = saved


def _make_req(score_token_ids=None):
    from bigrabbit.core import Req, SamplingParams
    return Req(torch.zeros(2, dtype=torch.int32), 0, 0, 1, 0, SamplingParams(), None,
               score_token_ids=score_token_ids)


def test_real_layer_score_batch_skips_split():
    """The real guard: a batch whose request carries score_token_ids never consults
    prefill_cpu_split and takes the copy-all movement (ensure_experts)."""
    _require_torch()
    cache = _run_stub_prefill([_make_req(score_token_ids=[7])])
    assert cache.split_calls == [], "a score batch must not consult prefill_cpu_split"
    assert cache.cpu_executor.submits == [], "a score batch must hand the CPU no routes"
    assert cache.ensure_calls == [0], "a score batch must take the copy-all movement"


def test_real_layer_ordinary_batch_still_splits():
    """No regression for normal traffic: without score_token_ids the split is consulted
    and the CPU routes are submitted, exactly as before the fix."""
    _require_torch()
    cache = _run_stub_prefill([_make_req()])
    assert len(cache.split_calls) == 1, "an ordinary prefill must still consult the split"
    assert len(cache.cpu_executor.submits) == 1, "an ordinary prefill must still submit CPU routes"


def test_real_layer_mixed_batch_is_batch_level_copy_all():
    """Granularity choice, pinned: a mixed batch (score + ordinary prefill) is copy-all as
    a whole -- documented trade-off, batch level is the simple correct choice."""
    _require_torch()
    cache = _run_stub_prefill([_make_req(), _make_req(score_token_ids=[3])])
    assert cache.split_calls == [] and cache.cpu_executor.submits == []
    assert cache.ensure_calls == [0]


def test_real_layer_empty_score_list_does_not_trigger():
    """Consistency with gather_score_readout (engine/score.py): an EMPTY score_token_ids
    list scores nothing, so it must not force copy-all either."""
    _require_torch()
    cache = _run_stub_prefill([_make_req(score_token_ids=[])])
    assert len(cache.split_calls) == 1, "an empty score list is not a score request"
    # An intermediate ChunkedReq carries score_token_ids=None (admission.py) -- same path.
    cache = _run_stub_prefill([_make_req(score_token_ids=None)])
    assert len(cache.split_calls) == 1


# ---------------------------------------------------------------------------
# Part 4 -- real-kernel numerical determinism (torch + CUDA)
# ---------------------------------------------------------------------------

def _hybrid_test_module():
    """Load tests/moe/test_hybrid_prefill_cpu.py by path (it is a pytest module, not a
    package member of `tests`), reusing its verified GGUF hybrid harness."""
    path = REPO / "tests" / "moe" / "test_hybrid_prefill_cpu.py"
    spec = importlib.util.spec_from_file_location("_bbrb_hybrid_prefill_cpu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_prefill_score(hpc, setup, x, weights, ids, resident, score_ids):
    """The harness of test_hybrid_prefill_cpu._prefill, with the batch's request carrying
    (or not carrying) score_token_ids. Returns (output, CPU routes actually taken)."""
    import bigrabbit.core as core
    from bigrabbit.core import Batch, Req, SamplingParams

    cache, layer, cpu, _, _ = setup
    ctx = core.Context(page_size=1, moe_offload_cache=cache)
    saved = core._GLOBAL_CTX
    core._GLOBAL_CTX = ctx
    try:
        req = Req(torch.zeros(len(ids), dtype=torch.int32), 0, 0, 1, 0, SamplingParams(),
                  None, score_token_ids=score_ids)
        batch = Batch(reqs=[req], decode_size=0)
        batch.positions = torch.arange(len(ids), dtype=torch.int32, device=hpc.DEVICE)
        with torch.inference_mode():
            cache.reset()
            if resident:
                cache.ensure_experts(0, torch.tensor([resident], dtype=torch.int32,
                                                      device=hpc.DEVICE))
                cache.copy_missing()
            torch.cuda.synchronize()
            cpu.routes.clear()
            with ctx.forward_batch(batch):
                out = layer.routed_forward(x.to(hpc.DEVICE), weights.to(hpc.DEVICE),
                                           ids.to(hpc.DEVICE, copy=True))
            out = out.float().cpu()
        return out, [r for r in cpu.routes if (r >= 0).any()]
    finally:
        core._GLOBAL_CTX = saved


def test_real_kernel_score_prefill_bitwise_deterministic_under_churn():
    """Fix A's end-to-end claim on real kernels: the same score prefill under two different
    residency states (concurrent-churn simulation) yields BITWISE identical outputs and
    zero CPU routes -- and equals the copy-all reference build's output exactly."""
    _require_torch()
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    hpc = _hybrid_test_module()
    routes = hpc.ROUTES["4tok"]
    used = sorted({e for row in routes for e in row})
    x, weights, ids = hpc._inputs(routes)

    setup = hpc._build("gguf", prefill_cpu=True)
    # Churn state A: nothing resident. Churn state B: every routed expert resident.
    out_a, routes_a = _run_prefill_score(hpc, setup, x, weights, ids, resident=[],
                                         score_ids=[9])
    out_b, routes_b = _run_prefill_score(hpc, setup, x, weights, ids, resident=used,
                                         score_ids=[9])
    assert routes_a == [] and routes_b == [], \
        "a score prefill must hand the CPU no routes under any residency"
    assert torch.equal(out_a, out_b), \
        "score outputs must be bitwise identical under cache churn (Fix A)"

    # The score path IS the copy-all path now: bit-equal to the prefill_cpu=False build.
    off = hpc._build("gguf", prefill_cpu=False)
    out_off, routes_off = _run_prefill_score(hpc, off, x, weights, ids, resident=[],
                                             score_ids=[9])
    assert routes_off == []
    assert torch.equal(out_a, out_off), \
        "a score prefill must equal the copy-everything reference bitwise"


def test_real_kernel_ordinary_prefill_still_splits():
    """No regression for normal traffic at the kernel level: an ordinary short prefill with
    nothing resident still hands its misses to the CPU (the split lives on), and its output
    still matches copy-all within the documented CPU-kernel error."""
    _require_torch()
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    hpc = _hybrid_test_module()
    routes = hpc.ROUTES["4tok"]
    x, weights, ids = hpc._inputs(routes)

    setup = hpc._build("gguf", prefill_cpu=True)
    out, cpu_routes = _run_prefill_score(hpc, setup, x, weights, ids, resident=[],
                                         score_ids=None)
    assert len(cpu_routes) == 1, "an ordinary prefill must still split"
    off = hpc._build("gguf", prefill_cpu=False)
    copy_all, _ = _run_prefill_score(hpc, off, x, weights, ids, resident=[], score_ids=None)
    assert hpc._rel(out, copy_all) < hpc.SPLIT_REL_ERR


def main() -> None:
    skipped = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except unittest.SkipTest as exc:
                skipped += 1
                print(f"SKIP {name}: {exc}")
    print(f"all score-split determinism checks passed ({skipped} skipped)")


if __name__ == "__main__":
    main()
