"""G05 review-round mirror tests: unified host-tier sizing, per-worker split, eviction
accounting, eviction-key semantics, and container (cgroup) memory-limit awareness.

Stdlib only, no torch: the pure modules are loaded straight from their files, and the
few torch-bound functions that carry review-round logic (prefix_store.host_budget_bytes,
CacheManager._make_host_room/_evict_host) are extracted with ``ast`` and run against
mocks, so this runs anywhere python3 does, on any machine:

    python3 tests/mirror/test_g05_hostkv_mirror.py   # exit 0 = all pass, 1 = a failure

Covered here:
  * the auto host-tier budget rule -- one formula on every machine (no 64 GiB gate,
    no legacy floor): min(40% of free-after-load, 25% of total RAM, 64 GiB), the cap
    boundaries, monotonicity, and the host-wide -> per-worker division (host_budget.py)
  * the real host_budget_bytes wrapper: division by the TP worker count, the MIN
    reduction across ranks, and the explicit value passing through untouched
    (prefix_store.py, extracted + mocked torch)
  * cgroup v2 memory detection shared with the benchmark: the pure content parser
    (max/unparseable -> fallback, headroom, current>limit floor) and the file wrapper
    (missing files -> fallback) in utils/misc.py, the clamp-to-limit figures in
    host_budget.py, and the wrapper end-to-end inside a container limit
    (PR #32 round 3: the engine must honor cgroup limits, not the host's meminfo)
  * eviction accounting: the evicted bytes counter must include what the release step
    -- not the unlink -- gives back, including deferred releases (cache.py methods
    extracted + mocked; PR #32 review: the old in-_evict_host sampling missed the
    evicted KV payload held by unlinked nodes' host-copy references)
  * the policy eviction keys that order host-tier eviction within a priority level
    (kvcache/prefix_policy.py)

Not mirror-able by design: the eviction priority *levels* (cold prefix first, then
resume points / active entries, pending restores last; pauses lease-protected) live
in radix_cache.evict_host / _host_eviction behind torch. Their ordering is pinned by
the real-suite CPU test tests/engine/test_host_resume_priority.py, which the
orchestrator runs in the final verification (see report.md). The lease_park eviction
accounting follows the same evict-then-release sampling as _make_host_room (covered
there); its lease/reserve machinery needs torch and is left to the real suite.
"""
import ast
import importlib.util
import sys
import tempfile
import traceback
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _function_node(rel: str, class_name: str | None, name: str):
    """The ast node of one function of a class (or of the module), without executing
    the module's heavy imports."""
    tree = ast.parse((ROOT / rel).read_text())
    scope = tree
    if class_name is not None:
        scope = next(n for n in ast.walk(tree)
                     if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next((n for n in ast.walk(scope)
                 if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if node is None:
        raise RuntimeError(f"{rel}: function {name!r} not found")
    return node


def _run_function(node, rel: str, ns: dict):
    """Exec one function node into ``ns`` (its globals) and return the function."""
    mod = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, rel, "exec"), ns)
    return ns[node.name]


budget = _load("g05_host_budget", "python/bigrabbit/kvcache/host_budget.py")
policy = _load("g05_prefix_policy", "python/bigrabbit/kvcache/prefix_policy.py")
utils_misc = _load("g05_utils_misc", "python/bigrabbit/utils/misc.py")


# ---------------------------------------------------------------- capacity: the unified formula

def test_small_machines_get_the_unified_formula():
    """No 64 GiB gate anymore: a 32 GiB machine gets min(40% of free, 25% of RAM, 64 GiB).
    24 GiB free, 32 GiB total -> min(9.6, 8, 64) = 8 GiB (the old rule gave 2.4)."""
    got = budget.default_host_budget_bytes(24 * GIB, 32 * GIB)
    assert got == 8 * GIB, got
    # An 8 GiB machine with 6 free: min(2.4, 2, 64) = 2 GiB.
    assert budget.default_host_budget_bytes(6 * GIB, 8 * GIB) == 2 * GIB


def test_free_share_bounds_the_budget():
    """Plenty of RAM, modest free memory: 40% of free binds first.
    1 TiB total, 100 GiB free -> min(40, 256, 64) = 40 GiB."""
    assert budget.default_host_budget_bytes(100 * GIB, 1024 * GIB) == 40 * GIB


def test_total_share_bounds_the_budget():
    """200 GiB total, 190 free: 40% of free would be 76 GiB, a quarter of RAM is 50."""
    assert budget.default_host_budget_bytes(190 * GIB, 200 * GIB) == 50 * GIB


def test_absolute_cap_is_64gib():
    assert budget.default_host_budget_bytes(1000 * GIB, 1024 * GIB) == 64 * GIB
    # Exactly at the cap: 40% of 160 GiB free is exactly 64 GiB.
    assert budget.default_host_budget_bytes(160 * GIB, 1024 * GIB) == 64 * GIB


def test_maintainer_example_128gib_machine():
    """The review's host-wide example: 128 GiB RAM, 50 GiB free after loading ->
    min(20, 32, 64) = 20 GiB for the host."""
    assert budget.default_host_budget_bytes(50 * GIB, 128 * GIB) == 20 * GIB


def test_unreadable_total_drops_only_the_total_term():
    """MemTotal unreadable (None): the 25%-of-RAM term is skipped, the other two bind."""
    assert budget.default_host_budget_bytes(100 * GIB, None) == 40 * GIB
    assert budget.default_host_budget_bytes(1000 * GIB, None) == 64 * GIB


def test_no_memory_means_no_tier():
    assert budget.default_host_budget_bytes(0, 128 * GIB) == 0
    assert budget.default_host_budget_bytes(0, None) == 0
    assert budget.default_host_budget_bytes(-1, 128 * GIB) == 0  # guarded, never negative


def test_monotone_in_free_memory():
    for total_gib in (8, 32, 64, 124, 256, 1024):
        total, last = total_gib * GIB, 0
        for free_gib in range(0, 300, 7):
            got = budget.default_host_budget_bytes(free_gib * GIB, total)
            assert got >= last, (total_gib, free_gib, got, last)  # more free => never less
            last = got


# ---------------------------------------------------------------- capacity: per-worker split

def test_host_budget_is_divided_by_the_worker_count():
    """Host memory is shared: the review's example -- 20 GiB host-wide over 4 TP workers
    is 5 GiB per worker."""
    host = budget.default_host_budget_bytes(50 * GIB, 128 * GIB)
    assert host == 20 * GIB
    assert budget.default_host_budget_bytes(50 * GIB, 128 * GIB, workers=4) == 5 * GIB
    assert budget.default_host_budget_bytes(50 * GIB, 128 * GIB, workers=1) == 20 * GIB


def test_worker_split_floors_at_byte_granularity():
    # The split is integer division of the host-wide bytes: 20 GiB over 3 workers is
    # floor(20 GiB / 3) bytes each -- under the host budget, never over.
    host = budget.default_host_budget_bytes(50 * GIB, 128 * GIB)
    per = budget.default_host_budget_bytes(50 * GIB, 128 * GIB, workers=3)
    assert per == host // 3 and per * 3 <= host
    # A tiny host budget shrinks each worker's share but never goes negative.
    assert budget.default_host_budget_bytes(2 * GIB, 2 * GIB, workers=8) == (GIB // 2) // 8
    assert budget.default_host_budget_bytes(0, 128 * GIB, workers=4) == 0


# ---------------------------------------------------------------- the wrapper: split + MIN reduction

class _FakeTensor:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


def _budget_wrapper_ns(other_ranks=()):
    """Exec the real prefix_store.host_budget_bytes against a fake torch: all_reduce
    takes the MIN of this rank's value and ``other_ranks``."""
    rel = "python/bigrabbit/kvcache/prefix_store.py"

    def all_reduce(tensor, op=None, group=None):
        assert op is not None and group is not None
        tensor.value = min([tensor.value, *other_ranks])

    ns = {
        "torch": SimpleNamespace(tensor=lambda values: _FakeTensor(values[0]),
                                 distributed=SimpleNamespace(
                                     all_reduce=all_reduce,
                                     ReduceOp=SimpleNamespace(MIN="min"))),
        "default_host_budget_bytes": budget.default_host_budget_bytes,
        "clamp_to_cgroup_memory": budget.clamp_to_cgroup_memory,
        "explicit_host_budget_bytes": budget.explicit_host_budget_bytes,
        "mem_available": lambda: ns["__avail__"],
        "mem_total": lambda: ns["__total__"],
        "cgroup_mem_headroom": lambda: ns["__headroom__"],
        "cgroup_mem_limit": lambda: ns["__limit__"],
    }
    ns["__avail__"], ns["__total__"] = 0, 0
    ns["__headroom__"], ns["__limit__"] = None, None
    ns["host_budget_bytes"] = _run_function(_function_node(rel, None, "host_budget_bytes"), rel, ns)
    return ns


def _wrap_config(gib, tp_size):
    return SimpleNamespace(prefix_cache_host_gib=gib,
                           tp_info=SimpleNamespace(size=tp_size))


def test_wrapper_divides_the_auto_budget_by_tp_workers():
    ns = _budget_wrapper_ns()
    ns["__avail__"], ns["__total__"] = 50 * GIB, 128 * GIB
    got = ns["host_budget_bytes"](_wrap_config(None, 4), group=None)
    assert got == 5 * GIB  # (min(20, 32, 64) host) / 4 workers


def test_wrapper_keeps_the_min_reduction_across_ranks():
    """Every rank keeps the same data: the smallest resolved budget wins."""
    ns = _budget_wrapper_ns(other_ranks=(4 * GIB, 6 * GIB))  # two poorer ranks
    ns["__avail__"], ns["__total__"] = 50 * GIB, 128 * GIB
    got = ns["host_budget_bytes"](_wrap_config(None, 4), group="tp-cpu")
    assert got == 4 * GIB  # min(5 GiB local, 4, 6)
    # Same figures with no poorer rank: the MIN changes nothing.
    ns2 = _budget_wrapper_ns(other_ranks=(5 * GIB, 5 * GIB))
    ns2["__avail__"], ns2["__total__"] = 50 * GIB, 128 * GIB
    assert ns2["host_budget_bytes"](_wrap_config(None, 4), group="tp-cpu") == 5 * GIB


def test_wrapper_uses_an_explicit_value_as_given_per_worker():
    """An explicit --prefix-cache-host-gib is per worker: never divided, never clamped."""
    ns = _budget_wrapper_ns(other_ranks=(999 * GIB,))
    got = ns["host_budget_bytes"](_wrap_config(8, 4), group="tp-cpu")
    assert got == 8 * GIB  # the fake other ranks must not drag it down: no reduction path
    ns2 = _budget_wrapper_ns()
    ns2["__avail__"], ns2["__total__"] = 50 * GIB, 128 * GIB
    assert ns2["host_budget_bytes"](_wrap_config(512, 4), group=None) == 512 * GIB


# ---------------------------------------------------------------- container: cgroup limit awareness

def test_cgroup_parser_max_and_unparseable_fall_back():
    """No limit to enforce -> None (callers keep the host's figures): memory.max is
    the literal 'max' (unlimited), or either value is unparseable."""
    parse = utils_misc.parse_cgroup_v2_mem_headroom
    assert parse("max", "123") is None
    assert parse("  max\n", "123") is None
    assert parse("garbage", "123") is None          # unparseable limit
    assert parse("17179869184", "garbage") is None  # unparseable usage
    assert parse("", "0") is None


def test_cgroup_parser_headroom_and_floor():
    """Limit present -> headroom = limit - current, floored at 0 (current > limit)."""
    parse = utils_misc.parse_cgroup_v2_mem_headroom
    assert parse("17179869184", "4294967296") == 17179869184 - 4294967296  # 16g limit, 4g used
    assert parse("17179869184", "17179869184") == 0
    assert parse("17179869184", "99999999999") == 0  # current > limit: floor at 0, never negative


def test_cgroup_wrapper_reads_synthetic_files():
    """The file wrapper on synthetic contents -- the same bytes the benchmark saw
    before the move: 'max' and missing files fall back, a limit gives the headroom."""
    with tempfile.TemporaryDirectory() as d:
        limit, current = Path(d) / "memory.max", Path(d) / "memory.current"
        limit.write_text("17179869184\n")
        current.write_text("4294967296\n")
        assert utils_misc.cgroup_mem_headroom(str(limit), str(current)) == 17179869184 - 4294967296
        assert utils_misc.cgroup_mem_limit(str(limit)) == 17179869184
        limit.write_text("max\n")
        assert utils_misc.cgroup_mem_headroom(str(limit), str(current)) is None
        assert utils_misc.cgroup_mem_limit(str(limit)) is None
        # memory.current missing/unreadable -> fallback (the pre-move benchbw semantics:
        # any read error on either file means "no limit information to enforce")
        limit.write_text("17179869184\n")
        current.unlink()
        assert utils_misc.cgroup_mem_headroom(str(limit), str(current)) is None


def test_cgroup_wrapper_missing_files_fall_back():
    """Non-container host: no cgroup v2 limit files at all -> None, figures untouched."""
    missing = "/nonexistent/memory.max"
    assert utils_misc.cgroup_mem_headroom(missing, missing) is None
    assert utils_misc.cgroup_mem_limit(missing) is None


def test_container_clamp_passes_non_container_figures_through():
    clamp = budget.clamp_to_cgroup_memory
    assert clamp(50 * GIB, 128 * GIB, None, None) == (50 * GIB, 128 * GIB)
    # headroom known but no separate limit figure: only the free term converges
    assert clamp(50 * GIB, 128 * GIB, 14 * GIB, None) == (14 * GIB, 128 * GIB)
    # a limit above the host figures never raises them
    assert clamp(50 * GIB, 128 * GIB, 100 * GIB, 256 * GIB) == (50 * GIB, 128 * GIB)


def test_container_clamp_converges_to_the_limit():
    """128 GiB host, container limit 16 GiB with 2 GiB used: free clamps to the 14 GiB
    headroom, the RAM total clamps to the 16 GiB limit (the addressable RAM)."""
    clamp = budget.clamp_to_cgroup_memory
    assert clamp(100 * GIB, 128 * GIB, 14 * GIB, 16 * GIB) == (14 * GIB, 16 * GIB)


def test_container_budget_end_to_end_16gib_limit():
    """The review's failure shape: 128 GiB host with 100 GiB free budgets 32 GiB --
    which OOMs a 16 GiB container at the startup pinning allocation. With the cgroup
    figures (limit 16 GiB, 2 GiB used -> headroom 14 GiB): min(40% x 14, 25% x 16,
    64) = min(5.6, 4, 64) = 4 GiB, which fits."""
    assert budget.default_host_budget_bytes(100 * GIB, 128 * GIB) == 32 * GIB  # host view
    a, t = budget.clamp_to_cgroup_memory(100 * GIB, 128 * GIB, 14 * GIB, 16 * GIB)
    assert budget.default_host_budget_bytes(a, t) == 4 * GIB


def test_wrapper_container_limit_converges_the_budget():
    """The real host_budget_bytes inside a 16 GiB container: meminfo shows the host
    (100 GiB free, 128 GiB total) but the cgroup clamps to headroom 14 GiB / limit
    16 GiB -> min(5.6, 4, 64) = 4 GiB. Without the container the same figures give
    the unchanged host-wide 32 GiB."""
    ns = _budget_wrapper_ns()
    ns["__avail__"], ns["__total__"] = 100 * GIB, 128 * GIB
    ns["__headroom__"], ns["__limit__"] = 14 * GIB, 16 * GIB
    assert ns["host_budget_bytes"](_wrap_config(None, 1), group=None) == 4 * GIB
    ns2 = _budget_wrapper_ns()
    ns2["__avail__"], ns2["__total__"] = 100 * GIB, 128 * GIB
    assert ns2["host_budget_bytes"](_wrap_config(None, 1), group=None) == 32 * GIB


# ---------------------------------------------------------------- eviction accounting (F1)

def _accounting_mocks():
    """Bind the real CacheManager._make_host_room/_evict_host (extracted, torch-free
    bodies) to mocks of the store, tree, residency and release steps."""
    rel = "python/bigrabbit/engine/cache.py"
    ns = {}
    make_host_room = _run_function(
        _function_node(rel, "CacheManager", "_make_host_room"), rel, ns)
    cache_evict_host = _run_function(
        _function_node(rel, "CacheManager", "_evict_host"), rel, ns)

    store = SimpleNamespace(budget=2000, used=2000)

    def fits(rows, units):
        return store.budget - store.used >= sum(rows) * units

    store.fits = fits
    deferred = []          # what _release defers (page frees flush at the next retire)
    immediate = [640]      # what eviction itself frees synchronously (refs at unlink)

    class _Evicted:
        kv = SimpleNamespace(numel=lambda: 454)

    tree = SimpleNamespace(
        evict_payload=immediate[0],
        released=_Evicted(),
    )

    def tree_evict_host(enough, reach, tiered, restore_targets, active_entries):
        store.used -= tree.evict_payload          # refs dropped during the unlink
        tree.evict_calls = (reach, tiered, restore_targets, active_entries)

    def take_released():
        return tree.released

    tree.evict_host = tree_evict_host
    tree.take_released = take_released

    def release(ev):
        deferred.append(454)                      # the KV payload: refs go at the retire

    def retire_host_pages():
        for size in deferred:
            store.used -= size
        deferred.clear()

    mock = SimpleNamespace(
        host=SimpleNamespace(store=store),
        tree=tree,
        residency=object(),                       # non-None: the cycle retires pages
        stats={"host_evicted_bytes": 0},
        _protect_history=False,
        _residents={},
        _host_restore_targets=lambda: None,
        _release=release,
        _retire_host_pages=retire_host_pages,
    )
    mock._evict_host = types.MethodType(cache_evict_host, mock)
    mock._make_host_room = types.MethodType(make_host_room, mock)
    return mock, store


def test_eviction_counter_includes_the_deferred_release():
    """PR #32 repro shape, scaled: the store is full; eviction unlinks entries whose
    host payload (454) is still referenced by the unlinked nodes and lands only at the
    release/retire step (640 is freed during the unlink itself). The counter must show
    the whole reclaim -- sampling inside _evict_host alone would report 640 and miss
    the 454, exactly the review's 109.8 vs 64.4 / missing-45.4 gap."""
    mock, store = _accounting_mocks()
    mock._make_host_room([100], 1, 2)             # the caller needs 100 bytes of room
    assert mock.stats["host_evicted_bytes"] == 640 + 454
    assert store.used == 2000 - 640 - 454
    reach, tiered, _, _ = mock.tree.evict_calls
    assert reach == 2 and tiered is True          # eviction behavior itself unchanged


def test_eviction_counter_zero_when_no_eviction_happened():
    mock, store = _accounting_mocks()
    store.used = 0                                # room already fits: loop never runs
    mock._make_host_room([100], 1, 2)
    assert mock.stats["host_evicted_bytes"] == 0
    assert store.used == 0


# ---------------------------------------------------------------- capacity: explicit values

def test_explicit_value_is_used_as_given_and_never_clamped():
    assert budget.explicit_host_budget_bytes(0) == 0
    assert budget.explicit_host_budget_bytes(0.5) == GIB // 2
    assert budget.explicit_host_budget_bytes(48) == 48 * GIB
    # Larger than any machine's memory: still not clamped -- the operator asked for it.
    assert budget.explicit_host_budget_bytes(512) == 512 * GIB
    small_machine_default = budget.default_host_budget_bytes(8 * GIB, 124 * GIB)
    assert budget.explicit_host_budget_bytes(512) > small_machine_default


def test_negative_explicit_value_is_rejected():
    try:
        budget.validate_host_gib(-0.5)
    except ValueError as exc:
        assert "--prefix-cache-host-gib" in str(exc)
    else:
        raise AssertionError("negative --prefix-cache-host-gib must raise ValueError")
    budget.validate_host_gib(0)  # 0 disables the tier: valid
    budget.validate_host_gib(64)  # any non-negative value: valid


# ---------------------------------------------------------------- eviction ordering (policy keys)

def _node(tic: int = 0, state_tic: int = 0):
    return SimpleNamespace(tic=tic, state_tic=state_tic)


def test_baseline_policy_evicts_by_last_access():
    """Within one eviction level, the least recently used host copy goes first."""
    base = policy.BaselinePolicy()
    cold, warm, hot = _node(tic=1), _node(tic=5), _node(tic=9)
    order = sorted([hot, cold, warm], key=lambda n: base.eviction_key(n, "host"))
    assert order == [cold, warm, hot]


def test_continuation_policy_states_age_by_their_own_reuse():
    """A checkpoint ages by its last real reuse (state_tic), other kinds by node access."""
    cont = policy.ContinuationPolicy()
    n = _node(tic=1, state_tic=7)
    assert cont.eviction_key(n, "state") == 7
    assert cont.eviction_key(n, "host") == 1
    assert cont.eviction_key(n, "kv") == 1
    assert cont.eviction_key(n, "window") == 1


def test_policies_checkpoint_costs():
    """Host capacity per request differs by policy: continuation keeps two states per round."""
    assert policy.BaselinePolicy().max_prefill_checkpoints == 1
    assert policy.ContinuationPolicy().max_prefill_checkpoints == 2


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
