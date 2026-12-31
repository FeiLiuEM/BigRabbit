"""G05 mirror tests: host KV tier capacity sizing and eviction-key semantics.

Stdlib only, no torch: the pure modules are loaded straight from their files so this
runs anywhere python3 does, on any machine:

    python3 tests/mirror/test_g05_hostkv_mirror.py   # exit 0 = all pass, 1 = a failure

Covered here (the dependency-free layers):
  * the auto host-tier budget rule -- the historical 10% / 32 GiB rule, the 64 GiB
    total-RAM gate, the 40%-of-free / 25%-of-total / 64 GiB adaptive terms, the
    raise-only invariant and monotonicity (kvcache/host_budget.py),
  * explicit --prefix-cache-host-gib pass-through (never clamped) and negative
    rejection (the same helper EngineConfig calls),
  * the policy eviction keys that order host-tier eviction within a priority level
    (kvcache/prefix_policy.py).

Not mirror-able by design: the eviction priority *levels* (cold prefix first, then
resume points / active entries, pending restores last; pauses lease-protected) live
in radix_cache.evict_host / _host_eviction behind torch. Their ordering is pinned by
the real-suite CPU test tests/engine/test_host_resume_priority.py, which the
orchestrator runs in the final verification (see report.md).
"""
import importlib.util
import sys
import traceback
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


budget = _load("g05_host_budget", "python/bigrabbit/kvcache/host_budget.py")
policy = _load("g05_prefix_policy", "python/bigrabbit/kvcache/prefix_policy.py")


# ---------------------------------------------------------------- capacity: legacy rule

def test_small_machines_keep_the_legacy_rule():
    """Total RAM at or below 64 GiB: exactly min(10% of available, 32 GiB), as before."""
    for total_gib, avail_gib in [(8, 6), (16, 14), (32, 30), (32, 1), (64, 64),
                                 (64, 60), (64, 8), (8, 0)]:
        want = min(avail_gib * GIB // 10, 32 * GIB)
        got = budget.default_host_budget_bytes(avail_gib * GIB, total_gib * GIB)
        assert got == want, (total_gib, avail_gib, got, want)


def test_unknown_total_keeps_the_legacy_rule():
    """MemTotal unreadable (None): fall back to the historical rule, whatever is free."""
    for avail_gib in (10, 100, 500):
        want = min(avail_gib * GIB // 10, 32 * GIB)
        got = budget.default_host_budget_bytes(avail_gib * GIB, None)
        assert got == want, (avail_gib, got, want)


def test_legacy_cap_is_32gib():
    assert budget.legacy_host_budget_bytes(1024 * GIB) == 32 * GIB
    # A tiny machine with (impossibly) much free memory still caps at 32 GiB.
    assert budget.default_host_budget_bytes(1000 * GIB, 32 * GIB) == 32 * GIB


def test_no_memory_means_no_tier():
    assert budget.default_host_budget_bytes(0, 128 * GIB) == 0
    assert budget.default_host_budget_bytes(0, None) == 0
    assert budget.default_host_budget_bytes(-1, 128 * GIB) == 0  # guarded, never negative


# ---------------------------------------------------------------- capacity: adaptive rule

def test_target_124gib_machine_gets_the_adaptive_budget():
    """The task's target shape: 124 GiB RAM, ~115 GiB free once the model is loaded."""
    total, avail = 124 * GIB, 115 * GIB
    legacy = min(avail // 10, 32 * GIB)                    # 11.5 GiB
    adaptive = min(avail * 2 // 5, total // 4, 64 * GIB)   # min(46, 31, 64) = 31 GiB
    assert legacy == (115 * GIB) // 10
    assert adaptive == 31 * GIB
    got = budget.default_host_budget_bytes(avail, total)
    assert got == adaptive and got > legacy


def test_adaptive_gate_boundary_at_64gib():
    at_gate = budget.default_host_budget_bytes(60 * GIB, 64 * GIB)
    assert at_gate == 6 * GIB  # exactly 64 GiB: legacy rule
    over_gate = budget.default_host_budget_bytes(60 * GIB, 64 * GIB + 1)
    # One byte more RAM: min(40% of 60, 25% of 64+, 64) = 16 GiB, above the 6 GiB legacy.
    assert over_gate == min(60 * GIB * 2 // 5, (64 * GIB + 1) // 4, 64 * GIB) == 16 * GIB


def test_total_share_bounds_the_budget():
    """200 GiB total, 190 free: 40% of free would be 76 GiB, a quarter of RAM is 50."""
    got = budget.default_host_budget_bytes(190 * GIB, 200 * GIB)
    assert got == 50 * GIB


def test_absolute_cap_is_64gib():
    assert budget.default_host_budget_bytes(1000 * GIB, 1024 * GIB) == 64 * GIB


def test_never_below_legacy_and_monotone_in_free_memory():
    for total_gib in (16, 32, 64, 65, 96, 124, 256, 512, 1024):
        total, last = total_gib * GIB, 0
        for free_gib in range(0, 300, 7):
            avail = free_gib * GIB
            got = budget.default_host_budget_bytes(avail, total)
            legacy = min(avail // 10, 32 * GIB)
            assert got >= legacy, (total_gib, free_gib, got, legacy)
            assert got >= last, (total_gib, free_gib, got, last)  # more free => never less
            last = got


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