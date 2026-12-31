"""How much pinned host memory the host KV tier gets when the operator did not say.

Stdlib only on purpose: the sizing rule is a pure function of the machine's memory
figures, so it stays unit-testable without torch (see tests/mirror). ``prefix_store``
wraps these functions with the ``/proc`` reads and the TP-rank agreement.
"""
from __future__ import annotations

GIB = 1 << 30

# The historical auto rule, kept as the floor every machine gets: 10% of the host
# memory available once the model, expert banks and host tables are loaded, at most
# 32 GiB. Machines at or below ADAPTIVE_MIN_TOTAL_BYTES keep exactly this rule.
LEGACY_SHARE_PERCENT = 10
LEGACY_CAP_BYTES = 32 * GIB

# Above this total RAM the auto budget may rise, concept for concept like a serving
# stack that parks whole conversations in RAM: a share of the memory that is free
# after the model is loaded, bounded by a share of the machine's RAM (co-located
# services keep their quarter) and by an absolute ceiling (the tier is one pinned
# allocation at startup). The rule only ever raises: whatever it cannot show above
# the historical rule is left to it, so small machines, RAM-filled machines,
# unreadable figures and every explicit --prefix-cache-host-gib behave as before.
ADAPTIVE_MIN_TOTAL_BYTES = 64 * GIB
ADAPTIVE_SHARE_OF_FREE_NUM = 2  # 40% of the memory free after loading
ADAPTIVE_SHARE_OF_FREE_DEN = 5
ADAPTIVE_SHARE_OF_TOTAL_DEN = 4  # never more than a quarter of the machine's RAM
ADAPTIVE_CAP_BYTES = 64 * GIB


def legacy_host_budget_bytes(available: int) -> int:
    """The historical auto rule: 10% of ``available`` bytes, at most 32 GiB."""
    return min(max(available, 0) // LEGACY_SHARE_PERCENT, LEGACY_CAP_BYTES)


def default_host_budget_bytes(available: int, total: int | None = None) -> int:
    """The auto host-tier budget for one worker, from the host's memory figures.

    ``available``: bytes the kernel reports free once the model is loaded
    (MemAvailable, reclaimable cache included). ``total``: bytes of RAM the machine
    has (MemTotal); ``None`` (unreadable) keeps the historical rule. On machines
    above ``ADAPTIVE_MIN_TOTAL_BYTES`` the budget rises up to 40% of ``available``
    and 25% of ``total``, at most ``ADAPTIVE_CAP_BYTES``; it never falls below the
    historical rule.
    """
    legacy = legacy_host_budget_bytes(available)
    if total is None or total <= ADAPTIVE_MIN_TOTAL_BYTES:
        return legacy
    adaptive = min((max(available, 0) * ADAPTIVE_SHARE_OF_FREE_NUM) // ADAPTIVE_SHARE_OF_FREE_DEN,
                   total // ADAPTIVE_SHARE_OF_TOTAL_DEN, ADAPTIVE_CAP_BYTES)
    return max(legacy, adaptive)


def explicit_host_budget_bytes(gib: float) -> int:
    """An explicit ``--prefix-cache-host-gib``, used as given and never clamped to
    the auto rule; EngineConfig rejects negative values when it validates."""
    return int(gib * GIB)


def validate_host_gib(value: float) -> None:
    """Reject a negative ``--prefix-cache-host-gib``; 0 disables the host tier."""
    if value < 0:
        raise ValueError(f"--prefix-cache-host-gib must be >= 0, got {value}")