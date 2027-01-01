from __future__ import annotations


def call_if_main(name: str = "__main__", discard: bool | None = None):
    """Decorator to ensure a function will call when the script is run as main."""
    if name != "__main__":
        discard = False if discard is None else discard
        if discard:
            return lambda _: None
        else:
            return lambda f: f
    else:
        discard = True if discard is None else discard
        if discard:
            return lambda f: (f() or True) and None
        else:
            return lambda f: (f() and None) or f


def div_even(a: int, b: int, allow_replicate: bool = False) -> int:
    """Divides two integers. If allow_replicate=True, allows b > a when b % a == 0, returning 1."""
    if allow_replicate and b > a:
        assert b % a == 0, f"{b = } must be divisible by {a = } for KV head replication"
        return 1
    assert a % b == 0, f"{a = } must be divisible by {b = }"
    return a // b


def div_ceil(a: int, b: int) -> int:
    """Divides two integers, rounding up"""
    return (a + b - 1) // b


def align_ceil(a: int, b: int) -> int:
    """Aligns a to the next multiple of b"""
    return div_ceil(a, b) * b


def align_down(a: int, b: int) -> int:
    """Aligns a to the previous multiple of b"""
    return (a // b) * b


def _meminfo_bytes(field: str) -> int | None:
    """One /proc/meminfo field in bytes; None without /proc."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def mem_available() -> int | None:
    """Host bytes the kernel reports available (MemAvailable, reclaimable cache included);
    None without /proc."""
    return _meminfo_bytes("MemAvailable")


def mem_total() -> int | None:
    """Host bytes the kernel reports as total RAM (MemTotal); None without /proc. Inside a
    memory-limited container both this and mem_available() show the host's figures unless
    the runtime virtualizes /proc/meminfo; clamp them with the cgroup figures below
    (cgroup_mem_headroom / cgroup_mem_limit) where the container's limit must be honored."""
    return _meminfo_bytes("MemTotal")


# cgroup v2 memory accounting of this process's cgroup. Shared by the benchmark
# (br bench bw sizes its scratch buffers inside the limit) and the engine's host KV
# budget (the startup pinning allocation must fit the container, not the host).
_CGROUP_V2_MEMORY_MAX = "/sys/fs/cgroup/memory.max"
_CGROUP_V2_MEMORY_CURRENT = "/sys/fs/cgroup/memory.current"


def parse_cgroup_v2_mem_headroom(limit_text: str, current_text: str) -> int | None:
    """Pure parse of the cgroup v2 ``memory.max`` / ``memory.current`` file contents:
    the bytes still allocatable under the limit, or None when there is no limit to
    enforce -- ``memory.max`` holds the literal ``max`` (unlimited), or either value
    is unparseable. ``current > limit`` clamps to 0, never negative."""
    raw = limit_text.strip()
    if raw == "max":
        return None
    try:
        limit = int(raw)
        used = int(current_text.strip())
    except ValueError:
        return None
    return max(0, limit - used)


def cgroup_mem_headroom(limit_path: str = _CGROUP_V2_MEMORY_MAX,
                        current_path: str = _CGROUP_V2_MEMORY_CURRENT) -> int | None:
    """Free bytes under this process's cgroup v2 memory limit (limit minus current
    usage, floored at 0), or None if there is none: file missing/unreadable, ``max``
    (unlimited) or unparseable content. Callers fall back to the host's figures."""
    try:
        with open(limit_path) as f:
            limit_text = f.read()
        if limit_text.strip() == "max":
            return None
        with open(current_path) as f:
            current_text = f.read()
    except OSError:
        return None
    return parse_cgroup_v2_mem_headroom(limit_text, current_text)


def cgroup_mem_limit(limit_path: str = _CGROUP_V2_MEMORY_MAX) -> int | None:
    """The cgroup v2 memory limit in bytes, or None exactly like cgroup_mem_headroom
    (no limit file, unreadable, ``max`` or unparseable)."""
    try:
        with open(limit_path) as f:
            raw = f.read().strip()
    except OSError:
        return None
    if raw == "max":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def mem_GB(size: int) -> str:
    """Format a byte count as a human-readable GiB string for logs."""
    return f"{size / (1024**3):.2f} GiB"


class Unset:
    pass


UNSET = Unset()
