import io
from types import SimpleNamespace

import pytest

from bigrabbit.kvcache.prefix_store import host_budget_bytes

GIB = 1 << 30


@pytest.mark.parametrize("limit,used,workers,host_gib,expected", [
    (16 * GIB, 2, 1, None, 4 * GIB),
    (16 * GIB, 15, 2, None, GIB // 5),
    (16 * GIB, 16, 1, None, 0),
    ((1 << 63) - 4096, 2, 1, None, 32 * GIB),
    (16 * GIB, 2, 2, 3, 3 * GIB),
    (16 * GIB, 2, 1, 0, 0),
])
def test_host_budget_cgroup_v1(monkeypatch, limit, used, workers, host_gib, expected):
    files = {
        "/proc/meminfo": "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes": f"{limit}\n",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes": f"{used * GIB}\n",
    }
    real_open = open

    def open_file(path, *args, **kwargs):
        if str(path) in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"):
            raise FileNotFoundError(path)
        if str(path) in files:
            return io.StringIO(files[str(path)])
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", open_file)
    monkeypatch.setattr(io, "open", open_file)
    config = SimpleNamespace(prefix_cache_host_gib=host_gib, tp_info=SimpleNamespace(size=workers))
    assert host_budget_bytes(config) == expected
