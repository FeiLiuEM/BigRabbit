from types import SimpleNamespace

import pytest
import torch

from bigrabbit.engine.engine import Engine


def can_recover(error, denied=None, tp=1):
    config = SimpleNamespace(tp_info=SimpleNamespace(size=tp))
    arena = None if denied is None else SimpleNamespace(denied=denied)
    engine = SimpleNamespace(config=config, prefill_arena=arena)
    return Engine.can_recover_oom(engine, error)


@pytest.mark.parametrize("error, denied", [
    (torch.OutOfMemoryError(), None),
    (MemoryError("CUDA out of memory. Tried to allocate 64.00 GiB. "
                 "GPU 0 has a total capacity of 23.52 GiB ..."), False),
    (MemoryError(), True),
])
def test_gpu_oom_recovery_requires_single_rank(error, denied):
    assert can_recover(error, denied)
    assert not can_recover(error, denied, tp=2)


@pytest.mark.parametrize("error", [
    MemoryError(),
    MemoryError("Cannot allocate host memory"),
    MemoryError("Cannot allocate host memory for CUDA transfer"),
    RuntimeError("CUDA error: invalid device ordinal"),
])
def test_unrelated_errors_are_not_recoverable(error):
    assert not can_recover(error)


def test_nested_gpu_oom_is_not_recoverable():
    error = torch.OutOfMemoryError()
    assert can_recover(error)
    error.__context__ = torch.OutOfMemoryError()
    assert not can_recover(error)
