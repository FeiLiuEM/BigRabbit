from types import SimpleNamespace

import torch

from bigrabbit.core import SamplingParams
from bigrabbit.engine.cache import CacheManager


def test_recomputed_answer_does_not_extend_input_capture():
    cache = CacheManager(
        num_pages=16,
        page_size=64,
        page_table=torch.empty((2, 512), dtype=torch.int32),
        type="radix",
        policy="continuation",
        linear_state_pool=SimpleNamespace(check_page_size=lambda page_size: None),
    )
    req = SimpleNamespace(prompt_len=129, input_len=212, sampling_params=SamplingParams())
    handle = SimpleNamespace(cached_len=128, matched_len=128)
    captures = cache.plan_captures(req, handle)
    assert [capture.target for capture in captures if capture.purpose == "input"] == [128]
