from types import SimpleNamespace

import pytest
import torch

from bigrabbit.attention import AttnType
from bigrabbit.distributed import set_tp_info, try_get_tp_info
from bigrabbit.kvcache import create_kvcache_pool, resolve_kv_placement, resolve_pool_class
from bigrabbit.models.config import KVCacheGroupSpec


@pytest.fixture
def qsa_model():
    if try_get_tp_info() is None:
        set_tp_info(0, 1)
    group = KVCacheGroupSpec(
        name="full",
        layer_ids=(0,),
        num_kv_heads=2,
        head_dim=128,
        sliding_window=None,
        index_head_dim=128,
        num_index_layers=1,
        index_ratio=4,
        attn_type=AttnType.QSA,
    )
    return SimpleNamespace(
        has_swa_attention=False,
        has_linear_attention=True,
        num_kv_heads=2,
        head_dim=128,
        num_layers=1,
        kv_cache_group_specs=lambda: (group,),
    )


@pytest.mark.parametrize(
    "placement, limit",
    [
        ("overflow", None),
        ("tiered", None),
        ("soft", None),
        ("kv-hybrid", 0),
        ("kv-hybrid", -1),
        ("gpu", 2 * 1024**2),
        ("kv-cpu-offload", 2 * 1024**2),
        ("kv-gpu-first", 2 * 1024**2),
    ],
)
def test_pool_rejects_invalid_placement_or_limit(qsa_model, placement, limit):
    with pytest.raises(ValueError):
        create_kvcache_pool(
            qsa_model,
            num_pages=4,
            page_size=64,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            num_req_slots=2,
            kv_placement=placement,
            kv_soft_limit=limit,
        )


def test_qsa_auto_placement_uses_host_when_enabled(qsa_model):
    pool = resolve_pool_class(qsa_model)
    assert resolve_kv_placement(pool, "auto", None, host_enabled=False) == "gpu"
    assert resolve_kv_placement(pool, "auto", None, host_enabled=True) == "kv-hybrid"


@pytest.mark.parametrize(
    "placement, limit",
    [("auto", 2 * 1024**2), ("kv-hybrid", None), ("kv-cpu-offload", None), ("kv-gpu-first", None)],
)
def test_qsa_rejects_host_requests_when_disabled(qsa_model, placement, limit):
    pool = resolve_pool_class(qsa_model)
    with pytest.raises(ValueError):
        resolve_kv_placement(pool, placement, limit, host_enabled=False)
