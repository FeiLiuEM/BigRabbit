from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from bigrabbit.models import ModelConfig

from .base import BaseKVCachePool

# "radix" shares committed prefixes across requests; "naive" never shares.
CACHE_TYPES = ("naive", "radix")


def resolve_pool_class(model_config: ModelConfig) -> type[BaseKVCachePool]:
    """attn_type -> KV pool family, the dispatch shared by ``create_kv_pool`` and the
    engine's pre-pool sizing calls (the classmethod cost/solve surface). Driven by the
    group-spec walk (same source as the backend capability matrix); a duck-typed test
    config without it gets the plain MHA family."""
    from bigrabbit.attention import AttnType

    specs_fn = getattr(model_config, "kv_cache_group_specs", None)
    types = {spec.attn_type for spec in specs_fn()} if specs_fn else set()
    if AttnType.DSV4 in types:
        from .dsv4_paged_pool import DSV4PagedKVCache

        return DSV4PagedKVCache
    if AttnType.SWA in types:
        from .hybrid_swa_pool import HybridSWAKVCache

        return HybridSWAKVCache
    if AttnType.QSA in types:
        from .qsa_pool import QSAKVCache

        return QSAKVCache
    if AttnType.MLA_QSA in types:
        from .qsa_pool import MLAQSAKVCache

        return MLAQSAKVCache
    from .mha_pool import MHAKVCache

    return MHAKVCache


def resolve_kv_placement(pool_cls: type[BaseKVCachePool], placement: str,
                         limit: int | None, *, host_enabled: bool = True) -> str:
    """Resolve auto against the pool's preference and validate the effective placement."""
    from .residency import HOST_PLACEMENTS

    if placement == "auto":
        placement = pool_cls.kv_placements[0] if host_enabled else "gpu"
    if placement not in pool_cls.kv_placements:
        raise ValueError(f"{pool_cls.__name__} does not support --kv-placement {placement}")
    if limit is not None:
        if placement != "kv-hybrid":
            raise ValueError("--kv-soft-limit requires kv-hybrid placement")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("--kv-soft-limit must be positive")
    if placement in HOST_PLACEMENTS and not host_enabled:
        raise ValueError(f"--kv-placement {placement} requires a nonzero host cache budget (--prefix-cache-host-gib)")
    return placement


def create_kv_pool(config, num_pages: int, device: torch.device, dtype: torch.dtype,
                   runtime, *, pool_cls: type[BaseKVCachePool] | None = None, draft_window=None):
    """Build the engine's KV pool for ``num_pages`` USABLE pages (the dummy page and every
    secondary tier -- window pool, index slab, state rings -- are derived here or inside
    the pool). Single factory entry for all pool families, DSV4 included. A shared
    ``runtime`` backs pools that declare shared-runtime storage; ``draft_window`` is a drafter's
    window group to store under the target's window slots."""
    model_config = config.model_config
    family = pool_cls or resolve_pool_class(model_config)
    limit = getattr(config, "kv_soft_limit", None)
    placement = resolve_kv_placement(family, getattr(config, "kv_placement", "gpu"), limit,
                                     host_enabled=getattr(config, "prefix_cache_host_gib", None) != 0)
    if (group := model_config.dsv4_group()) is not None:
        pool = family(
            sizes=family.runtime_sizes(group, num_pages + 1, runtime),
            group=group,
            device=device,
            dtype=dtype,
            n_scratch=config.max_running_req + 1,
            runtime=runtime,
        )
        pool._init_paged_state(config.max_running_req, config.cache_type != "naive")
        return pool

    return _create_paged_pool(
        family, model_config, num_pages + 1, config.page_size, dtype, device, runtime,
        num_swa_tokens=None, num_req_slots=config.max_running_req + 1,
        kv_dtype=getattr(config, "kv_dtype", "bf16"), kv_placement=placement, kv_soft_limit=limit,
        draft_window=draft_window,
    )


def create_kvcache_pool(
    model_config: ModelConfig,
    num_pages: int,
    page_size: int,
    dtype: torch.dtype,
    device: torch.device,
    num_swa_tokens: int | None = None,
    num_req_slots: int | None = None,
    kv_dtype: str = "bf16",
    kv_placement: str = "gpu",
    runtime=None,
    kv_soft_limit: int | None = None,
    draft_window=None,
) -> BaseKVCachePool:
    family = resolve_pool_class(model_config)
    placement = resolve_kv_placement(family, kv_placement, kv_soft_limit)
    return _create_paged_pool(
        family, model_config, num_pages, page_size, dtype, device, runtime,
        num_swa_tokens=num_swa_tokens, num_req_slots=num_req_slots,
        kv_dtype=kv_dtype, kv_placement=placement, kv_soft_limit=kv_soft_limit,
        draft_window=draft_window,
    )


def _create_paged_pool(family, model_config, num_pages, page_size, dtype, device, runtime, *,
                       num_swa_tokens, num_req_slots, kv_dtype, kv_placement, kv_soft_limit,
                       draft_window):
    from bigrabbit.attention import AttnType

    specs = model_config.kv_cache_group_specs()
    if model_config.has_swa_attention:
        return family(
            groups=specs,
            num_layers=model_config.num_layers,
            num_full_pages=num_pages,
            page_size=page_size,
            num_swa_tokens=num_swa_tokens,
            runtime=runtime,
            window_page_size=page_size if runtime is not None else 1,
            draft_window=draft_window,
            device=device,
            dtype=dtype,
            kv_dtype=kv_dtype,
        )

    if len(specs) == 1 and specs[0].attn_type in (AttnType.QSA, AttnType.MLA_QSA):
        spec = specs[0]
        if num_req_slots is None:
            raise ValueError("QSA pools need num_req_slots (max_running_req + 1)")
        return family(
            num_kv_heads=spec.num_kv_heads,
            num_layers=max(spec.layer_ids) + 1,  # an MTP layer's history follows the target's
            head_dim=spec.head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
            index_head_dim=spec.index_head_dim,
            num_index_layers=spec.num_index_layers,
            index_ratio=spec.index_ratio,
            rope_axes=spec.rope_axes,
            num_req_slots=num_req_slots,
            layer_ids=spec.layer_ids,
            kv_dtype=kv_dtype,
            kv_placement=kv_placement,
            kv_soft_limit=kv_soft_limit,
            runtime=runtime,
        )

    # Linear layers keep separate recurrent state. Map just the full group to storage slots.
    spec = None
    if model_config.has_linear_attention:
        paged = [s for s in specs if s.num_layers > 0]
        assert len(paged) == 1, f"expected one paged-KV group, got {[s.name for s in paged]}"
        spec = paged[0]
    return family(
        num_kv_heads=spec.num_kv_heads if spec else model_config.num_kv_heads,
        num_pages=num_pages,
        page_size=page_size,
        num_layers=model_config.num_layers,
        head_dim=spec.head_dim if spec else model_config.head_dim,
        device=device,
        dtype=dtype,
        layer_ids=spec.layer_ids if spec else None,
        runtime=runtime,
    )


__all__ = [
    "CACHE_TYPES",
    "BaseKVCachePool",
    "create_kv_pool",
    "create_kvcache_pool",
    "resolve_kv_placement",
    "resolve_pool_class",
]
