"""DFlash context KV. Full-history layers follow the target token pages; windowed layers keep a
bounded window behind the full->window slot mapping that the prefix cache shares."""
from __future__ import annotations

import torch
from bigrabbit.attention.fi import DevicePrefillPlan
from bigrabbit.core import get_global_ctx
from bigrabbit.engine.sample import make_device_tensor

from bigrabbit.kernel import store_cache
from bigrabbit.utils import div_ceil

# FlashInfer allocates both per wrapper; the integer workspace is then shared per attention mode.
_INT_WORKSPACE_BYTES = 8 << 20
_KV_LENS_BYTES = 32768 * 4
# DevicePrefillPlan disables split-KV; FlashInfer needs no float scratch on that path.
_FLOAT_WORKSPACE_BYTES = 0


class DFlashLayout:
    """Which drafter layers keep full history and which a bounded window, and the GPU bytes
    that costs at a given target page count. Pure arithmetic: startup prices it before any
    tensor exists, and rebuild and status use the same numbers."""

    def __init__(self, config, draft):
        cap = config.dflash_attention_window
        # Committed history each layer reads: a native window, the cap on full layers, or all.
        limits = [w if w >= 0 else cap or None for _, w in draft.attention_modes]
        limited = [i for i, limit in enumerate(limits) if limit is not None]
        self.window_layers = tuple(limited) if config.dflash_compact_kv else ()
        # The cache manager binds one window pool. A target with its own stores these layers too.
        self.shared_window = bool(self.window_layers) and config.model_config.has_swa_attention
        self.full_layers = tuple(i for i in range(len(limits)) if i not in self.window_layers)
        self.window = max((limits[i] for i in self.window_layers), default=0)
        self.modes = {mode: (limits[i], i in self.window_layers)
                      for i, mode in enumerate(draft.attention_modes)}
        self.row_bytes = 2 * draft.num_key_value_heads * draft.head_dim * config.dtype.itemsize
        self.hidden_size = draft.hidden_size if draft.is_dflash2 else 0
        self.plan_bytes = 0  # FlashInfer determines the tile layout when it builds the plans.
        self.draft, self.config = draft, config

    def window_group(self, name="swa"):
        from bigrabbit.attention.base import AttnType
        from bigrabbit.models.config import KVCacheGroupSpec

        return KVCacheGroupSpec(name, self.window_layers, self.draft.num_key_value_heads,
                                self.draft.head_dim, self.window, attn_type=AttnType.SWA)

    def shared_window_group(self):
        return self.window_group("draft_swa") if self.shared_window else None

    def window_capacity_limit(self) -> int:
        """Window pages for the configured concurrency: per running
        request its read window, the committed tokens one release interval lets pass and one
        draft block (plus two pages of slack); one prefill batch; one window of prefix-cache
        copies when the host tier is on; and a retained tool-call window per request when
        anchors are on."""
        if not self.window_layers:
            return 0
        from bigrabbit.kvcache.window import SWA_RETAIN_GAP

        c, p = self.config, self.config.page_size
        up = lambda n: div_ceil(n, p)
        requests = c.max_running_req
        request = self.request_window()
        prefill = up(c.max_extend_tokens)
        copies = up(self.window) if c.prefix_cache_host_gib != 0 else 0
        anchors = (requests * up(self.window + SWA_RETAIN_GAP)
                   if getattr(c, "special_token_ckpt", False) else 0)
        return requests * request + prefill + copies + anchors

    def request_window(self) -> int:
        """Window pages one running request holds, with one draft block a step."""
        from bigrabbit.kvcache.window import request_window

        return request_window(self.window, self.config.page_size,
                              self.config.speculative_num_steps + 1) // self.config.page_size

    def page_banks(self) -> list[tuple[int, int]]:
        """(banks, bytes of one page in each) of the full-history context on a shared runtime."""
        layers = len(self.full_layers)
        return [(1, layers * self.row_bytes * self.config.page_size)] if layers else []

    def window_banks(self) -> list[tuple[int, int]]:
        """(banks, bytes of one window page in each) on a shared runtime."""
        layers = len(self.window_layers)
        return [(1, layers * self.row_bytes * self.config.page_size)] if layers else []

    def history_width(self, limit: int | None, pages: int, context: int) -> int:
        """Index entries one request's history plus its draft block can need for a mode."""
        width = min(context, pages * self.config.page_size)
        return width if limit is None else min(width, limit + self.config.speculative_num_steps + 1)

    def execution_bytes(self, pages: int, requests: int, context: int) -> dict:
        c = self.config
        # Plans share one int32 history list per mode. Each plan keeps two (b+2)
        # offsets and (b+1) last-page lengths, including its empty padding request.
        indices = sum(self.history_width(limit, pages, context) for limit, _ in self.modes.values())
        indptr = len(self.modes) * sum(3 * b + 5 for b in range(1, requests + 1))
        metadata = 4 * (requests * indices + indptr)
        if self.window_layers and not self.shared_window:
            from bigrabbit.kvcache.hybrid_swa_pool import HybridSWAKVCache

            metadata += HybridSWAKVCache.runtime_metadata_bytes(c, pages)
        tokens = c.verify_rows(requests)
        workspace = (_FLOAT_WORKSPACE_BYTES + _INT_WORKSPACE_BYTES + self.plan_bytes
                     + len(self.modes) * requests * _KV_LENS_BYTES
                     + 4 * 4 * tokens + 8 * (3 * tokens + 2 * requests)
                     + 4 * requests + tokens * self.hidden_size * c.dtype.itemsize
                     + (8 * tokens if self.hidden_size else 0))
        return dict(metadata_bytes=metadata, workspace_bytes=workspace)


class DFlashContext:
    def __init__(self, engine, model, layout: DFlashLayout):
        self.engine, self.model, self.layout = engine, model, layout
        self.window = layout.window
        self.feature_indices = {layer: i for i, layer in enumerate(model.target_layer_ids)}
        self.clear_features()
        self.last_feature = max(self.feature_indices)
        self.projection_stream = torch.cuda.Stream(device=engine.device) if model.is_dflash2 else None
        self.plans, self.index_buffers = {}, {}
        # Draft attention is independent of the target's QSA/FI attention component.
        self.float_workspace = torch.empty(_FLOAT_WORKSPACE_BYTES, dtype=torch.uint8, device=engine.device)
        self.int_workspace = torch.empty(_INT_WORKSPACE_BYTES, dtype=torch.uint8, device=engine.device)
        self.allocate()
        self._prime_plans()

    def _prime_plans(self):
        # Graph-mode plans also serve eager fallback: the first plan must cover
        # later, longer blocks, even when the first real request has a short tail.
        config = self.engine.config
        self.batch_sizes = list(range(1, self.engine.tables.dummy + 1))
        self.context_tokens = config.max_seq_len
        self.query_width = config.draft_steps(1) + 1
        dummy = self.engine.tables.dummy
        for batch in self.batch_sizes:
            self.plan([dummy] * batch, [0] * batch, [self.query_width] * batch)
        self.layout.plan_bytes = sum(plan.private_bytes for plan in self.plans.values())

    def allocate(self):
        from bigrabbit.kvcache.hybrid_swa_pool import HybridSWAKVCache
        from bigrabbit.models.config import KVCacheGroupSpec

        engine = self.engine
        c, layout, pages = self.model.config, self.layout, engine.num_pages
        self.kv = self.pool = None
        # The pool whose mapping leads from target locations to the drafter's window slots.
        self.windows = engine.kv_cache if layout.shared_window else None
        # Shared runtime: full-history pages map with the target's (page_banks); the window
        # pool spans what the runtime could hold and maps slots as they are bound.
        runtime, self.page_banks = self.engine.runtime, []
        if layout.shared_window or not layout.window_layers:
            if not layout.full_layers:
                return
            shape = (2, len(layout.full_layers), pages + 1, engine.config.page_size, c.num_key_value_heads, c.head_dim)
            from bigrabbit.kvcache.runtime_pool import banked

            self.kv, self.page_banks = banked(runtime, "draft_kv", shape, engine.dtype)
            return
        groups = [
            KVCacheGroupSpec("full", layout.full_layers, c.num_key_value_heads, c.head_dim, None),
            layout.window_group()]
        self.pool = self.windows = HybridSWAKVCache(
            groups, c.num_hidden_layers, pages + 1, engine.config.page_size, engine.dtype, engine.device,
            runtime=runtime, window_page_size=engine.config.page_size, region_prefix="draft_")
        self.page_banks = self.pool.page_banks

    # ---- the window pool the prefix cache drives (only when windowed layers exist) ----
    @property
    def swa_paged(self) -> bool:
        return self.pool is not None

    @property
    def swa_num_tokens(self) -> int:
        return self.pool.swa_num_tokens

    def alloc_swa(self, indices):
        self.pool.alloc_swa(indices)

    def free_swa(self, indices):
        self.pool.free_swa(indices)

    def swa_available_size(self) -> int:
        return self.pool.swa_available_size()

    def window_pages(self) -> tuple[int, int]:
        return self.pool.window_pages()

    # Shared runtime: the cache manager claims window slots through these.
    @property
    def slot_units(self):
        return self.pool.slot_units

    def next_slots(self, n):
        return self.pool.next_slots(n)

    def bind_slots(self, full, slots):
        self.pool.bind_slots(full, slots)

    def window_units(self, indices):
        return self.pool.window_units(indices)

    def window_views(self):
        return self.pool.window_views()

    def paged_views(self):
        """Per-layer ``[pages, 2, page_size, heads, head_dim]`` full-history views."""
        if self.pool is not None:
            return self.pool.paged_views()
        return ([self.kv[:, layer].movedim(1, 0) for layer in range(self.kv.shape[1])]
                if self.kv is not None else [])

    def layer_cache(self, layer):
        if self.pool is not None:
            return self.pool.k_cache(layer), self.pool.v_cache(layer)
        layers, kv = ((self.layout.window_layers, self.windows.draft_window.buffer)
                      if layer in self.layout.window_layers else (self.layout.full_layers, self.kv))
        return kv[0, layers.index(layer)], kv[1, layers.index(layer)]

    def full_stores(self):
        """K/V tensors indexed by target locations (graph capture scratch)."""
        return [self.layer_cache(layer) for layer in self.layout.full_layers]

    def geometry(self) -> dict:
        layout, pages = self.layout, self.engine.num_pages
        config, runtime = self.engine.config, self.engine.runtime
        out = layout.execution_bytes(pages, len(self.batch_sizes), self.context_tokens)
        window = (self.windows.draft_window_views() if layout.shared_window else
                  self.window_views() if self.pool is not None else [])
        out.update(full_context_bytes=runtime.held_bytes(self.paged_views()),
                   window_context_bytes=runtime.held_bytes(window))
        out.update(compact_kv=bool(layout.window_layers),
                   attention_window=self.engine.config.dflash_attention_window,
                   window_tokens=self.window,
                   full_token_bytes=len(layout.full_layers) * layout.row_bytes,
                   window_token_bytes=len(layout.window_layers) * layout.row_bytes,
                   window_capacity_limit=layout.window_capacity_limit() * config.page_size)
        if self.windows is not None:
            out.update(window_slots=self.windows.swa_num_tokens - self.engine.config.page_size,
                       window_free_slots=self.windows.swa_available_size())
        return out

    def _plan_for(self, batch, mode, limit):
        key = batch, mode
        if key not in self.plans:
            width = self.layout.history_width(limit, self.engine.num_pages, self.context_tokens)
            if mode not in self.index_buffers:
                self.index_buffers[mode] = torch.empty(
                    len(self.batch_sizes) * width, dtype=torch.int32, device=self.engine.device)
            c = self.model.config
            self.plans[key] = DevicePrefillPlan(
                self.float_workspace, self.int_workspace,
                [self.query_width] * batch, width,
                num_qo_heads=c.num_attention_heads, num_kv_heads=c.num_key_value_heads,
                head_dim=c.head_dim, dtype=self.engine.dtype, causal=mode[0], window_left=mode[1],
                indices_buffer=self.index_buffers[mode][:batch * width])
        return self.plans[key]

    def record(self, layer, hidden, residual, features=None):
        """Keep a target layer's output; layered execution passes its state's dict."""
        if layer not in self.feature_indices:
            return
        output = hidden if residual is None else hidden + residual
        if features is None:
            self.features[self.feature_indices[layer]] = output
            return
        features[layer] = output
        if (layer != self.last_feature or self.projection_stream is None
                or not 1 < hidden.shape[0] <= self.model.block_size
                or not torch.cuda.is_current_stream_capturing()):
            return
        batch = get_global_ctx().batch
        if batch.is_speculative_verify:
            # Basalt's commit_after (MIT, © 2026 Jesús Gulfo) overlaps the
            # block's context projection with the remaining target work.
            self.projection_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.projection_stream):
                self._project(batch, features)
            self.pending_features = features

    def flush(self, batch, features=None):
        if self.pending_features is not None:
            # Hold the inputs through the head, until forward_model joins both streams.
            if features is None:
                torch.cuda.current_stream().wait_stream(self.projection_stream)
                self.pending_features = None
            return
        # Stream-model forwards already flushed their layer-group state before this common hook.
        if features is None and all(value is None for value in self.features):
            return
        self._project(batch, features)
        self.clear_features()

    def clear_features(self):
        self.features = [None] * len(self.feature_indices)
        self.pending_features = None

    def _project(self, batch, features):
        features = torch.cat(self.features if features is None else
                             [features[layer] for layer in self.feature_indices], dim=-1)
        locations = self.slots(batch.out_loc)
        self.model.project_context(
            features, batch.positions, lambda layer, k, v: self.store(layer, k, v, locations))

    def slots(self, full):
        """Target locations and, once per batch, their window slots for every windowed layer."""
        return full, (self.windows.translate_loc_from_full_to_swa(full)
                      if self.windows is not None else None)

    def store(self, layer, key, value, locations):
        c = self.model.config
        shape = (-1, c.num_key_value_heads, c.head_dim)
        keys, values = self.layer_cache(layer)
        full, window = locations
        indices = window if layer in self.layout.window_layers else full
        store_cache(k_cache=keys.view(shape), v_cache=values.view(shape),
                    indices=indices, k=key.flatten(1), v=value.flatten(1))

    def plan(self, rows, firsts, widths, *, firsts_device=None, physical_rows=None):
        count, device = len(rows), self.engine.device
        tables, lengths = make_device_tensor(rows + widths, torch.int32, device).split(count)
        firsts_device = (make_device_tensor(firsts, torch.int32, device)
                         if firsts_device is None else firsts_device)
        cu = torch.cat((torch.zeros(1, dtype=torch.int32, device=device),
                        lengths.cumsum(0, dtype=torch.int32)))
        self.stage(tables, firsts_device, lengths, cu,
                   max(first + width for first, width in zip(firsts, widths)),
                   sum(widths) if physical_rows is None else physical_rows)
        return tables, firsts_device, lengths, cu

    def stage(self, tables, firsts, lengths, cu, bound, physical_rows):
        for mode, (limit, windowed) in self.layout.modes.items():
            plan = self._plan_for(len(tables), mode, limit)
            plan.stage(
                self.engine.page_table, tables, firsts, lengths, cu,
                history_limit=limit,
                index_mapping=self.windows.full_to_swa_index_mapping if windowed else None,
                kv_bound=min(plan.kv_capacity, bound),
                physical_rows=physical_rows)

    def attend(self, layer, query, key, value, *, batch_size, locations):
        self.store(layer, key, value, locations)
        mode = self.model.attention_modes[layer]
        plan = self.plans[batch_size, mode]
        c = self.model.config
        # The plan addresses individual tokens; ownership and host copies retain target-sized pages.
        kv = tuple(t.reshape(-1, 1, c.num_key_value_heads, c.head_dim) for t in self.layer_cache(layer))
        if (batch_size == 1 and mode[0] and 0 < mode[1] <= 2047 and 0 < len(query) <= 8
                and query.shape[1:] == (16, 128) and c.num_key_value_heads == 2
                and query.dtype == torch.bfloat16 and query.stride()[1:] == (128, 1)):
            from bigrabbit.kernel.triton.dflash_attention import window_attention

            # Graph plans own a compact copy. The shared planning workspace is idle during execution.
            return window_attention(query, *kv, self.index_buffers[mode], plan.query_indptr,
                                    plan.kv_indptr, mode[1], self.int_workspace)
        return plan.wrapper.run(query, kv)

    def rebuild(self):
        self.kv = self.pool = self.windows = None
        self.plans.clear()
        self.index_buffers.clear()
        self.allocate()
        self._prime_plans()
