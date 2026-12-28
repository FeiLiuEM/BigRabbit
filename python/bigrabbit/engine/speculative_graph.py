"""Shared capture and replay of draft and ragged verification forwards."""
from copy import copy
from functools import partial

import torch

from bigrabbit.core import Batch, get_global_ctx
from bigrabbit.speculative import capture_widths
from bigrabbit.utils import init_logger, mem_GB
from .graph import GraphCaptureBuffer

logger = init_logger(__name__)


def _row_counts(most: int) -> list[int]:
    """Row counts up to ``most`` that leave at most about a sixth of a graph to padding."""
    counts, rows = [], 2
    while rows < most:
        counts.append(rows)
        rows += max(1, rows // 5)
    return [*counts, most]


def graph_need(config, size: int, vocab_size: int, graph_bytes: int, lengths: int | None = None) -> int:
    """GPU memory of the graphs for rounds of up to ``size`` requests: the verify graphs, by rows or
    ``lengths`` per batch size, one decode graph's worth of draft and commit graphs per batch
    size, and the largest batch's scores in the graphs and in their output buffer."""
    rows = config.verify_rows(size)
    if lengths is None and config.draft_steps(1) <= 1:
        lengths = 1  # One draft length always captures a separate graph per batch size.
    verify = len(_row_counts(rows)) if lengths is None else size * lengths
    return (verify + size) * graph_bytes + 2 * rows * vocab_size * 4


class SpeculativeGraphs:
    @classmethod
    def capture(cls, runner, model, config, max_seq_len: int, vocab_size: int,
                max_bs: int | None, room: int, graph_bytes: int, reserve):
        ctx = get_global_ctx()
        draft_steps = (ctx.draft_context.widths if ctx.draft_context is not None
                       else [config.draft_steps(1)])
        # Every batch size within the capture budget gets SD graphs; AR keeps its own sparser set.
        wanted = runner.graph_bs_limit
        # Where the attention and the linear state run past requests without rows, one verify graph
        # serves every batch of at most its rows. A single draft length per batch size gains nothing.
        by_rows = (len(draft_steps) > 1 and runner.attn_backend.verify_graphs_by_rows
                   and (ctx.linear_state_pool is None or ctx.linear_state_pool.verify_graphs_by_rows))
        if max_bs is None:
            cost = partial(graph_need, config, vocab_size=vocab_size, graph_bytes=graph_bytes,
                           lengths=None if by_rows else len(draft_steps))
            max_bs = max((size for size in range(1, wanted + 1) if cost(size) <= room), default=0)
        max_bs = reserve(min(wanted, max_bs))
        if max_bs < wanted:
            logger.warning_rank0(
                f"Speculative CUDA graphs cover up to {max_bs} requests with a {mem_GB(room)} "
                "graph budget and available cache pages. Larger batches run without graphs.")
        if not max_bs:
            return None
        return cls(runner, model, config, max_seq_len, vocab_size, max_bs, draft_steps, by_rows)

    def __init__(self, runner, model, config, max_seq_len, vocab_size, max_bs, draft_steps, by_rows):
        self.runner = runner
        self.model = model
        self.top_k = config.speculative_draft_experts
        self.graphs = {}
        self.verify_sizes: dict[int, list[int]] = {}  # captured verify token counts per batch size
        self.query_width = max(draft_steps) + 1
        self.by_rows = by_rows
        self.batch_sizes = list(range(1, max_bs + 1))
        self.attention = runner.attn_backend.create_speculative_graphs(max_seq_len, max_bs)
        ctx = get_global_ctx()
        kv = ctx.kv_cache
        stores = []
        for layer in range(kv.num_layers):
            if kv.is_swa_layer(layer):  # captures write only its sentinel slot, see protect_capture
                continue
            try:
                stores.append((kv.k_cache(layer), kv.v_cache(layer)))
            except KeyError:  # linear-attention layer without paged KV
                continue
            if kv.k_scale(layer) is not None:
                stores.append((kv.k_scale(layer), kv.v_scale(layer)))
        usable_tokens = stores[0][0].flatten(0, 1).shape[0] - 1
        if ctx.draft_context is not None:
            stores.extend(ctx.draft_context.capture_stores())
        max_tokens = min(config.verify_rows(max_bs), usable_tokens)
        self.max_tokens = max_tokens
        self.real_tokens = torch.empty((), dtype=torch.int32, device=runner.device)
        self.dummy_slot = ctx.page_table[runner.dummy_req.table_idx, 0]
        self.buffer = GraphCaptureBuffer.init(max_tokens, vocab_size, runner.device, mrope=runner.mrope)
        state_pool = ctx.linear_state_pool
        self.state = (state_pool.create_speculative_graphs(max_bs, self.query_width, runner.device)
                      if state_pool is not None else None)
        # Single-token pages use consecutive slots and can overwrite existing prefixes
        # on rebuild. With larger pages every query uses the same pinned dummy page;
        # the following pages may have no device backing at all.
        touched = max_tokens if ctx.page_size == 1 else min(max_tokens, self.query_width)
        scratch = [storage.flatten(0, 1)[:touched] for pair in stores for storage in pair]
        saved = [tensor.clone() for tensor in scratch]
        restore_windows = [owner.protect_capture(touched) for owner in (kv, ctx.draft_context)
                           if owner is not None]
        try:
            for bs in reversed(self.batch_sizes):
                if bs > max_tokens:
                    continue
                sizes = ([rows for rows in _row_counts(max_tokens) if rows >= bs] if self.by_rows else
                         sorted({min(bs * (steps + 1), max_tokens) for steps in draft_steps}))
                self.verify_sizes[bs] = sizes
                # Shorter draft blocks must also reduce target work; share the largest pool.
                for limit in reversed(sizes):
                    if self._graph_key("verify", bs, limit) in self.graphs:
                        continue
                    self._capture("verify", capture_widths(bs, limit, self.query_width))
                if config.speculative_drafter == "self":
                    self._capture("draft", [1] * bs)
        finally:
            for tensor, original in zip(scratch, saved, strict=True):
                tensor.copy_(original)
            for restore in restore_windows:
                restore()
            runner._reset_moe_offload_cache()
            torch.cuda.synchronize(runner.device)

    def _capture(self, phase, lengths):
        batch = self._prepare_capture(phase, lengths)
        tokens = sum(lengths)
        single = len(lengths) == 1 or (self.by_rows and tokens <= self.query_width)
        self.graphs[self._graph_key(phase, len(lengths), tokens)] = self.runner.capture_forward(
            batch, self.buffer.logits[:tokens], single)

    def _prepare_capture(self, phase, lengths):
        runner = self.runner
        tokens, bs = sum(lengths), len(lengths)
        table = torch.zeros(bs, max(lengths), dtype=torch.int32, device=runner.device)
        reqs = []
        offset = 0
        self.buffer.input_ids[:tokens].zero_()
        # Single-token pages: requests take consecutive slots. Larger pages: every request
        # writes the dummy page, at its in-page positions.
        dummy = int(self.dummy_slot) if get_global_ctx().page_size > 1 else None
        for index, length in enumerate(lengths):
            req = copy(runner.dummy_req)
            req.table_idx, req.cached_len, req.device_len = index, 0, length
            reqs.append(req)
            first = offset if dummy is None else dummy
            table[index, :length] = torch.arange(first, first + length, device=runner.device)
            self.buffer.out_loc[offset : offset + length] = table[index, :length]
            self.buffer.positions[offset : offset + length] = torch.arange(length, device=runner.device)
            offset += length
        batch = Batch(reqs, decode_size=bs if phase == "draft" else 0,
                      draft_experts=self.top_k if phase == "draft" else None,
                      is_speculative_verify=phase == "verify")
        self.real_tokens.fill_(tokens)
        batch.num_token_non_padded = self.real_tokens
        batch.padded_reqs = reqs
        batch.input_ids = self.buffer.input_ids[:tokens]
        batch.positions = self.buffer.positions[:tokens]
        if self.buffer.mrope_positions is not None:
            batch.mrope_positions = self.buffer.mrope_positions[:, :tokens]
            batch.mrope_positions.copy_(batch.positions)
        batch.out_loc = self.buffer.out_loc[:tokens]
        batch.query_starts_device = torch.zeros(bs, dtype=torch.int32, device=runner.device)
        batch.query_lengths_device = torch.tensor(lengths, dtype=torch.int32, device=runner.device)
        batch.query_indptr_device = torch.tensor([0, *lengths], dtype=torch.int32, device=runner.device).cumsum(0, dtype=torch.int32)
        batch.query_requests_device = torch.repeat_interleave(
            torch.arange(bs, dtype=torch.int64, device=runner.device), batch.query_lengths_device,
            output_size=tokens)
        if self.state is not None:
            self.state.prepare_capture(batch, lengths, tokens)
        self.attention.prepare_capture(batch, table)
        return batch

    def _graph_key(self, phase, batch_size, tokens):
        return phase, 0 if self.by_rows else batch_size, tokens

    def verify_batch(self, batch_size):
        """The captured batch with the most rows for ``batch_size`` requests."""
        return self.graphs[self._graph_key("verify", batch_size, self.verify_sizes[batch_size][-1])].batch

    def verify_tokens(self, batch_size, tokens):
        """Physical size a verify batch of ``tokens`` queries replays at: the smallest captured
        shape that holds it, else eager ``tokens``."""
        return next((size for size in self.verify_sizes.get(batch_size, ()) if size >= tokens),
                    tokens)

    def covers_verify(self, batch_size: int, tokens: int) -> bool:
        sizes = self.verify_sizes.get(batch_size)
        return bool(sizes and tokens <= sizes[-1])

    def _key(self, batch):
        tokens = batch.positions.numel()
        if batch.is_speculative_verify:
            tokens = self.verify_tokens(batch.size, tokens)
        return self._graph_key("verify" if batch.is_speculative_verify else "draft", batch.size, tokens)

    def can_replay(self, batch) -> bool:
        if batch.draft_experts is not None and (
                batch.draft_experts != self.top_k
                or not self.runner.moe_offload_cache.captured_drafts_safe):
            return False
        if batch.is_speculative_verify and not self.covers_verify(batch.size, batch.positions.numel()):
            return False  # a graph by rows would hold them, but not that many requests
        return self._key(batch) in self.graphs

    def stage_verify(self, batch):
        # Device counts already mask the admitted tail. Only the choice of graph
        # needs the exact width back on the host.
        batch.verify_staged = True
        self._stage(batch, self.verify_tokens(batch.size, batch.positions.numel()))

    def replay(self, batch):
        key = self._key(batch)
        if batch.verify_staged:
            batch.verify_staged = False
        else:
            self._stage(batch, key[2])
        capture = self.graphs[key]
        capture.replay(batch, self.model)
        return self.buffer.logits[:batch.positions.numel()]

    def _stage_inputs(self, batch, physical):
        import triton
        from bigrabbit.kernel.triton.verify_staging import stage_inputs_kernel

        buf = self.buffer
        axes = batch.get_attn_positions().expand(3, -1) if buf.mrope_positions is not None else None
        stage_inputs_kernel[(triton.cdiv(physical, 128),)](
            batch.input_ids, batch.positions, batch.out_loc, axes, batch.num_token_non_padded,
            self.dummy_slot, buf.input_ids, buf.positions, buf.out_loc, buf.mrope_positions,
            self.real_tokens, batch.positions.numel(), physical, axes.stride(0) if axes is not None else 0,
            self.max_tokens, 128)

    def _stage(self, batch, physical):
        """Copy a real batch into the captured inputs, padding to ``physical`` rows."""
        if batch.is_speculative_verify:
            self._stage_inputs(batch, physical)
        else:
            real = batch.positions.numel()
            if batch.num_token_non_padded is None:
                self.real_tokens.fill_(real)
            else:
                self.real_tokens.copy_(batch.num_token_non_padded)
            self.buffer.copy_from(batch)
        if batch.draft_experts is not None:
            self.runner.moe_offload_cache.wait_resident_copies()
        if self.state is not None:
            self.state.prepare_replay(batch, physical)
        self.attention.prepare_replay(batch)
