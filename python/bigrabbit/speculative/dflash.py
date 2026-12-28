"""Parallel DFlash proposals with the shared target verifier and token-page lifetime."""
from __future__ import annotations

from itertools import accumulate

import torch

from bigrabbit.core import Batch
from bigrabbit.engine.sample import make_device_tensor
from bigrabbit.speculative import DraftResult, capture_widths, empty_draft, proposal_confidence, store_drafts
from .block_cost import BlockController
from .dflash_cache import DFlashContext


class DFlashRuntime:

    def __init__(self, engine, model, layout):
        self.engine, self.model = engine, model
        self.context = DFlashContext(engine, model, layout)
        self.can_use_short_head = False
        self.short_rounds = 0
        if model.is_dflash2:
            from bigrabbit.kernel.triton.dflash_short import supports

            self.can_use_short_head = supports(engine.model.lm_head, model, engine.dtype)
        self.short_single = (self.can_use_short_head and engine.config.dflash_control == "fixed"
                             and engine.config.speculative_num_steps <= 7)
        self.single_recent = None
        self.graphs = {}
        self.select_graphs = {}
        self.sizes = {}
        requests = engine.config.max_running_req
        maximum = engine.config.verify_rows(requests)
        self.inputs, self.positions, self.locations, self.request_starts = (
            torch.zeros(maximum, dtype=torch.int32, device=engine.device) for _ in range(4))
        self.hidden = (torch.empty(maximum, model.hidden_size, dtype=engine.dtype, device=engine.device)
                       if model.is_dflash2 else None)
        self.head_rows = (torch.empty(maximum, dtype=torch.int64, device=engine.device)
                          if model.is_dflash2 else None)
        self.logits = None

    @property
    def widths(self):
        limit = self.context.query_width - 1
        return sorted({limit, *(n for n in (1, 2, 4, 8) if n < limit)})

    @property
    def name(self):
        return "dflash2" if self.model.is_dflash2 else "dflash"

    @property
    def feature_bytes_per_token(self):
        return len(self.model.target_layer_ids) * self.model.hidden_size * self.engine.dtype.itemsize

    def feature_buffers(self, hidden):
        return {layer: torch.zeros_like(hidden) for layer in self.model.target_layer_ids}

    def record(self, layer, hidden, residual, features=None):
        self.context.record(layer, hidden, residual, features)

    def flush(self, batch, features=None):
        self.context.flush(batch, features)

    def capture_stores(self):
        return self.context.full_stores()

    def protect_capture(self, tokens):
        pool = self.context.pool
        return pool.protect_capture(tokens) if pool is not None else lambda: None

    def geometry(self):
        out = self.context.geometry()
        out["weight_bytes"] = self.model.weight_bytes
        out["dense_quant"] = self.model.dense_quant
        out["context_bytes"] = out["full_context_bytes"] + out["window_context_bytes"]
        out["reserved_bytes"] = (out["weight_bytes"] + out["context_bytes"]
                                 + out["metadata_bytes"] + out["workspace_bytes"])
        return dict(active=True, **out)

    def _forward(self, batch_size, tokens, *, defer_head=False):
        # A single draft has one anchor followed only by copies of the mask token.
        rows = min(2, tokens) if batch_size == 1 else tokens
        embeddings = self.engine.model.model.embed_tokens.forward(self.inputs[:rows])
        if self.model.input_embedding_scale != 1.0:
            embeddings = embeddings * self.model.input_embedding_scale
        if rows < tokens:
            embeddings = torch.cat((embeddings[:1], embeddings[1:].expand(tokens - 1, -1)))
        locations = self.context.slots(self.locations[:tokens])
        hidden = self.model(
            embeddings, self.positions[:tokens],
            lambda layer, q, k, v: self.context.attend(
                layer, q, k, v, batch_size=batch_size, locations=locations),
            request_starts=self.request_starts[:tokens])
        if self.hidden is not None:
            draft = self.hidden[:tokens - batch_size]
            # Gather non-anchor rows directly into the selector's persistent input.
            torch.gather(hidden, 0, self.head_rows[:len(draft), None].expand_as(draft), out=draft)
            hidden = draft
        if defer_head:
            return None
        # Graph capture casts directly into the shared FP32 buffer.
        logits = self.engine.model.lm_head.forward_selected(hidden)
        if self.model.output_multiplier != 1.0:
            logits = logits.float() * self.model.output_multiplier
        softcap = self.model.final_logit_softcapping
        if softcap is not None and softcap > 0:
            logits = torch.tanh(logits.float() / softcap) * softcap
        return logits

    def capture_graphs(self, runner):
        if runner.speculative is None:
            return
        before = torch.cuda.memory_reserved(self.engine.device)
        self._capture_graphs(runner)
        runner.speculative_reserved_bytes += max(0, torch.cuda.memory_reserved(self.engine.device) - before)

    def _defer_head(self, count):
        return self.short_single if count == 1 else self.can_use_short_head

    def _capture_forward(self, batch, tokens):
        # Both sampling modes share one graph. Only the greedy path can discard the full logits.
        logits = self._forward(batch, tokens, defer_head=self._defer_head(batch))
        if logits is not None:
            self.logits[:len(logits)].copy_(logits)

    def _short_top(self, drafts, recent, cu):
        from bigrabbit.kernel.triton.dflash_short import project_top16

        head = self.engine.model.lm_head
        return project_top16(self.hidden[:drafts], head.weight, head.weight_scale, recent, cu)

    def _select_one(self, steps):
        hidden = self.hidden[:steps].unsqueeze(0)
        if self.short_single:
            from bigrabbit.kernel.triton.dflash_prefix import gate_prefix

            cu = torch.arange(2, device=hidden.device, dtype=torch.int32) * (steps + 1)
            unary, ids = self._short_top(steps, self.single_recent, cu)
            samples, _, _, confidence = self.model.candidate_selector.select_candidates(
                hidden, unary.unsqueeze(0), ids.unsqueeze(0), self.inputs[:1])
            gate_prefix(confidence)
        else:
            samples, _, _, confidence = self.model.select(
                hidden, self.logits[:steps].unsqueeze(0), self.inputs[:1], None)
        return samples, confidence

    def _capture_graphs(self, runner):
        self.logits = runner.speculative.buffer.logits
        for batch in reversed(self.context.batch_sizes):
            if batch not in runner.speculative.batch_sizes or batch > self.logits.shape[0]:
                continue
            self.sizes[batch] = self._dummy_sizes(batch, self.logits.shape[0])
            for tokens in reversed(self.sizes[batch]):
                cu = self._plan_dummy(batch, tokens)
                self._capture_forward(batch, tokens)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=runner.pool, stream=self.engine.stream):
                    self._capture_forward(batch, tokens)
                self.graphs[batch, tokens] = graph
                # Keep first-use compilation out of the adaptive drafter's cost measurements.
                if self.can_use_short_head and batch > 1 and tokens == self.sizes[batch][0]:
                    self._short_top(tokens - batch, self.inputs.new_full((batch, 512), -1), cu)

        if self.hidden is not None and self.sizes.get(1):
            if self.short_single:
                self.single_recent = self.inputs.new_full((1, 512), -1)
            # A clipped draft can replay a padded forward but selects only its real rows.
            for steps in range(min(7, self.sizes[1][-1] - 1), 0, -1):
                self._select_one(steps)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=runner.pool, stream=self.engine.stream):
                    samples, confidence = self._select_one(steps)
                    tokens = self.inputs.new_zeros((1, steps + 1))
                    tokens[:, :-1].copy_(samples)
                self.select_graphs[steps] = graph, tokens, confidence

    def run_fp8_rows(self, requests: list[int]) -> int:
        """The draft forwards a graph capture would run, eagerly for each count in
        ``requests``: inside the FP8 kernel pick's recording, the drafter's projections show
        the shapes and row counts they run. Returns the number of forwards."""
        forwards = 0
        for batch in requests:
            for tokens in self._dummy_sizes(batch, self.inputs.shape[0]):
                self._plan_dummy(batch, tokens)
                self._forward(batch, tokens)
                forwards += 1
        return forwards

    def _dummy_sizes(self, batch, limit):
        most = self.engine.config.draft_steps(batch)
        sizes = sorted({min(batch * (min(n, most) + 1), limit) for n in self.widths})
        return [size for size in sizes if size > batch] if self.head_rows is not None else sizes

    def _plan_dummy(self, batch, tokens):
        """Plan a dummy draft and return cumulative widths including the anchors."""
        self.locations.fill_(self.engine.dummy_location)
        self.inputs.fill_(self.model.mask_token_id)
        widths = capture_widths(batch, tokens, self.context.query_width)
        positions = [j for width in widths for j in range(width)]
        self.positions[:tokens].copy_(torch.tensor(positions, device=self.engine.device))
        starts, head_rows, first = [], [], 0
        for width in widths:
            starts.extend([first] * width)
            head_rows.extend(range(first + 1, first + width))
            first += width
        self.request_starts[:tokens].copy_(torch.tensor(starts, device=self.engine.device))
        if self.head_rows is not None:
            self.head_rows[:len(head_rows)].copy_(torch.tensor(head_rows, device=self.engine.device))
        return self.context.plan([self.engine.tables.dummy] * batch, [0] * batch, widths)[-1]

    def destroy_graphs(self):
        self.graphs.clear()
        self.select_graphs.clear()
        self.single_recent = None
        self.sizes.clear()
        self.logits = None

    def rebuild(self):
        self.context.rebuild()

    def physical_tokens(self, count, actual):
        """Positions a draft of ``actual`` tokens over ``count`` requests runs at."""
        return next((n for n in self.sizes.get(count, ()) if n >= actual), actual)

    def propose_logits(self, batch, lengths, token_table, *, greedy_top16=False):
        count = batch.size
        rows = [r.table_idx for r in batch.reqs]
        firsts = [r.cached_len for r in batch.reqs]
        widths = [n + 1 for n in lengths]
        actual = sum(widths)
        physical = self.physical_tokens(count, actual)
        graph = self.graphs.get((count, physical))
        firsts_device = batch.query_starts_device
        if self.head_rows is not None:
            if firsts_device is None:
                firsts_device = make_device_tensor(firsts, torch.int32, self.engine.device)
            if count == 1:
                from bigrabbit.kernel.draft_stage import stage_one

                tables, counts, cu = stage_one(
                    rows[0], firsts_device, token_table, self.engine.page_table, self.inputs,
                    self.positions, self.locations, self.request_starts, self.head_rows,
                    actual, physical, self.model.mask_token_id, self.engine.dummy_location)
                anchors = self.inputs[:1]
            else:
                from bigrabbit.kernel.triton.draft_many import stage_many

                plan = rows + widths + list(accumulate(widths, initial=0))
                tables, counts, cu = make_device_tensor(plan, torch.int32, self.engine.device).split(
                    (count, count, count + 1))
                anchors = stage_many(
                    tables, firsts_device, cu, token_table, self.engine.page_table, self.inputs,
                    self.positions, self.locations, self.request_starts, self.head_rows,
                    actual, physical, self.model.mask_token_id, self.engine.dummy_location)
            bound = max(first + width for first, width in zip(firsts, widths))
            self.context.stage(tables, firsts_device, counts, cu, bound, physical)
            drafts = output_rows = actual - count
        else:
            tables, firsts_device, counts, cu = self.context.plan(
                rows, firsts, widths, firsts_device=firsts_device, physical_rows=physical)
            requests = torch.repeat_interleave(torch.arange(count, device=self.engine.device),
                                               counts, output_size=actual)
            local = torch.arange(actual, device=self.engine.device) - cu[requests]
            positions = firsts_device[requests] + local
            self.request_starts[:physical].copy_(torch.arange(physical, device=self.engine.device))
            self.request_starts[:actual].copy_(cu[requests])
            self.positions[:physical].zero_()
            self.positions[:actual].copy_(positions)
            self.locations[:physical].fill_(self.engine.dummy_location)
            self.locations[:actual].copy_(self.engine.page_table[tables[requests].long(), positions.long()])
            self.inputs[:physical].fill_(self.model.mask_token_id)
            self.inputs[cu[:-1].long()] = token_table[tables.long(), firsts_device.long()]
            drafts = sum(lengths)
            drafted = counts - 1
            requests = torch.repeat_interleave(torch.arange(count, device=self.engine.device),
                                               drafted, output_size=drafts)
            local = torch.arange(drafts, device=self.engine.device) - (drafted.cumsum(0) - drafted)[requests]
            selected = (cu[requests] + 1 + local).long()
            output_rows = actual
            anchors = self.inputs.index_select(0, cu[:-1].long())
        defer_head = self._defer_head(count)
        if graph is not None:
            graph.replay()
            result = None if defer_head else self.logits[:output_rows]
            key = ("draft", count, actual, physical)
            counters = self.engine.graph_runner.replay_counts
            counters[key] = counters.get(key, 0) + 1
        else:
            self.engine.graph_runner.eager_counts["draft"] += 1
            result = self._forward(count, actual, defer_head=defer_head)
            if not defer_head:
                result = result.float()
        if defer_head:
            if greedy_top16 and max(lengths) <= 7 and all(r.sampling_params.is_greedy for r in batch.reqs):
                from bigrabbit.kernel.triton.dflash_short import recent_ids

                # A captured single-request selector reads the current history in place.
                recent = recent_ids(token_table, tables, firsts_device, self.single_recent if count == 1 else None)
                if count > 1 or drafts not in self.select_graphs:
                    result = self._short_top(drafts, recent, cu)
                self.short_rounds += 1
            else:
                result = self.engine.model.lm_head.forward_selected(self.hidden[:physical - count]).float()[:drafts]
        if self.head_rows is not None:
            return result, self.hidden[:drafts], anchors
        return result.index_select(0, selected), None, anchors


class DFlashDrafter:
    uses_target_state = False
    tensor_parallel = False  # each rank would sample its own drafts

    def __init__(self, engine, table, generator):
        self.engine, self.table, self.generator = engine, table, generator
        self.runtime = engine.dflash
        self.control = None
        if engine.config.dflash_control == "adaptive":
            self.control = BlockController(engine, warmup=self.runtime.model.is_dflash2)
        self.positions = [0, 0]  # real and physical draft positions
        self.verify_sizes = ()

    def plan(self, batch, lengths, *, window, reserve=None):
        if self.control is None:
            graphs = self.engine.graph_runner.speculative
            self.verify_sizes = () if window.in_wave or graphs is None else graphs.verify_sizes.get(batch.size, ())
            return reserve(lengths) if reserve is not None else lengths
        return self.control.plan(batch, lengths, window=window, reserve=reserve)

    def propose(self, batch, views, starts, lengths):
        engine, sampler = self.engine, self.engine.sampler
        if not any(lengths):
            return empty_draft(batch, engine.device)
        selected, hidden, anchors = self.runtime.propose_logits(
            batch, lengths, self.table.token_pool, greedy_top16=True)
        real = batch.size + sum(lengths)
        self.positions[0] += real
        self.positions[1] += self.runtime.physical_tokens(batch.size, real)
        if hidden is not None:
            args = sampler.prepare(Batch(batch.reqs))
            temperatures = args.temperatures
            if temperatures is None and batch.size == 1:
                capture = self.runtime.select_graphs.get(lengths[0])
                if capture is not None:
                    from bigrabbit.kernel.draft_stage import publish_one

                    graph, tokens, confidence = capture
                    graph.replay()
                    tokens, confidence = publish_one(self.table.token_pool, batch, tokens, confidence)
                    return DraftResult(tokens, None, lengths, confidence)
            if temperatures is not None and args.greedy is not None:
                temperatures = torch.where(args.greedy, 0, temperatures)
            width = max(lengths) + 1
            offsets = None
            if sum(lengths) != batch.size * (width - 1):
                from bigrabbit.kernel.triton.draft_many import pad_rows

                offsets = make_device_tensor(list(accumulate(lengths, initial=0)), torch.int32, engine.device)

            def pad(x):
                if offsets is None:
                    return x.view(batch.size, width - 1, -1)
                return pad_rows(x, offsets, width - 1)

            if isinstance(selected, tuple):
                unary, ids = selected
                samples, candidates, sparse_q, confidence = self.runtime.model.candidate_selector.select_candidates(
                    pad(hidden), pad(unary), pad(ids), anchors)
            else:
                samples, candidates, sparse_q, confidence = self.runtime.model.select(
                    pad(hidden), pad(selected), anchors, temperatures, self.generator)
            if (temperatures is None and self.control is None
                    and (batch.size > 1 or self.runtime.short_single)):
                from bigrabbit.kernel.triton.dflash_prefix import gate_prefix, trim_prefix

                gate_prefix(confidence)
                if self.verify_sizes and batch.size >= 4:
                    trim_prefix(confidence, batch.query_starts_device, batch.query_lengths_device,
                                lengths, [req.max_device_len for req in batch.reqs], self.verify_sizes)
            if sparse_q is None and batch.size > 1:
                from bigrabbit.kernel.triton.draft_many import publish_many

                tokens = publish_many(self.table.token_pool, batch, lengths, samples, confidence)
                return DraftResult(tokens, None, lengths, confidence)
            tokens = torch.zeros(batch.size, width, dtype=torch.int32, device=engine.device)
            tokens[:, :-1] = samples
            live = (torch.arange(width - 1, device=engine.device)[None, :]
                    < make_device_tensor(lengths, torch.int32, engine.device)[:, None])
            confidence.masked_fill_(~live, 0)
            q = None
            if sparse_q is not None:
                q = torch.zeros(batch.size, width, sampler.vocab_size, dtype=torch.float32,
                                device=engine.device)
                q[:, :-1].scatter_(2, candidates, sparse_q * live[:, :, None])
            store_drafts(self.table.token_pool, batch, tokens, lengths)
            return DraftResult(tokens, q, lengths, confidence)
        args = sampler.prepare(Batch(batch.reqs), repeats=lengths)
        probabilities = None if args.temperatures is None else sampler.probabilities(selected, args)
        samples = (selected.argmax(-1).to(torch.int32) if probabilities is None else
                   torch.multinomial(probabilities, 1, generator=self.generator).flatten().to(torch.int32))
        width = max(lengths) + 1
        tokens = torch.zeros(batch.size, width, dtype=torch.int32, device=engine.device)
        confidence = torch.zeros(batch.size, width - 1, dtype=torch.float32, device=engine.device)
        selected_confidence = proposal_confidence(selected, samples, probabilities, args.greedy)
        q = (None if all(req.sampling_params.is_greedy for req in batch.reqs) else
             torch.zeros(batch.size, width, sampler.vocab_size, dtype=torch.float32, device=engine.device))
        offset = 0
        for i, length in enumerate(lengths):
            tokens[i, :length] = samples[offset:offset + length]
            confidence[i, :length] = selected_confidence[offset:offset + length]
            if q is not None:
                if probabilities is None:
                    q[i, :length].scatter_(1, tokens[i, :length].long().unsqueeze(1), 1)
                else:
                    q[i, :length] = probabilities[offset:offset + length]
            offset += length
        store_drafts(self.table.token_pool, batch, tokens, lengths)
        return DraftResult(tokens, q, lengths, confidence)

    def snapshot(self):
        control = self.control.snapshot() if self.control is not None else {"dflash_control": "fixed"}
        if self.runtime.can_use_short_head:
            control["dflash_short_rounds"] = self.runtime.short_rounds
        return dict(drafter=self.runtime.name, dflash_dense_quant=self.runtime.model.dense_quant,
                    dflash_draft_positions=self.positions[0],
                    dflash_draft_physical_positions=self.positions[1], **control)
