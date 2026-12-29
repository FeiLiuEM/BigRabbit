"""Deliver packed BigRabbit forwards through the native DMI ring."""
from __future__ import annotations

import torch

from bigrabbit.safety import _dmi

HOOK = {name: key for key, _, name, *_ in _dmi.HOOK_DEFS}


class Ring:
    def __init__(self, device, on_verify):
        cfg = _dmi.RingConfig()
        cfg.payload_ring_bytes = 128 << 20
        cfg.pinned_staging_bytes = 256 << 20
        cfg.batch_submit = True
        cfg.drain_flush_timeout_us = 50_000
        self.sink = _dmi.BatchQueue()
        self.engine = _dmi.RingEngine(cfg, self.sink)
        self.producer_stream = torch.cuda.current_stream(device)
        self.delivery_stream = torch.cuda.Stream(device=device)
        self.engine.init()
        self.engine.start()
        self.payload = self.engine.payload_tensor()
        self.on_verify = on_verify
        self._last_verify = None
        # DMI clips each run at the current tensor's row count.
        self.table = torch.tensor([1, 0, 2**31 - 1], dtype=torch.int64, device=device)
        _dmi.ring_set_active_engine(self.engine)

    def close(self):
        _dmi.ring_clear_active_engine()
        self.engine.stop()
        # The native destructor owns both rings, even if the offline LLM stays alive.
        del self.payload, self.engine, self.on_verify

    def drain(self, *, retiring=False):
        # DMI synchronizes the calling stream. Completion already waited for this
        # step's output event, but the scheduling stream can depend on the next
        # forward. Only a cancellation or an idle engine drains those later producers too.
        with torch.cuda.stream(self.producer_stream if retiring else self.delivery_stream):
            self.engine.drain_to_sink_and_wait()

    def _layout(self, event, terminal):
        layout = event.layout(terminal=terminal)
        if event.batch.is_speculative_verify and layout is not self._last_verify:
            self._last_verify = layout
            self.on_verify(layout)
        return layout

    def prepare(self, event, hooks, terminal=False):
        layout = self._layout(event, terminal)
        self._reserve(hooks, list(layout.req_ids), list(layout.token_ranges), list(layout.dim0_offsets))

    def _reserve(self, hooks, ids, ranges, offsets):
        kinds, layers, shapes, dtypes, sizes = map(list, zip(*hooks))
        if self.engine.prepare_step(sum(sizes), len(hooks)) == 2:
            raise ValueError("observation step exceeds DMI ring capacity")
        self.engine.push_all_metas(
            kinds, layers, shapes, dtypes, [0] * len(hooks), "bigrabbit", 0, 0, 0, 0, True,
            ids, ranges, offsets)

    def _tile(self, layout, x, hook, layer):
        # A long eager prefill can exceed the ring in a single hidden layer.
        rows = self.engine.payload_cap() // x[0].nbytes
        for rid, (start, end), offset in zip(layout.req_ids, layout.token_ranges, layout.dim0_offsets):
            for part in x[offset:offset + end - start].split(rows):
                meta = hook, layer, list(part.shape), part.dtype, (part.nbytes + 15) & ~15
                self._reserve([meta], [rid], [(start, start + len(part))], [0])
                torch.ops.ring.producer(self.payload, part, hook, layer)
                start += len(part)

    def capture(self, event, x, *, terminal=False, head=None):
        # Graph capture and the preceding eager warmup share a dummy batch.
        batch, layer = event.batch, event.layer
        capturing = batch.reqs[0].uid < 0
        if capturing and not torch.cuda.is_current_stream_capturing():
            return
        x = x.contiguous()
        if head is None:
            hook = HOOK[event.name]
            shape, dtype, size = list(x.shape), x.dtype, x.nbytes
        else:
            if x.dtype not in (torch.bfloat16, torch.float32):
                x = x.float()
            arena, slots = head
            hook = HOOK["resid_pre_head"]
            shape, dtype, size = [len(x), slots], torch.float32, len(x) * slots * 4
        meta = hook, layer, shape, dtype, (size + 15) & ~15
        if capturing:
            batch.observations.append(meta)
            # Replay reserves all producers together. Only eager forwards can be tiled.
            hooks = batch.observations
            if len(hooks) > self.engine.task_cap() or sum(h[-1] for h in hooks) > self.engine.payload_cap():
                raise ValueError("CUDA graph observations exceed the DMI ring. "
                                 "Reduce cuda_graph_max_bs or select fewer layers.")
        elif head is None and size > self.engine.payload_cap():
            return self._tile(self._layout(event, terminal), x, hook, layer)
        else:
            self.prepare(event, [meta], terminal)
        if head is None:
            torch.ops.ring.producer(self.payload, x, hook, layer)
        else:
            torch.ops.ring.producer_head(self.payload, x, self.table, arena, slots, hook, layer)
