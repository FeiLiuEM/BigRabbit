"""One DMI session per model worker, with GPU and native ring consumers."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from itertools import count

import torch

from bigrabbit.core import Batch, Req, get_global_ctx
from bigrabbit.distributed import DistributedCommunicator
from bigrabbit.message import INFERENCE_MEMORY_EXHAUSTED
from bigrabbit.readouts import readouts
from bigrabbit.third_party.dmi.hooks.point import HookPoint
from bigrabbit.third_party.dmi_bigrabbit.layout import device_rows_layout, rows_layout, terminal_layout


@dataclass(slots=True)
class Observation:
    batch: Batch
    name: str
    layer: int
    terminal: bool = False
    reqs: list[Req] | None = None

    def layout(self, *, terminal=False):
        # A layered forward may finish only a subset of the requests in the tile.
        if terminal or self.terminal:
            return terminal_layout(self.batch.reqs if self.reqs is None else self.reqs, str)
        if self.batch.observation_layout is None:
            self.batch.observation_layout = layout_for(self.batch)
        return self.batch.observation_layout


class DMI:
    def __init__(self, tp, consumer=None):
        self.tp = tp
        self.consumer = consumer
        self.ring = None
        self.points = {}
        self._subscription_ids = count()
        # All ranks participate in attention reduction, only rank zero publishes.
        self.attention_layers = consumer.attention_layers if consumer is not None else ()

    def bind(self, ctx, layers, device, group):
        if self.consumer is not None:
            self.consumer.bind(self, device, group)
        for name, layer in self.points:
            if name == "resid_pre":
                if layer >= len(layers):
                    raise ValueError(f"model cannot observe layer {layer}")
                layers[layer].observe_input = partial(self._hidden, ctx, layer)

    def open_ring(self, device, on_verify):
        from bigrabbit.engine.dmi_ring import Ring

        if self.ring is None:
            self.ring = Ring(device, on_verify)
        return self.ring

    def close(self):
        for point in self.points.values():
            point.remove_hooks()
        self.points.clear()
        try:
            if self.ring is not None:
                self.ring.close()
                self.ring = None
        finally:
            if self.consumer is not None:
                self.consumer.close()

    def subscribe(self, name, layer, callback):
        key = (name, layer)
        if key not in self.points:
            point = self.points[key] = HookPoint()
            point.name = name
        point = self.points[key]

        def receive(tensor, *, hook):
            callback(hook.ctx["event"], tensor)

        level = next(self._subscription_ids)
        point.add_hook(receive, level=level)
        return level

    @contextmanager
    def listen(self, name, layer, callback):
        # An observer error must not unwind a live batch before request state is released.
        failure = None

        def receive(event, tensor):
            nonlocal failure
            if failure is None:
                try:
                    callback(event, tensor)
                except Exception as exc:
                    failure = exc.with_traceback(None)

        level = self.subscribe(name, layer, receive)
        key = (name, layer)
        point = self.points[key]
        try:
            yield
        finally:
            point.remove_hooks(level=level)
            if not point.fwd_hooks:
                self.points.pop(key, None)
        if failure is not None:
            raise failure

    def emit(self, event, tensor):
        point = self.points.get((event.name, event.layer))
        if point is None:
            return
        point.ctx["event"] = event
        try:
            point(tensor)
        finally:
            point.clear_context()

    def _hidden(self, ctx, layer, hidden):
        batch = ctx.batch
        if batch.draft_experts is None:
            # The layout counts tokens even when a model keeps a leading batch axis.
            self.emit(Observation(batch, "resid_pre", layer), hidden.reshape(-1, hidden.shape[-1]))

    def attention(self, batch, layer, indices, mass, terminal):
        if self.tp.size > 1:
            mass = DistributedCommunicator().all_reduce(mass) / self.tp.size
        if self.tp.is_primary():
            self.emit(Observation(batch, "qsa_pages", layer, terminal), torch.stack((indices, mass), dim=-1))

    def prepare_replay(self, batch, hooks):
        # Graph producers already captured their GPU work. Reserve the real rows once.
        self.ring.prepare(Observation(batch, "replay", -1), hooks)

    def final_logits(self, batch, reqs, logits):
        """After target graph replay and before forcing, penalties or sampling."""
        if ("final_logits", -1) not in self.points or not self.tp.is_primary():
            return
        packed = batch.is_speculative_verify or (batch.query_lengths_device is not None and reqs is batch.reqs)
        event = Observation(batch, "final_logits", -1, not packed, reqs)
        rows = event.layout().real_rows if packed else len(reqs)
        if rows:
            self.emit(event, logits[:rows])

    def prefill_readout(self, batch, reqs, logits):
        name, args = reqs[0].sampling_params.readout
        values = error = None

        def collect(event, tensor):
            nonlocal values, error
            layout = event.layout()
            if layout.token_ranges[0][1] != layout.prompt_lengths[0]:
                return
            try:
                result = readouts()[name].compute(tensor[layout.dim0_offsets[0]], **args)
                if result.ndim != 1 or result.is_complex():
                    raise TypeError("expected a vector of real readout values")
                # Materialize inside the plugin error boundary, before committing the request.
                values = result.to_dense().tolist()
            except (torch.OutOfMemoryError, MemoryError):
                # Only rank zero runs the consumer, after gathering the target vocabulary.
                error = ("Insufficient memory for readout.", INFERENCE_MEMORY_EXHAUSTED)
            except ValueError as exc:
                error = (str(exc) or f"Invalid arguments for {name}", None)
            except Exception as exc:
                error = (f"{name} readout failed: {exc}", "readout_failed")

        with self.listen("final_logits", -1, collect):
            self.final_logits(batch, reqs, logits)
        return values, error


@contextmanager
def observe_final_logits(callback):
    """Observe borrowed target rows in the running worker. Verification rows are tentative."""
    def receive(event, tensor):
        callback(event.layout(), tensor, verify=event.batch.is_speculative_verify)

    with get_global_ctx().dmi.listen("final_logits", -1, receive):
        yield


def layout_for(batch):
    if batch.query_lengths_device is None:
        layout = rows_layout(batch.reqs, str)
        if not batch.has_prefill or batch.is_speculative_verify:
            return layout
        # A resumed prefill rebuilds KV for outputs already scored. Only its
        # last row can be new. A multi-row decode span means a draft to MISO.
        ranges, offsets = list(layout.token_ranges), list(layout.dim0_offsets)
        for i, (start, end) in enumerate(ranges):
            if end > layout.prompt_lengths[i]:
                offsets[i] += end - start - 1
                ranges[i] = end - 1, end
        return replace(layout, token_ranges=tuple(ranges), dim0_offsets=tuple(offsets))
    # A device-planned verify can leave empty requests between live rows.
    starts, lengths = (batch.query_rows if batch.query_rows is not None else
                       torch.stack((batch.query_starts_device, batch.query_lengths_device)).tolist())
    return device_rows_layout(batch.reqs, starts, lengths, str)
