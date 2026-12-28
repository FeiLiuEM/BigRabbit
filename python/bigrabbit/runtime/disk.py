"""Stream checkpoint layers through two pinned buffers and two GPU slots."""

from concurrent.futures import ThreadPoolExecutor
import os

import torch

from bigrabbit.kernel.pinned import alloc_registered_bytes
from bigrabbit.runtime.dense import DenseStream


def _converted_cache(targets, budget):
    """Pack whole tensors and partial prefixes at their destination precision."""
    total = sum(t.nbytes for layer in targets for t in layer.values())
    spans = {}
    used = 0
    for i, layer in enumerate(targets):
        left = budget - used
        if i and budget < total:
            left //= len(targets) - i
        for name, target in sorted(layer.items(), key=lambda item: item[1].nbytes):
            size = min(target.nbytes, left - left % target.element_size())
            if size:
                spans[name] = slice(used, used + size)
                used += size
                left -= size
    if not used:
        return {}
    buffer = alloc_registered_bytes(used)
    return {name: buffer[span] for name, span in spans.items()}


class DiskStream(DenseStream):
    """Run a sequential stack. Only the reader thread waits for pinned buffer reuse."""

    _reuse_host = True
    _padding = 0

    def __init__(self, layouts, device, reader, *, parts, budget=0):
        # Each checkpoint range can need a page of padding on either side.
        self.parts = parts
        self._padding = 8192 * max(sum(len(self.parts[k]) for k in layout) for layout in layouts)
        super().__init__(layouts, device)
        self.targets = [{name: self.host[name] for name in layout} for layout in layouts]
        self.source = None
        if hasattr(os, "O_DIRECT") and hasattr(os, "preadv"):
            from .direct import DirectSource
            try:
                self.source = DirectSource(reader.file_map, self.targets, self.parts, budget)
                self.host_bytes += self.source.cached_bytes
            except NotImplementedError:
                pass
        self._cache = _converted_cache(self.targets, budget) if self.source is None and budget else {}
        self.host_bytes += sum(t.nbytes for t in self._cache.values())
        self._ready = set()
        self._copy.wait_stream(torch.cuda.current_stream())
        self.reader = reader
        self.pool = self.pending = None
        self.copied = [torch.cuda.Event() for _ in range(2)]
        self.used = [torch.cuda.Event() for _ in range(2)]

    @property
    def checkpoint_keys(self):
        return frozenset(key for keys in self.parts.values() for key in keys)

    @property
    def device_views(self):
        """Slot views to bind at startup without materializing the checkpoint."""
        return self._device

    @torch.inference_mode()
    def _read(self, i):
        self.copied[i % 2].synchronize()
        if self.source is not None:
            self.source.load(i, self._ring[i % 2])
            return
        try:
            for name, target in self.targets[i].items():
                cache = self._cache.get(name)
                start = 0
                if cache is not None:
                    prefix = target.view(-1).view(torch.uint8)[:cache.nbytes]
                    if i in self._ready:
                        prefix.copy_(cache)
                        start = cache.nbytes // target.element_size()
                        if start == target.numel():
                            continue
                pieces = [self.reader.get_tensor(k) for k in self.parts[name]]
                source = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
                if start:
                    target.view(-1)[start:].copy_(source.view(-1)[start:])
                else:
                    self.stage(name, source)
                    if cache is not None:
                        cache.copy_(prefix)
            # A retry after a failed read must refill every prefix of this layer.
            self._ready.add(i)
        finally:
            # Do not retain mappings of previous layers across the forward.
            self.reader.close()

    def cancel(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = self.pending = None
        if self.source:
            self.source.close()

    def reset(self):
        self.cancel()
        super().reset()

    def run(self, i, fn, *args, **kwargs):
        try:
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="disk-layer")
                self.pending = i, self.pool.submit(self._read, i)
            expected, future = self.pending
            if expected != i:
                raise RuntimeError(f"expected checkpoint layer {expected}, got {i}")
            future.result()
            slot = i % 2
            compute = torch.cuda.current_stream()
            with torch.cuda.stream(self._copy):
                self._copy.wait_event(self.used[slot])
                if self.source is not None:
                    self.source.copy(i, self._ring[slot], self._layers[i].slot)
                else:
                    self._layers[i].copy(slot, 0)
                self.copied[slot].record()
            if i + 1 < self.layers:
                self.pending = i + 1, self.pool.submit(self._read, i + 1)
            compute.wait_event(self.copied[slot])
            out = fn(*args, **kwargs)
            self.used[slot].record(compute)
            if i + 1 == self.layers:
                self.cancel()
            return out
        except BaseException:
            self.reset()
            raise

    def slot_views(self, *, parked):
        """Return host placeholders or fresh device slots, reloaded on the next forward."""
        if parked == (self._layers[0].slot is None):
            return self.host if parked else self._device
        if parked:
            self.reset()
            self._device.clear()
            for layer in self._layers:
                layer.slot = None
            return self.host
        slots = [torch.empty(buf.numel() - self._padding, dtype=torch.uint8, device=self._copy.device)
                 for buf in self._ring]
        self._copy.wait_stream(torch.cuda.current_stream())
        for i, layer in enumerate(self._layers):
            layer.slot = slots[i % 2]
            for name, host in self.targets[i].items():
                self._device[name] = layer.slot.view(host.dtype).as_strided(
                    host.shape, host.stride(), host.storage_offset())
        return self._device
