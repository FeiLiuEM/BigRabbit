"""Read native safetensors ranges directly into reusable pinned buffers."""
from concurrent.futures import ThreadPoolExecutor
import errno
from itertools import chain
import json
import os
from pathlib import Path

import torch
from bigrabbit.kernel.pinned import alloc_registered_bytes

_UNSUPPORTED = {errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS}
_PAGE = 4096
_CHUNK = 4 << 20
_DTYPES = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float16: "F16"}


def _aligned(size):
    return (size + _PAGE - 1) // _PAGE * _PAGE


def _read(fd, view, offset, required):
    got = os.preadv(fd, [view], offset)
    if got < required:
        raise OSError(f"short checkpoint read at {offset}: {got} bytes, expected at least {required}")


def _segments(tensor, keys, files, headers):
    """Map checkpoint projections to successive rows of a fused destination."""
    if len(keys) == 1:
        yield keys[0], tensor
        return
    row = 0
    for key in keys:
        _, header, _ = headers[files[key]]
        shape = header[key]["shape"]
        if not shape or row + shape[0] > tensor.size(0):
            raise ValueError(f"shape mismatch for {key}")
        yield key, tensor.narrow(0, row, shape[0])
        row += shape[0]
    if row != tensor.size(0):
        raise ValueError(f"incomplete fused weight for {keys}")


class DirectSource:
    def __init__(self, files, targets, parts, budget):
        self.ranges = []
        self.ready = set()
        self.cache = None
        self.pool = None
        self.fds = {}
        self.direct = True
        headers = {}
        for path in set(files.values()):
            with Path(path).open('rb') as f:
                n = int.from_bytes(f.read(8), 'little')
                if n > 100_000_000:
                    raise ValueError("safetensors header too large")
                headers[path] = n + 8, json.loads(f.read(n)), os.fstat(f.fileno()).st_size
        cache_size = 0
        self.bytes = 0
        self.peak = 0
        for i, views in enumerate(targets):
            layer = []
            staging = 0
            # The first layer has no previous layer to hide its read. Spend the
            # first part of the budget on it, then balance the remaining reads.
            left = budget if i == 0 else (budget - cache_size) // (len(targets) - i)
            ordered = sorted(views, key=lambda x: views[x].numel())
            segments = (_segments(views[name], parts[name], files, headers) for name in ordered)
            for key, tensor in chain.from_iterable(segments):
                path = files[key]
                base, header, length = headers[path]
                item = header[key]
                if tuple(item['shape']) != tuple(tensor.shape):
                    raise ValueError(f"shape mismatch for {key}")
                if item['dtype'] != _DTYPES.get(tensor.dtype):
                    raise NotImplementedError("dtype conversion requires normal staging")
                begin, end = item['data_offsets']
                size = tensor.numel() * tensor.element_size()
                if begin < 0 or end - begin != size or base + end > length:
                    raise ValueError(f"invalid range for {key}")
                pos = base + begin
                head = pos % _PAGE
                keep = min(size, max(0, (left // _PAGE) * _PAGE - head))
                target = tensor.storage_offset() * tensor.element_size()
                for cached, amount in ((True, keep), (False, size - keep)):
                    if not amount:
                        continue
                    head = pos % _PAGE
                    span = _aligned(head + amount)
                    start = cache_size if cached else staging
                    layer.append((path, pos - head, start, span, head, amount, target, cached))
                    if cached:
                        left -= span
                        cache_size += span
                    else:
                        staging += span
                        self.bytes += amount
                    target += amount
                    pos += amount
            self.peak = max(self.peak, staging)
            self.ranges.append(layer)
        if cache_size:
            self.cache = alloc_registered_bytes(cache_size)
        self.cached_bytes = cache_size

    def _open(self, path):
        if path not in self.fds:
            self.fds[path] = os.open(path, os.O_RDONLY | (os.O_DIRECT if self.direct else 0))
        return self.fds[path]

    def load(self, i, ring):
        try:
            self._load(i, ring)
        except OSError as error:
            if not self.direct or error.errno not in _UNSUPPORTED:
                raise
            # Filesystems may reject O_DIRECT either at open or during preadv.
            # _load drains every pending job and closes all descriptors on failure.
            self.direct = False
            self._load(i, ring)

    def _load(self, i, ring):
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix='disk-pread')
        jobs = []
        try:
            for path, offset, start, span, head, amount, target, cached in self.ranges[i]:
                if cached and i in self.ready:
                    continue
                buf = self.cache if cached else ring
                view = memoryview(buf.numpy())[start:start + span]
                fd = self._open(path)
                for j in range(0, span, _CHUNK):
                    jobs.append(self.pool.submit(_read, fd, view[j:j+_CHUNK], offset+j,
                                                 min(_CHUNK, head+amount-j)))
            for job in jobs:
                job.result()
        except BaseException:
            self.close()
            raise
        self.ready.add(i)

    def copy(self, i, ring, slot):
        for _, _, start, _, head, amount, target, cached in self.ranges[i]:
            buf = self.cache if cached else ring
            slot[target:target+amount].copy_(buf[start+head:start+head+amount], non_blocking=True)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()
