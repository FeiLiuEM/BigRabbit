from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, TypeAlias

import torch

from bigrabbit.core import Batch, Req
from bigrabbit.utils import align_down

if TYPE_CHECKING:
    from bigrabbit.engine import BatchSamplingArgs, ForwardOutput


Indice2D: TypeAlias = tuple[torch.Tensor, torch.Tensor]


class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs | None
    input_tuple: Indice2D | None  # (token_mapping, positions); deferred until SD admission
    write_tuple: Indice2D | None  # (req_mapping, seq_lens or -1)


ForwardData: TypeAlias = "tuple[ForwardInput, ForwardOutput]"


class ForwardOOM(Exception):
    """Only rows owned by the failed forward, without retaining its device tensors."""

    def __init__(self, batch: Batch, riders: Batch | None):
        self.rows = {r: r.device_len if batch.pages_allocated else r.cached_len for r in batch.reqs}
        self.riders: set[Req] = set()
        if batch.is_mixed:
            riders = batch
        elif riders is not None and riders.pages_allocated:
            self.rows.update((r, r.device_len) for r in riders.reqs)
        else:
            return  # a failed wave may not have reached its riders yet
        self.riders = {r for r in riders.decode_reqs if not r.aborted}
        # Preparing the failed step already took these forced tokens.
        for req, token in zip(riders.decode_reqs, riders.forced or ()):
            if token >= 0:
                req.forced_taken -= 1


def prefill_tiles(reqs: list[Req], limit: int, grid: int):
    """Pack FIFO ranges, keeping image blocks whole and intermediate cuts on a page
    when a tile can hold one. The recurrent capture interval is a multiple of a page."""
    tile, rows = [], 0
    for index, req in enumerate(reqs):
        start = req.cached_len
        while start < req.device_len:
            end = min(req.device_len, start + limit - rows)
            alignment = grid if grid <= limit and end < req.device_len else 1
            image = getattr(req, "mm_input", None)
            if image is not None and image.attention_spans:
                end = image.prefill_end(start, end, limit, alignment)
            else:
                end = align_down(end, alignment)
            if end == start and not tile:
                raise ValueError("image block exceeds its admitted execution tile")
            if end > start:
                tile.append((index, start, end))
                rows += end - start
                start = end
            if rows == limit or start < req.device_len:
                yield tile
                tile, rows = [], 0
    if tile:
        yield tile
