"""Image embedding rows and rotary coordinates of a physical language-model forward."""
from __future__ import annotations

from dataclasses import replace

import torch

from bigrabbit.core import Batch
from bigrabbit.engine.sample import make_device_tensor
from bigrabbit.mm import MMItem


def image_spans(req):
    """(image, first of its rows, start, end) of every image span this forward of ``req`` covers."""
    image = getattr(req, "mm_input", None)
    for item in image.items if image is not None else ():
        base = 0
        for start, end in item.offsets:
            lo, hi = max(req.cached_len, start), min(req.device_len, end)
            if lo < hi:
                yield item, base + lo - start, lo, hi
            base += end - start


def prepare_image_rows(batch: Batch, device: torch.device) -> None:
    if not any(getattr(req, "mm_input", None) is not None for req in batch.prefill_reqs):
        return
    rows, slices = [], []
    ends = torch.zeros(batch.positions.numel(), dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.reqs:
        image = getattr(req, "mm_input", None)
        if image is not None:
            for start, end in image.attention_spans:
                lo, hi = max(start, req.cached_len), min(end, req.device_len)
                if lo < hi:
                    ends[offset + lo - req.cached_len:offset + hi - req.cached_len] = end
            for item, first, lo, hi in image_spans(req):
                rows.extend(range(offset + lo - req.cached_len, offset + hi - req.cached_len))
                slices.append((item, first, first + hi - lo))
        offset += req.extend_len
    if slices:
        batch.mm_rows = make_device_tensor(rows, torch.int64, device)
        batch.mm_slices = slices
        batch.mm_block_ends = ends.to(device, non_blocking=True)


def encode_image(item: MMItem, model, device: torch.device) -> None:
    """Retain an encoded image on its request's host storage across chunks and recompute."""
    encoded = model.encode(replace(item, feature=item.feature.to(device)))
    if encoded.ndim != 2 or encoded.size(0) != item.num_tokens:
        raise ValueError(f"image encoder produced {tuple(encoded.shape)} for {item.num_tokens} rows")
    item.embeddings = encoded.cpu()
    item.feature = None


def gather_image_embeddings(batch: Batch, device: torch.device) -> None:
    parts = [item.embeddings[start:end].to(device) for item, start, end in batch.mm_slices]
    batch.mm_embeds = parts[0] if len(parts) == 1 else torch.cat(parts)


def prepare_image_positions(batch: Batch) -> None:
    requests = batch.padded_reqs
    images = [getattr(req, "mm_input", None) for req in requests]
    if not any(image is not None and image.mrope_positions is not None for image in images):
        return
    device = batch.positions.device
    if batch.query_starts_device is not None or batch.is_decode_only:
        # Speculative rows are packed by the device cursor; host length reservations can be ahead.
        deltas = make_device_tensor([image.mrope_delta if image else 0 for image in images],
                                   torch.int32, device)
        if batch.query_requests_device is not None:
            deltas = deltas[batch.query_requests_device]
        positions = batch.positions + deltas
        if batch.num_token_non_padded is not None:
            positions.masked_fill_(torch.arange(len(positions), device=device) >= batch.num_token_non_padded, 0)
        batch.mrope_positions = positions.expand(3, -1)
        return
    axes = torch.empty((3, batch.positions.numel()), dtype=torch.int32, pin_memory=True)
    offset = 0
    for req, image in zip(requests, images, strict=True):
        length = req.extend_len
        source = image.positions(req.cached_len, req.device_len) if image else torch.arange(
            req.cached_len, req.device_len, dtype=torch.int32)
        axes[:, offset:offset + length] = source
        offset += length
    batch.mrope_positions = axes.to(device, non_blocking=True)
