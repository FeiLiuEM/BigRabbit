"""Pixel transforms shared by video decoders."""

import torch


def normalize_rgb(
    video: torch.Tensor, *, scale, bias, dtype: torch.dtype | None = None, consume: bool = False,
) -> torch.Tensor:
    """Map B,C,T,H,W pixels to [0, 1] with scalar or per-channel coefficients.

    Set consume only for a disposable decoder output with no other readers.
    Borrowed inputs and potentially overlapping layouts get private storage.
    A precision change already allocates the working buffer.
    """
    if video.ndim != 5 or video.shape[1] != 3:
        raise ValueError("expected RGB video in B,C,T,H,W layout")
    dtype = dtype or video.dtype

    def coefficient(value):
        if isinstance(value, (int, float)):
            return value
        value = torch.as_tensor(value, dtype=dtype, device=video.device)
        return value if value.ndim == 0 else value.reshape(1, 3, 1, 1, 1)

    scale, bias = coefficient(scale), coefficient(bias)
    dense = video.is_contiguous() or video.is_contiguous(memory_format=torch.channels_last_3d)
    reuse = consume and dense and not video.requires_grad
    pixels = video.to(dtype=dtype, copy=not reuse)
    # Preserve separate rounding of the multiply and add in the decoder's precision.
    return pixels.mul_(scale).add_(bias).clamp_(0, 1)
