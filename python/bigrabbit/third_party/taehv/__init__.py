"""CPU preview decoder adapted from https://github.com/madebyollin/taehv (9055eee).
Copyright (c) 2025 Ollin Boer Bohan. MIT license, see LICENSE.

Decoder only. Process short temporal chunks with one frame of history per
residual block. Omit the last two spatial upsampling operations for previews.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x, history):
        previous = history.get(self)
        if previous is None:
            previous = torch.zeros_like(x[:1])
        history[self] = x[-1:].clone()
        delayed = torch.cat((previous, x[:-1]))
        return (x + self.conv(torch.cat((x, delayed), dim=1))).relu_()


class _Expand(nn.Module):
    def __init__(self, channels, factor):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * factor, 1, bias=False)

    def forward(self, x):
        return self.conv(x).reshape(-1, *x.shape[1:])


class TinyDecoder:
    def __init__(self, path: Path, *, channels: int, patch: int):
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            weights = load_file(str(path), device="cpu")
        else:
            weights = torch.load(path, map_location="cpu", weights_only=True)
        # Build on meta so preview creation never advances the sampler's RNG.
        with torch.device("meta"):
            layers = [nn.Identity(), nn.Conv2d(channels, 256, 3, padding=1), nn.ReLU()]
            for c, out, scale in ((256, 128, 1), (128, 64, 2), (64, 64, 2)):
                layers.extend(_Residual(c) for _ in range(3))
                layers.extend([nn.Upsample(scale_factor=2) if scale == 1 else nn.Identity(),
                               _Expand(c, scale), nn.Conv2d(c, out, 3, padding=1, bias=False)])
            layers.extend([nn.ReLU(), nn.Conv2d(64, 3 * patch**2, 3, padding=1)])
            self.layers = nn.ModuleList(layers)
        state = {k.removeprefix("decoder."): v for k, v in weights.items() if k.startswith("decoder.")}
        # Older checkpoints stored both temporal slices in the first expansion.
        state["7.conv.weight"] = state["7.conv.weight"][-256:]
        self.layers.load_state_dict(state, assign=True)
        self.layers.float().to(memory_format=torch.channels_last).eval()
        self.patch = patch

    @torch.inference_mode()
    def frames(self, latents, *, chunk_size=4, trim_interval=None):
        """Yield THWC uint8 batches from a single normalized TCHW video."""
        history = {}
        start = 0
        for chunk in latents.split(chunk_size):
            x = (chunk / 3).tanh_().mul_(3).contiguous(memory_format=torch.channels_last)
            for layer in self.layers:
                x = layer(x, history) if isinstance(layer, _Residual) else layer(x)
            indices = torch.arange(start, start + len(x))
            start += len(x)
            if trim_interval:
                indices %= trim_interval
            x = x[indices >= 3]
            if self.patch > 1:
                x = F.pixel_shuffle(x, self.patch)
            yield x.clamp_(0, 1).mul_(255).byte().permute(0, 2, 3, 1).contiguous().numpy()
