"""Check local checkpoints and bind tensors to resident storage or fixed streaming slots."""

import json
import os
import re
from pathlib import Path

import torch
from torch import nn

from bigrabbit.runtime.dense import DenseStream, build_dense_stream
from bigrabbit.runtime.shards import ShardReader

# ShardReader also accepts loose safetensors. Prefer the Diffusers index over
# that fallback so a partial download can't look like an unsharded checkpoint.
STREAMED_WEIGHTS = ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json", "*.safetensors")
VAE_WEIGHTS = ("diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors",
               "diffusion_pytorch_model.bin")


def require_file(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"{path.parent} is incomplete: missing {path.name}")


def weight_path(folder: Path, names: tuple[str, ...]) -> Path:
    path = next((p for name in names for p in folder.glob(name) if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"{folder} lacks weights: expected one of {', '.join(names)}")
    return path


def check_weights(folder: Path, names: tuple[str, ...]):
    require_file(folder / "config.json")
    path = weight_path(folder, names)
    if path.name.endswith(".index.json"):
        weights = json.loads(path.read_text(encoding="utf-8")).get("weight_map")
        if not weights:
            raise ValueError(f"{path} lacks a weight map")
        for name in sorted(set(weights.values())):
            require_file(folder / name)
    elif match := re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.safetensors", path.name):
        # The index may still be missing during a partial snapshot download.
        prefix, count = match.groups()
        for part in range(1, int(count) + 1):
            require_file(folder / f"{prefix}-{part:05d}-of-{count}.safetensors")


class CheckpointEmbedding(nn.Module):
    """Gather only the requested rows from a CPU mapping of a token table."""

    def __init__(self, folder: Path, key: str, device: torch.device):
        super().__init__()
        self.folder, self.key, self.device = folder, key, device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        reader = ShardReader(str(self.folder), torch.device("cpu"))
        try:
            rows = reader.get_tensor(self.key)[ids.cpu()]
        finally:
            reader.close()
        return rows.to(self.device, torch.bfloat16)


def load_text_encoder(model, layers, folder, device, execution, *, embedding, prefix=""):
    """Stream encoder blocks once per prompt without allocating the DiT cache."""
    model.set_input_embeddings(CheckpointEmbedding(folder, prefix + embedding, device))
    mode = "streamed-disk" if execution == "streamed-disk" else "streamed-eager"
    return load(model, layers, folder, device, prefix, mode=mode, text_encoder=True)


class StreamedLayer(nn.Module):
    def __init__(self, layer: nn.Module, stream: DenseStream, index: int):
        super().__init__()
        self.layer, self.stream, self.index = layer, stream, index

    def forward(self, *args, **kwargs):
        return self.stream.run(self.index, self.layer, *args, **kwargs)


def bind_slots(model, stream, *, parked):
    """Only rebind the wrapped layers. Other parameters stay resident."""
    views = stream.slot_views(parked=parked)
    for path, block in model.named_modules():
        if isinstance(block, StreamedLayer) and block.stream is stream:
            state = {key: views[f"{path}.{key}"] for key in block.layer.state_dict()}
            block.layer.load_state_dict(state, assign=True)


def load(model: nn.Module, layers: str, folder: Path, device: torch.device, prefix: str = "",
         *, mode: str = "streamed-eager", compile_blocks: bool = False,
         compile_mode: str = "dynamic", text_encoder: bool = False) -> DenseStream | None:
    """Bind ``model``'s weights from the shards in ``folder``: the ``layers`` ModuleList
    uses two staging slots unless resident. Preserve the reference FP32 exceptions."""
    blocks = model.get_submodule(layers)
    # Transformers only applies strict FP32 exceptions for BF16 encoders.
    # Diffusers denoisers also honor the ordinary FP32 list.
    exceptions = model._keep_in_fp32_modules_strict if text_encoder else model._keep_in_fp32_modules
    fp32 = set(exceptions or ())

    def dtype(name):
        return torch.float32 if fp32.intersection(name.split(".")) else torch.bfloat16

    targets = model.state_dict()
    reader = ShardReader(str(folder), torch.device("cpu"))
    try:
        absent = [name for name in targets if prefix + name not in reader.names()]
        absent += [file for file in reader.files() if not Path(file).is_file()]
        if absent:
            raise FileNotFoundError(f"{folder} is incomplete; missing {len(absent)} entries, first {absent[0]}")
        layouts = [
            {name: meta.to(dtype(name)) for name, meta in block.state_dict(prefix=f"{layers}.{i}.").items()}
            for i, block in enumerate(blocks)
        ] if not mode.startswith("resident") else []
        stream = None
        if layouts:
            def checkpoint_parts(layouts, _keys):
                return {name: (prefix + name,) for layer in layouts for name in layer}

            backend = "disk" if mode == "streamed-disk" else "pinned"
            budget = int(os.environ.get("BR_VIDEO_CACHE_MIB", 0)) * 2**20 if backend == "disk" and not text_encoder else 0
            if budget < 0:
                raise ValueError("BR_VIDEO_CACHE_MIB must be nonnegative")
            stream = build_dense_stream(
                layouts, checkpoint_parts, backend=backend, device=device, open_reader=lambda: reader,
                budget=budget, synchronous=mode == "streamed-sync", cyclic=mode in ("streamed-cyclic", "streamed-graph"),
            )
        skip_names = stream.checkpoint_keys if stream else frozenset()
        state = {}
        for name in targets:
            if prefix + name in skip_names:
                continue
            source = reader.get_tensor(prefix + name)
            if source.shape != targets[name].shape:
                raise ValueError(f"{name}: expected {targets[name].shape}, got {source.shape}")
            state[name] = stream.stage(name, source) if stream else None
            if state[name] is None:
                state[name] = source.to(device, dtype(name))
        if stream:
            state.update(stream.device_views)
    finally:
        reader.close()
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    if compile_blocks:
        # Keep slot changes and copy events outside the compiled forward. The
        # in-place wrapper preserves the parameter views bound to each slot.
        # None lets Dynamo decide when to generalize a previously static shape.
        dynamic = {"dynamic": True, "static": False, "auto": None}[compile_mode]
        for block in blocks:
            block.compile(dynamic=dynamic, options={"emulate_precision_casts": True})
    if stream:
        for i, block in enumerate(blocks):
            blocks[i] = StreamedLayer(block, stream, i)
    return stream
