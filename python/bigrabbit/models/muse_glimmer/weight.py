from __future__ import annotations

from typing import Iterator

import torch
from bigrabbit.distributed import get_tp_info
from bigrabbit.models.loader import MergeRule, iter_merged_tensors, shard_tensor
from bigrabbit.runtime.shards import ShardReader
from bigrabbit.utils import cached_load_hf_config
from tqdm import tqdm

_IMAGE_PREFIXES = {
    "model.vision_tower.": "visual.",
    "model.vision_adapter.": "visual.adapter.",
    "model.vision_projection.": "visual.projection.",
}
_QKV = ("q_proj", "k_proj", "v_proj")
_GATE_UP = ("gate_proj", "up_proj")
# Whole suffixes: self_attn.gate_proj is its own projection, not a half of the MLP's.
_MERGE_RULES = {
    **{f".self_attn.{part}": MergeRule(".self_attn.qkv_proj", part, _QKV) for part in _QKV},
    **{f".mlp.{part}": MergeRule(".mlp.gate_up_proj", part, _GATE_UP) for part in _GATE_UP},
    **{f".attn.{part}": MergeRule(".attn.qkv", part, _QKV) for part in _QKV},
}


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
) -> Iterator[tuple[str, torch.Tensor]]:
    """This rank's text tensors. A key this reader does not know keeps its name, which the model's
    strict state dict rejects."""
    if not include_non_moe:
        return
    num_kv_heads = cached_load_hf_config(model_path).text_config.num_key_value_heads
    tp = get_tp_info()
    reader = ShardReader(model_path, device)

    def text_tensors() -> Iterator[tuple[str, torch.Tensor]]:
        for file in tqdm(reader.files(), desc="Loading weights", disable=not tp.is_primary()):
            for raw_name in reader.names_in(file):
                if raw_name.startswith(tuple(_IMAGE_PREFIXES)):
                    continue
                name = raw_name.replace("model.language_model.", "model.", 1)
                yield name, shard_tensor(name, reader.get_tensor(raw_name), rank=tp.rank,
                                         world_size=tp.size, num_kv_heads=num_kv_heads)

    try:
        yield from iter_merged_tensors(text_tensors(), _MERGE_RULES, model_name="muse_glimmer")
    finally:
        reader.close()


def iter_image_weights(model_path: str, config, device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    if config.mmproj_path:
        from .mmproj import iter_mmproj_weights

        yield from iter_mmproj_weights(config.mmproj_path)
        return
    reader = ShardReader(model_path, device)
    tensors = ((target + name.removeprefix(source), reader.get_tensor(name))
               for name in reader.names() for source, target in _IMAGE_PREFIXES.items() if name.startswith(source))
    try:
        yield from iter_merged_tensors(tensors, _MERGE_RULES, model_name="muse_glimmer")
    finally:
        reader.close()


__all__ = ["iter_image_weights", "iter_weights"]
