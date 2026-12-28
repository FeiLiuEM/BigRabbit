"""Muse Glimmer 1.5 mmproj metadata and tensor layout. See NOTICE for attribution."""

import torch

from bigrabbit.layers.ggml_linear import swap_module
from bigrabbit.models.gguf.mmproj import PATCH_WEIGHTS
from bigrabbit.models.gguf.reader import gguf_tensor_index, load_gguf_metadata
from bigrabbit.models.gguf.tensors import dequantized, fused, packed_rows
from bigrabbit.models.gguf.types import is_quantized
from bigrabbit.models.image_source import model_name

from .gguf import hf_row_order
from .vision import PackedLinear

_TOP = {
    "v.position_embd.weight": "patch_embedder.position_embedding_table.weight",
    "v.pre_ln.weight": "ln_pre.weight",
    "v.pre_ln.bias": "ln_pre.bias",
    "v.post_ln.weight": "ln_post.weight",
    "v.post_ln.bias": "ln_post.bias",
    "mm.0.weight": "adapter.fc1.weight",
    "mm.1.weight": "adapter.fc2.weight",
    "mm.2.weight": "projection.weight",
}
_BLOCK = {
    "attn.qkv": ("attn_q", "attn_k", "attn_v"),
    "attn.proj": ("attn_out",),
    "mlp.fc1": ("ffn_up",),
    "mlp.fc2": ("ffn_down",),
    "norm1": ("ln1",),
    "norm2": ("ln2",),
}


def gguf_mm_config(shim, path):
    md, index = load_gguf_metadata(path), gguf_tensor_index(path)
    projector = md.get("clip.vision.projector_type") or md.get("clip.projector_type")
    # 1.0 towers have the same widths but read the position table transposed.
    if projector != "muse-glimmer-1.5":
        raise ValueError(f"expected a muse-glimmer-1.5 projector, found {projector}")
    if "museglimmer15" not in model_name(shim.metadata):
        raise ValueError(f"projector is for Muse Glimmer 1.5, decoder is {shim.metadata.get('general.name')}")
    if any(k not in index for k in PATCH_WEIGHTS):
        raise ValueError("Muse Glimmer 1.5 needs two temporal patch slices")

    def kv(name):
        return md[f"clip.vision.{name}"]

    width = int(shim.metadata[f"{shim.model_type}.embedding_length"])
    if index["mm.2.weight"].ne[1] != width:
        raise ValueError(f"projector outputs {index['mm.2.weight'].ne[1]} features, decoder needs {width}")
    layers, patch, merge = int(kv("block_count")), int(kv("patch_size")), int(kv("spatial_merge_size"))
    side = int(index["v.position_embd.weight"].ne[1] ** 0.5)
    vision = dict(
        hidden_size=int(kv("embedding_length")), intermediate_size=int(kv("feed_forward_length")),
        num_attention_heads=int(kv("attention.head_count")),
        # The file omits the attention pattern and the rope base.
        layer_types=["full_attention" if i % 4 == 3 or i == layers - 1 else "window_attention"
                     for i in range(layers)],
        rope_parameters=dict(rope_theta=10000.0),
        patch_size=patch, patch_temporal=len(PATCH_WEIGHTS), merge_size=merge,
        pos_emb_height=side, use_ij_pos_encoding=True,
        layer_norm_eps=float(kv("attention.layer_norm_epsilon")),
    )
    fields = dict(vision_config=vision, projector_hidden_size=index["mm.2.weight"].ne[0],
                  image_token_id=shim.metadata["tokenizer.ggml.tokens"].index("<|patch|>"))
    processor = dict(image_processor_type="MuseGlimmerImageProcessor", patch_size=patch,
                     temporal_patch_size=len(PATCH_WEIGHTS), merge_size=merge, max_image_tokens=4096,
                     image_mean=kv("image_mean"), image_std=kv("image_std"))
    return fields, processor


def _is_packed(infos) -> bool:
    return all(is_quantized(info.ggml_type) for info in infos)


def install_packed(visual, path) -> None:
    """Hold the blocks' quantized matrices as the projector stores them."""
    index = gguf_tensor_index(path)
    for i, block in enumerate(visual.layers.op_list):
        for name, sources in _BLOCK.items():
            infos = [index[f"v.blk.{i}.{source}.weight"] for source in sources]
            if _is_packed(infos):
                swap_module(block, name, PackedLinear(
                    infos[0].ne[0], [info.ne[1] for info in infos], [info.ggml_type for info in infos]))


def iter_mmproj_weights(path):
    md, index = load_gguf_metadata(path), dict(gguf_tensor_index(path))
    heads = md["clip.vision.attention.head_count"]

    def take(name):
        return dequantized(index.pop(name))

    yield ("visual.patch_embedder.patch_embedding.weight",
           torch.cat([take(name).flatten(1) for name in PATCH_WEIGHTS], dim=1))
    for source, name in _TOP.items():
        yield f"visual.{name}", take(source)
    for i in range(md["clip.vision.block_count"]):
        for name, sources in _BLOCK.items():
            for kind in ("weight", "bias"):
                infos = [index.pop(f"v.blk.{i}.{source}.{kind}") for source in sources]
                packed = _is_packed(infos)
                parts = [packed_rows(info) if packed else dequantized(info) for info in infos]
                if name == "attn.qkv":
                    parts[:2] = [hf_row_order(part, heads) for part in parts[:2]]
                if packed:
                    yield from fused(f"visual.layers.{i}.{name}", infos, parts, infos[0].ne[0])
                else:
                    yield f"visual.layers.{i}.{name}.{kind}", torch.cat(parts) if len(parts) > 1 else parts[0]
    if index:
        raise ValueError(f"unexpected projector tensors in {path}: {sorted(index)[:5]}")
