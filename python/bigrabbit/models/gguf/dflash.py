"""A DFlash2 drafter from a llama.cpp ``dflash`` GGUF: its config from the metadata, its tensors
under the names of the drafter's safetensors checkpoint."""

from __future__ import annotations

from typing import Any

from .reader import GgufTensorInfo, gguf_architecture, gguf_tensor_index, load_gguf_metadata

_CONFIG = {
    "hidden_size": "embedding_length",
    "intermediate_size": "feed_forward_length",
    "num_hidden_layers": "block_count",
    "num_attention_heads": "attention.head_count",
    "num_key_value_heads": "attention.head_count_kv",
    "head_dim": "attention.key_length",
    "rms_norm_eps": "attention.layer_norm_rms_epsilon",
    "rope_theta": "rope.freq_base",
    "is_causal": "attention.causal",
    "sliding_window": "attention.sliding_window",
    "layer_types": "attention.sliding_window_pattern",
    "target_layer_ids": "target_layers",
    "block_size": "block_size",
    "conv_kernel_size": "conv_kernel_size",
    "conv_group_size": "conv_group_size",
    "selector_rank": "selector_rank",
    "selector_top_k": "selector_top_k",
}
_TOP = {
    "fc.weight": "fc.weight",
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook.weight",
    "selector_successor.weight": "candidate_selector.successor_codebook.weight",
}
_LAYER = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
}


def dflash_config(path: str) -> dict[str, Any]:
    """What the drafter's ``config.json`` would hold."""
    if (arch := gguf_architecture(path)) != "dflash":
        raise ValueError(f"{path} is not a DFlash drafter: its GGUF architecture is {arch!r}")
    md = load_gguf_metadata(path)
    if missing := [key for key in _CONFIG.values() if f"dflash.{key}" not in md]:
        raise ValueError(f"{path}: the DFlash2 drafter's metadata lacks {', '.join(missing)}")
    raw = {name: md[f"dflash.{key}"] for name, key in _CONFIG.items()}
    # llama.cpp names a layer's output by the layer that reads it; Magnitude, whose files hold
    # dflash.vocab_size instead of a tokenizer, by the layer that wrote it
    shift = 0 if "dflash.vocab_size" in md else 1
    return raw | dict(
        architectures=["DFlash2DraftModel"], hidden_act="silu",
        vocab_size=gguf_tensor_index(path)["selector_predecessor.weight"].ne[-1],
        mask_token_id=md.get("tokenizer.ggml.mask_token_id"),
        num_target_layers=None,  # not in the file
        layer_types=["sliding_attention" if s else "full_attention" for s in raw["layer_types"]],
        target_layer_ids=[layer - shift for layer in raw["target_layer_ids"]],
    )


def dflash_tensors(path: str, num_layers: int) -> dict[str, GgufTensorInfo]:
    """Every tensor of the drafter by its name in the safetensors checkpoint."""
    index = gguf_tensor_index(path)
    names = _TOP | {f"blk.{i}.{source}": f"layers.{i}.{name}"
                    for i in range(num_layers) for source, name in _LAYER.items()}
    if odd := sorted(names.keys() ^ index.keys()):
        raise ValueError(f"{path}: missing or unexpected drafter tensors: {', '.join(odd[:5])}")
    return {name: index[source] for source, name in names.items()}
