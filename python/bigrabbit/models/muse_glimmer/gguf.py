"""Muse Glimmer text from a llama.cpp ``muse-glimmer`` GGUF: the config from its metadata, the
weights in the file's ggml types. See NOTICE for attribution.

The converter (llama.cpp conversion/muse_glimmer.py) stores a block's four norms as ``w + 1``,
reorders the rows of each q and k head for interleaved rope, and writes ``qk_scale_factor`` as a
constant q norm beside a k norm of ones.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Iterator

import torch

from bigrabbit.layers.ggml_linear import GgmlEmbedding, GgmlLMHead
from bigrabbit.models.gguf.reader import gguf_tensor_index
from bigrabbit.models.gguf.tensors import check_scales, float_tensor
from bigrabbit.models.gguf.tp import Projection, projection_weights, rank_part, swap_projections
from bigrabbit.models.gguf.types import is_quantized
from bigrabbit.runtime.dense_ffn import FeedForwards
from bigrabbit.utils.hf import RawConfigShim, cached_load_hf_config

from .config import parse_config

if TYPE_CHECKING:
    from bigrabbit.models.gguf.config import GgufConfigShim

    from .config import MuseGlimmerConfig

_NORMS = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "post_attention_norm",
    "pre_feedforward_layernorm": "ffn_norm",
    "post_feedforward_layernorm": "post_ffw_norm",
}
_VOCAB: list[Projection] = [("model.embed_tokens", ("token_embd",), 0, "vocab"),
                            ("lm_head", ("output",), 0, "vocab")]


def _qk_scale_factor(path: str, num_layers: int) -> float:
    index = gguf_tensor_index(path)
    q, k = (torch.cat([float_tensor(index[f"blk.{layer}.attn_{p}_norm.weight"]) for layer in range(num_layers)])
            for p in "qk")
    if not (torch.all(q == q[0]) and torch.all(k == 1)):
        raise NotImplementedError(f"{path}: only a constant q norm beside a k norm of ones is supported")
    return q[0].item()


def parse_gguf_config(shim: GgufConfigShim) -> MuseGlimmerConfig:
    path, md = shim.model_path, shim.metadata
    check_scales(path)

    def kv(key: str):
        return md[f"muse-glimmer.{key}"]

    layers = kv("block_count")
    # one flag per layer, or llama.cpp's period: every n-th layer attends to the whole history
    pattern = kv("attention.sliding_window_pattern")
    swa = pattern if isinstance(pattern, list) else [i % pattern < pattern - 1 for i in range(layers)]
    # llama.cpp's converter does not write this key, and its loader then takes the common base
    swa_base = md.get("muse-glimmer.rope.freq_base_swa", kv("rope.freq_base"))
    text = dict(
        hidden_activation="silu",
        hidden_size=kv("embedding_length"),
        num_hidden_layers=layers,
        num_attention_heads=kv("attention.head_count"),
        num_key_value_heads=kv("attention.head_count_kv"),
        head_dim=kv("attention.key_length"),
        intermediate_size=kv("feed_forward_length"),
        max_position_embeddings=kv("context_length"),
        rms_norm_eps=kv("attention.layer_norm_rms_epsilon"),
        # not in the file: llama.cpp fixes the post-norm eps and leaves the full layers without rope
        post_norm_eps=1e-8,
        layer_types=["sliding_attention" if s else "full_attention" for s in swa],
        layer_rope_theta=[swa_base if s else 0 for s in swa],
        sliding_window=kv("attention.sliding_window"),
        qk_scale_factor=_qk_scale_factor(path, layers),
        output_multiplier=kv("logit_scale"),
        final_logit_softcapping=kv("final_logit_softcapping"),
        vocab_size=shim.vocab_size,
        tie_word_embeddings=shim.tie_word_embeddings,
    )
    config = parse_config(RawConfigShim(shim.hf_fields, model_type="muse_glimmer",
                                        architectures=shim.architectures, text_config=text))
    return replace(config, gguf_path=path, mmproj_path=shim.mmproj_path, dense_quant="gguf", lm_head_quant="gguf")


def _projections(config: MuseGlimmerConfig) -> list[Projection]:
    out = []
    for layer in range(config.num_layers):
        blk, pre = f"blk.{layer}", f"model.layers.{layer}"
        out += [(f"{pre}.self_attn.qkv_proj", tuple(f"{blk}.attn_{p}" for p in "qkv"), 0, "col"),
                (f"{pre}.self_attn.gate_proj", (f"{blk}.attn_gate",), 0, "col"),
                (f"{pre}.self_attn.o_proj", (f"{blk}.attn_output",), 0, "row"),
                (f"{pre}.mlp.gate_up_proj", (f"{blk}.ffn_gate", f"{blk}.ffn_up"), 0, "col"),
                (f"{pre}.mlp.down_proj", (f"{blk}.ffn_down",), 0, "row")]
    return out


def install_gguf(model, config: MuseGlimmerConfig) -> None:
    """Swap the projections, token table and output head that hold packed rows; float ones stay."""
    index = gguf_tensor_index(config.gguf_path)
    swap_projections(model, index, _projections(config))
    embed, head = index["token_embd.weight"].ggml_type, index["output.weight"].ggml_type
    if is_quantized(embed):
        model.model.embed_tokens = GgmlEmbedding(config.vocab_size, config.hidden_size, embed)
    if is_quantized(head):
        model.lm_head = GgmlLMHead(config.vocab_size, config.hidden_size, head)
    if config.is_multimodal:
        from .mmproj import install_packed

        install_packed(model.visual, config.mmproj_path)


def hf_row_order(rows: torch.Tensor, heads: int) -> torch.Tensor:
    """Undo the converter's interleaving of the two rotary halves of each head."""
    return rows.reshape(heads, rows.shape[0] // heads // 2, 2, -1).transpose(1, 2).reshape_as(rows)


def iter_gguf_weights(model_path: str, device: torch.device, *, include_moe_experts: bool,
                      include_non_moe: bool) -> Iterator[tuple[str, torch.Tensor]]:
    if not include_non_moe:
        return
    config = parse_gguf_config(cached_load_hf_config(model_path))
    index = gguf_tensor_index(model_path)

    def cut(path, split, infos, parts):
        if path.endswith(".qkv_proj"):
            q, k, v = parts
            parts = [hf_row_order(q, config.num_qo_heads), hf_row_order(k, config.num_kv_heads), v]
        return rank_part(path, split, infos, parts)

    yield from projection_weights(index, _projections(config) + _VOCAB, cut)
    yield "model.norm.weight", float_tensor(index["output_norm.weight"])
    for layer in range(config.num_layers):
        for norm, name in _NORMS.items():
            yield f"model.layers.{layer}.{norm}.weight", float_tensor(index[f"blk.{layer}.{name}.weight"]) - 1.0


def feed_forwards(config: MuseGlimmerConfig) -> FeedForwards:
    index, types = gguf_tensor_index(config.gguf_path), []
    for layer in range(config.num_layers):
        gate, up, down = (index[f"blk.{layer}.ffn_{part}.weight"].ggml_type for part in ("gate", "up", "down"))
        if gate != up or not (is_quantized(gate) and is_quantized(down)):
            raise ValueError(f"block {layer} of the file does not store its gate and up rows in one quantized type")
        types.append((gate, down))
    # Measured: free GPU memory before the capture less that before the first prefill probe, in starts
    # with 13 to 64 requests on a 4090, each graph built with the weights here and away. Without
    # graphs 80 MiB remain, for the prefill warm-up.
    return FeedForwards([f"model.layers.{layer}.mlp" for layer in range(config.num_layers)],
                        config.hidden_size, config.intermediate_size, types, graph_mib=(80, 16, 13, 28))


__all__ = ["feed_forwards", "install_gguf", "iter_gguf_weights", "parse_gguf_config"]
