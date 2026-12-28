from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bigrabbit.hub import GLIMMER_DRAFT
from bigrabbit.models.config import (
    FullAttentionGroupConfig,
    ModelConfig,
    RotaryConfig,
    SWAAttentionGroupConfig,
    _quant_accessor,
)

# The official quantized safetensors releases, by quantization_config.quant_method.
_QUANTIZED_RELEASES = {"modelopt": "mixed-precision NVFP4", "fractional_q4": "packed INT4"}


@dataclass(frozen=True)
class VisionConfig:
    """The image encoder, from pixels to rows as wide as the text model."""

    hidden_size: int
    intermediate_size: int
    num_heads: int
    layer_types: tuple[str, ...]
    patch_size: int
    temporal_patch_size: int
    merge_size: int
    pos_emb_side: int
    layer_norm_eps: float
    rope_theta: float
    projector_hidden_size: int
    text_hidden_size: int
    text_rms_norm_eps: float


@dataclass(frozen=True, kw_only=True)
class MuseGlimmerConfig(ModelConfig):
    default_concurrency_control = "off"
    default_dflash = GLIMMER_DRAFT

    post_norm_eps: float
    # Multiplies the normalized queries, on top of the usual 1/sqrt(head_dim).
    qk_scale_factor: float
    # The head returns cap * tanh(logits * output_multiplier / cap), cap = final_logit_softcapping.
    output_multiplier: float
    final_logit_softcapping: float
    gguf_path: str | None = None


def _reject_quantized(hf_config: Any) -> None:
    quant = _quant_accessor(hf_config)
    if quant is not None:
        method = quant("quant_method")
        raise ValueError(
            f"Muse Glimmer {_QUANTIZED_RELEASES.get(method, 'quantized')} safetensors "
            f"(quant_method {method!r}) are not supported; use the BF16 checkpoint or the official GGUF"
        )


def parse_vision_config(hf_config: Any) -> VisionConfig | None:
    vc = getattr(hf_config, "vision_config", None)
    if vc is None:
        return None
    # 1.0 has the same architecture name and shapes but reads the position table transposed.
    if not getattr(vc, "use_ij_pos_encoding", False):
        raise ValueError("image input supports the Muse Glimmer 1.5 vision tower only; --text-model-only skips this one")
    return VisionConfig(
        hidden_size=vc.hidden_size,
        intermediate_size=vc.intermediate_size,
        num_heads=vc.num_attention_heads,
        layer_types=tuple(vc.layer_types),
        patch_size=vc.patch_size,
        temporal_patch_size=vc.patch_temporal,
        merge_size=vc.merge_size,
        pos_emb_side=vc.pos_emb_height,
        layer_norm_eps=vc.layer_norm_eps,
        rope_theta=vc.rope_parameters["rope_theta"],
        projector_hidden_size=hf_config.projector_hidden_size,
        text_hidden_size=hf_config.text_config.hidden_size,
        text_rms_norm_eps=hf_config.text_config.rms_norm_eps,
    )


def parse_config(hf_config: Any) -> MuseGlimmerConfig:
    _reject_quantized(hf_config)
    text = hf_config.text_config

    def group(layer_type: str) -> dict[str, Any]:
        layer_ids = tuple(i for i, kind in enumerate(text.layer_types) if kind == layer_type)
        # One theta per group; 0 marks the global layers, which do not rotate.
        (theta,) = {float(text.layer_rope_theta[i]) for i in layer_ids}
        rotary = RotaryConfig(
            head_dim=text.head_dim,
            rotary_dim=text.head_dim,
            max_position=text.max_position_embeddings,
            base=theta,
            scaling=None,
        )
        return dict(layer_ids=layer_ids, num_kv_heads=text.num_key_value_heads,
                    head_dim=text.head_dim, rotary_config=rotary)

    local = SWAAttentionGroupConfig(
        name="swa", sliding_window=text.sliding_window, **group("sliding_attention"))
    return MuseGlimmerConfig(
        num_layers=text.num_hidden_layers,
        num_qo_heads=text.num_attention_heads,
        num_kv_heads=text.num_key_value_heads,
        head_dim=text.head_dim,
        hidden_size=text.hidden_size,
        vocab_size=text.vocab_size,
        intermediate_size=text.intermediate_size,
        rms_norm_eps=text.rms_norm_eps,
        rotary_config=local.rotary_config,
        hidden_act=text.hidden_activation,
        tie_word_embeddings=bool(text.tie_word_embeddings),
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type=hf_config.model_type,
        architectures=list(hf_config.architectures),
        max_tensor_parallel_size=2,
        attention_groups=(FullAttentionGroupConfig(name="full", **group("full_attention")), local),
        post_norm_eps=text.post_norm_eps,
        qk_scale_factor=text.qk_scale_factor,
        output_multiplier=text.output_multiplier,
        final_logit_softcapping=text.final_logit_softcapping,
        vision_config=parse_vision_config(hf_config),
        image_token_id=getattr(hf_config, "image_token_id", None),
    )


__all__ = ["MuseGlimmerConfig", "VisionConfig", "parse_config"]
