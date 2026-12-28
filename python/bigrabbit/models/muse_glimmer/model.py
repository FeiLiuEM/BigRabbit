from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from bigrabbit.core import get_global_ctx
from bigrabbit.layers import (
    BaseOP,
    GemmaPlusOneRMSNorm,
    GemmaRMSNorm,
    LinearColParallelMerged,
    LinearRowParallel,
    OPList,
    ParallelLMHead,
    RMSNorm,
    VocabParallelEmbedding,
    silu_and_mul,
)
from bigrabbit.models.blocks import DecoderModel, embed_input_tokens, record_draft_feature
from bigrabbit.utils import nvtx_annotate

from .attention import MuseGlimmerAttention

if TYPE_CHECKING:
    from bigrabbit.runtime.dense_ffn import FeedForwards

    from .config import MuseGlimmerConfig


class MuseGlimmerMLP(BaseOP):
    def __init__(self, config: MuseGlimmerConfig):
        hidden, width = config.hidden_size, config.intermediate_size
        self.gate_up_proj = LinearColParallelMerged(hidden, [width, width], has_bias=False)
        self.down_proj = LinearRowParallel(width, hidden, has_bias=False)

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward(silu_and_mul(self.gate_up_proj.forward(x)))


class MuseGlimmerDecoderLayer(BaseOP):
    """Each block normalizes its input and its output; the checkpoint stores these norms' scales
    minus one."""

    observe_input = None

    def __init__(self, config: MuseGlimmerConfig, layer_id: int):
        hidden, pre_eps, post_eps = config.hidden_size, config.rms_norm_eps, config.post_norm_eps
        self._layer_id = layer_id
        self.self_attn = MuseGlimmerAttention(config, layer_id)
        self.mlp = MuseGlimmerMLP(config)
        self.input_layernorm = GemmaPlusOneRMSNorm(hidden, pre_eps)
        self.post_attention_layernorm = GemmaPlusOneRMSNorm(hidden, post_eps)
        self.pre_feedforward_layernorm = GemmaPlusOneRMSNorm(hidden, pre_eps)
        self.post_feedforward_layernorm = GemmaPlusOneRMSNorm(hidden, post_eps)

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.observe_input is not None:
            self.observe_input(x)
        # Not in place: the observer may still hold x.
        h = self.self_attn.forward(self.input_layernorm.forward(x))
        x = x + self.post_attention_layernorm.forward(h)
        h = self.mlp.forward(self.pre_feedforward_layernorm.forward(x))
        return x + self.post_feedforward_layernorm.forward(h)


class _NormedEmbedding:
    """Token rows are normalized after the lookup; image rows arrive already normalized."""

    def __init__(self, embedding: BaseOP, norm: GemmaRMSNorm):
        self.embedding = embedding
        self.norm = norm

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.norm.forward(self.embedding.forward(input_ids))


class MuseGlimmerModel(BaseOP):
    def __init__(self, config: MuseGlimmerConfig):
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self._embed_norm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps, with_scale=False)
        self.layers = OPList(
            [MuseGlimmerDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Built per call: a GGUF replaces embed_tokens after construction.
        embedding = _NormedEmbedding(self.embed_tokens, self._embed_norm)
        x = embed_input_tokens(embedding, input_ids, get_global_ctx().batch)
        for layer in self.layers.op_list:
            x = layer.forward(x)
            record_draft_feature(layer._layer_id, x, None)
        return self.norm.forward(x)


class MuseGlimmerForConditionalGeneration(DecoderModel):
    supports_draft_features = True

    def __init__(self, config: MuseGlimmerConfig):
        if config.is_multimodal:
            from .vision import MuseGlimmerVision

            self.visual = MuseGlimmerVision(config.vision_config)
        self.model = MuseGlimmerModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        self._multiplier = config.output_multiplier
        self._cap = config.final_logit_softcapping
        super().__init__()
        if config.gguf_path is not None:
            from .gguf import install_gguf

            install_gguf(self, config)

    @staticmethod
    def feed_forwards(config: MuseGlimmerConfig) -> FeedForwards:
        from .gguf import feed_forwards

        return feed_forwards(config)

    def encode(self, item) -> torch.Tensor:
        return self.visual.forward(item)

    def encode_bytes(self, tokens: int) -> int:
        """GPU memory to encode an image of ``tokens`` tokens."""
        return self.visual.TOKEN_BYTES * tokens

    def forward(self) -> torch.Tensor:
        logits = self.lm_head.forward(self.model.forward(get_global_ctx().batch.input_ids))
        # In fp32: rounding the capped values to bf16 would tie tokens the head separates.
        return logits.float().mul_(self._multiplier / self._cap).tanh_().mul_(self._cap)


__all__ = ["MuseGlimmerForConditionalGeneration"]
