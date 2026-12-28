from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from bigrabbit.attention import AttentionSpec
from bigrabbit.core import get_global_ctx
from bigrabbit.distributed import get_tp_info
from bigrabbit.layers import (
    BaseOP,
    GemmaRMSNorm,
    LinearColParallelMerged,
    LinearOProj,
    LinearQKVMerged,
    get_rope,
)
from bigrabbit.utils import div_even, nvtx_annotate

if TYPE_CHECKING:
    from .config import MuseGlimmerConfig


class MuseGlimmerAttention(BaseOP):
    """Gated GQA: a sliding window with RoPE on the local layers, the whole history without RoPE
    on the global ones::

        q, k, v = qkv_proj(x);  q = norm(q) * qk_scale_factor;  k = norm(k)
        o_proj(attention(rope(q), rope(k), v) * sigmoid(gate_proj(x)))
    """

    def __init__(self, config: MuseGlimmerConfig, layer_id: int):
        hidden, head_dim, tp_size = config.hidden_size, config.head_dim, get_tp_info().size
        self._layer_id = layer_id
        self._head_dim = head_dim
        self._num_q = div_even(config.num_qo_heads, tp_size)
        self._num_kv = div_even(config.num_kv_heads, tp_size)
        q_dim = config.num_qo_heads * head_dim
        self.qkv_proj = LinearQKVMerged(
            hidden, head_dim, config.num_qo_heads, config.num_kv_heads, has_bias=False)
        self.gate_proj = LinearColParallelMerged(hidden, [q_dim], has_bias=False)
        self.o_proj = LinearOProj(q_dim, hidden, has_bias=False)
        self._qk_norm = GemmaRMSNorm(head_dim, eps=config.rms_norm_eps, with_scale=False)
        self._q_scale = config.qk_scale_factor
        group = config.attention_group_for_layer(layer_id)
        rope = group.rotary_config
        self._rotary = get_rope(head_dim, rope.rotary_dim, rope.max_position, rope.base) if rope.base else None
        self._spec = AttentionSpec(sliding_window=getattr(group, "sliding_window", None))

    @nvtx_annotate("MHA")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        q_dim, kv_dim = self._num_q * self._head_dim, self._num_kv * self._head_dim
        q, k, v = self.qkv_proj.forward(x).split([q_dim, kv_dim, kv_dim], dim=-1)
        q = self._qk_norm.forward(q.view(-1, self._num_q, self._head_dim)) * self._q_scale
        k = self._qk_norm.forward(k.view(-1, self._num_kv, self._head_dim))
        q, k = q.flatten(1), k.flatten(1)
        if self._rotary is not None:
            q, k = self._rotary.forward(ctx.batch.positions, q, k)
        # The KV store reads k and v with one row stride, and the norm left k contiguous.
        o = ctx.attn_backend.forward(q.view(-1, self._num_q, self._head_dim), k, v.contiguous(),
                                     self._layer_id, ctx.batch, attn_spec=self._spec)
        return self.o_proj.forward(o.flatten(1) * torch.sigmoid(self.gate_proj.forward(x)))


__all__ = ["MuseGlimmerAttention"]
