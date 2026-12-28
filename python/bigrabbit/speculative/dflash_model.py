"""DFlash weights and block computation; cache ownership stays with the runtime.

Reference: https://github.com/z-lab/dflash/blob/main/dflash/model.py
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from bigrabbit.models.gguf.dflash import dflash_config, dflash_tensors
from bigrabbit.models.gguf.reader import is_gguf_path
from bigrabbit.models.gguf.tensors import dequantized, fused, packed_rows
from bigrabbit.models.gguf.types import is_quantized

from .dflash2_model import CandidateSelector, GroupedDynamicCausalConv


def read_dflash_config(path: str | Path) -> SimpleNamespace:
    if is_gguf_path(path):
        raw = dflash_config(path)
    else:
        raw = json.loads((Path(path) / "config.json").read_text())
        raw.update(raw.get("dflash_config", {}))
    c = SimpleNamespace(**raw)
    c.is_dflash2 = "DFlash2DraftModel" in raw.get("architectures", [])
    c.head_dim = raw.get("head_dim", c.hidden_size // c.num_attention_heads)
    c.attention_bias = raw.get("attention_bias", False)
    c.target_layer_ids = raw.get("target_layer_ids")
    if c.target_layer_ids is None:
        n = c.num_hidden_layers
        c.target_layer_ids = (
            [c.num_target_layers // 2] if n == 1 else
            [round(1 + i * (c.num_target_layers - 4) / (n - 1)) for i in range(n)]
        )
    c.mask_token_id = raw.get("mask_token_id")
    c.block_size = int(raw.get("block_size", 16))
    c.input_embedding_scale = float(raw.get("input_embedding_scale", 1.0))
    c.output_multiplier = float(raw.get("output_multiplier", 1.0))
    c.final_logit_softcapping = raw.get("final_logit_softcapping")
    rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    if c.hidden_act != "silu" or rope.get("rope_type", "default") != "default":
        raise ValueError("DFlash requires SiLU and default RoPE")
    if c.mask_token_id is None:
        raise ValueError("DFlash checkpoint must specify mask_token_id")
    c.rope_theta = rope.get("rope_theta", raw.get("rope_theta", 10000.0))
    c.attention_modes = []
    for kind in raw.get("layer_types") or ["full_attention"] * c.num_hidden_layers:
        if kind not in ("sliding_attention", "full_attention"):
            raise ValueError(f"Unsupported DFlash attention type: {kind}")
        sliding = kind == "sliding_attention"
        causal = raw.get("is_causal")
        c.attention_modes.append((
            sliding if causal is None else bool(causal),
            c.sliding_window - 1 if sliding else -1,
        ))
    return c


class _Norm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match the checkpoint's normalization, including its rounding before scale.
        if x.is_cuda:
            from bigrabbit.kernel.triton.norm import rmsnorm

            return rmsnorm(x, self.weight, self.eps, round_before_scale=True)
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * value.to(x.dtype)


def _pack(*projections):
    # The original checkpoint parameters remain views of the packed rows.
    weight = torch.cat([p.weight for p in projections])
    for p, rows in zip(projections, weight.split([p.out_features for p in projections])):
        p.weight = nn.Parameter(rows, requires_grad=False)
    return weight


class _Attention(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        self.head_dim = config.head_dim
        q_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = _Norm(self.head_dim, config.rms_norm_eps)
        self.k_norm = _Norm(self.head_dim, config.rms_norm_eps)
        self.register_buffer("qkv_weight", None, persistent=False)

    def project(self, hidden, rotary, *, with_query):
        shape = (hidden.shape[0], -1, self.head_dim)
        if self.qkv_weight is not None:
            from bigrabbit.kernel.triton.dflash_linear import linear8
            from bigrabbit.kernel.triton.dflash_rope import norm_rope_

            width = self.q_proj.out_features
            q_heads = width // self.head_dim if with_query else 0
            kv_heads = self.k_proj.out_features // self.head_dim
            weight = self.qkv_weight if with_query else self.qkv_weight[width:]
            qkv = (linear8 if with_query else F.linear)(hidden, weight).view(shape)
            norm_rope_(qkv, self.q_norm.weight, self.k_norm.weight, self.q_norm.eps, q_heads, rotary)
            return qkv.split((q_heads, kv_heads, kv_heads), dim=1)

        key = _rotate(self.k_norm(self.k_proj(hidden).view(shape)), rotary)
        value = self.v_proj(hidden).view(shape)
        query = _rotate(self.q_norm(self.q_proj(hidden).view(shape)), rotary) if with_query else None
        return query, key, value


class _MLP(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.register_buffer("gate_up_weight", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_weight is not None:
            from bigrabbit.kernel.triton.activation import silu_and_mul
            from bigrabbit.kernel.triton.dflash_linear import linear8

            gate_up = F.linear(x, self.gate_up_weight)
            return linear8(silu_and_mul(gate_up, round_before_mul=True), self.down_proj.weight)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self, config: SimpleNamespace):
        super().__init__()
        self.self_attn = _Attention(config)
        self.mlp = _MLP(config)
        self.input_layernorm = _Norm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = _Norm(config.hidden_size, config.rms_norm_eps)
        if config.is_dflash2:
            self.attention_conv = GroupedDynamicCausalConv(
                config.hidden_size, config.conv_kernel_size, config.conv_group_size,
            )
            self.mlp_conv = GroupedDynamicCausalConv(
                config.hidden_size, config.conv_kernel_size, config.conv_group_size,
            )


def _rotate(x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    first, second = x.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return x * cos + rotated * sin


class DFlashModel(nn.Module):
    """Load a DFlash checkpoint without a second embedding or output vocabulary.

    ``project_context`` passes normalized, rotated K and V shaped [T, Hkv, D]
    to ``store(layer, k, v)``. ``forward`` passes Q/K/V to
    ``attend(layer, q, k, v)``; the runtime applies each ``attention_modes``
    (causal, window_left) pair and the usual head_dim**-0.5 attention scale.
    Inputs use packed token rows; attention callbacks own boundaries and padding.
    ``request_starts`` isolates DFlash2 convolutions at each request's first row.
    """

    def __init__(self, path: str | Path, *, dtype: torch.dtype, device: torch.device | str,
                 dense_quant: str = "bf16"):
        super().__init__()
        if dense_quant not in ("bf16", "fp8", "nvfp4"):
            raise ValueError("DFlash dense_quant must be bf16, fp8 or nvfp4")
        self.dense_quant = dense_quant
        self.config = c = read_dflash_config(path)
        self.is_dflash2 = c.is_dflash2
        self.target_layer_ids = c.target_layer_ids
        self.hidden_size = c.hidden_size
        self.mask_token_id = c.mask_token_id
        self.block_size = c.block_size
        self.input_embedding_scale = c.input_embedding_scale
        self.output_multiplier = c.output_multiplier
        self.final_logit_softcapping = c.final_logit_softcapping
        self.attention_modes = c.attention_modes

        # Meta construction avoids holding an uninitialized second weight copy.
        with torch.device("meta"):
            self.layers = nn.ModuleList(_Layer(c) for _ in range(c.num_hidden_layers))
            self.fc = nn.Linear(len(self.target_layer_ids) * c.hidden_size, c.hidden_size, bias=False)
            self.hidden_norm = _Norm(c.hidden_size, c.rms_norm_eps)
            self.norm = _Norm(c.hidden_size, c.rms_norm_eps)
            if self.is_dflash2:
                self.candidate_selector = CandidateSelector(c)
        weights = {}
        codebooks = {f"candidate_selector.{name}_codebook" for name in ("predecessor", "successor")}
        for file in sorted(Path(path).glob("*.safetensors")):
            weights.update({f"{name}.weight" if name in codebooks else name: value.to(device=device, dtype=dtype)
                            for name, value in load_file(file).items()})
        if is_gguf_path(path):
            self.dense_quant, weights = "gguf", self._gguf_weights(path, dtype, device)
        self.load_state_dict(weights, strict=True, assign=True)
        # Drop the loading dictionary so replaced BF16 matrices can be freed one by one.
        del weights
        if dense_quant != "bf16":
            from .dflash_quant import quantize_dense

            quantize_dense(self, dense_quant)
        frequency = 1.0 / (c.rope_theta ** (
            torch.arange(0, c.head_dim, 2, dtype=torch.float32, device=device) / c.head_dim
        ))
        self.register_buffer("inv_freq", frequency, persistent=False)
        self.requires_grad_(False)
        self.packed = (self.is_dflash2 and self.dense_quant == "bf16" and dtype == torch.bfloat16
                       and frequency.is_cuda and c.head_dim == 128 and not c.attention_bias)
        if self.packed:
            for layer in self.layers:
                attn, mlp = layer.self_attn, layer.mlp
                attn.qkv_weight = _pack(attn.q_proj, attn.k_proj, attn.v_proj)
                mlp.gate_up_weight = _pack(mlp.gate_proj, mlp.up_proj)
        self.eval()
        self.weight_bytes = sum(t.numel() * t.element_size() for t in self.state_dict().values())

    def _gguf_weights(self, path: str, dtype: torch.dtype, device) -> dict[str, torch.Tensor]:
        """The file's quantized projections stay packed; everything else takes ``dtype``."""
        from .dflash_quant import GgmlDraftLinear

        weights = {}
        for name, info in dflash_tensors(path, self.config.num_hidden_layers).items():
            module = self.get_submodule(prefix := name.rpartition(".")[0])
            if isinstance(module, nn.Linear) and is_quantized(info.ggml_type):
                with torch.device("meta"):
                    self.set_submodule(prefix, GgmlDraftLinear(*info.ne, info.ggml_type))
                packed = dict(fused(prefix, [info], [packed_rows(info)], info.ne[0]))
                weights.update({key: value.to(device) for key, value in packed.items()})
            else:
                weights[name] = dequantized(info).to(device=device, dtype=dtype)
        return weights

    def _rotary(self, positions: torch.Tensor, dtype: torch.dtype):
        if self.packed:
            from bigrabbit.kernel.triton.dflash_rope import packed_rotary

            return packed_rotary(positions, self.inv_freq, dtype)
        frequencies = positions.float().unsqueeze(-1) * self.inv_freq
        frequencies = torch.cat((frequencies, frequencies), dim=-1)
        return frequencies.cos().to(dtype).unsqueeze(1), frequencies.sin().to(dtype).unsqueeze(1)

    def project_context(
        self,
        features: torch.Tensor,
        positions: torch.Tensor,
        store: Callable[[int, torch.Tensor, torch.Tensor], None],
    ) -> None:
        hidden = self.hidden_norm(self.fc(features))
        rotary = self._rotary(positions, hidden.dtype)
        for index, layer in enumerate(self.layers):
            # Context is shared across layers and does not use input_layernorm.
            _, key, value = layer.self_attn.project(hidden, rotary, with_query=False)
            store(index, key, value)

    def forward(
        self,
        noise_embeddings: torch.Tensor,
        positions: torch.Tensor,
        attend: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        request_starts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = noise_embeddings
        rotary = self._rotary(positions, hidden.dtype)
        for index, layer in enumerate(self.layers):
            attention = layer.self_attn
            normalized = layer.input_layernorm(hidden)
            if self.is_dflash2:
                normalized, attention_kernel = layer.attention_conv.prepare(normalized, request_starts)
            query, key, value = attention.project(normalized, rotary, with_query=True)
            output = attend(index, query, key, value).reshape(hidden.shape[0], -1)
            if self.packed:
                from bigrabbit.kernel.triton.dflash_linear import linear8

                output = linear8(output, attention.o_proj.weight)
            else:
                output = attention.o_proj(output)
            if self.is_dflash2:
                hidden = layer.attention_conv.finish(output, attention_kernel, request_starts, hidden)
            else:
                hidden = hidden + output
            normalized = layer.post_attention_layernorm(hidden)
            if self.is_dflash2:
                normalized, mlp_kernel = layer.mlp_conv.prepare(normalized, request_starts)
            output = layer.mlp(normalized)
            if self.is_dflash2:
                hidden = layer.mlp_conv.finish(output, mlp_kernel, request_starts, hidden)
            else:
                hidden = hidden + output
        return self.norm(hidden)

    def select(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        temperatures: torch.Tensor | None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        return self.candidate_selector.select(hidden, logits, anchor_ids, temperatures, generator)
