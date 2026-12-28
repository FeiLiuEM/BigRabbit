"""Muse Glimmer 1.5 image encoder. See NOTICE for attribution."""

import torch
import torch.nn.functional as F

from bigrabbit.layers import BaseOP, LinearReplicated, OPList
from bigrabbit.layers.ggml_linear import GgmlLinear
from bigrabbit.layers.mla import IndexerLayerNorm as LayerNorm
from bigrabbit.models.gguf.types import segment_param
from bigrabbit.utils import torch_dtype


class PackedLinear(GgmlLinear):
    """A matrix in packed ggml rows, expanded for each call. The packed kernels would also
    quantize the activations and change the image features."""

    def __init__(self, in_features, output_sizes, part_types):
        super().__init__(in_features, output_sizes, part_types)
        self.bias = torch.empty(sum(output_sizes), dtype=torch.bfloat16)  # as the rest of the tower
        self._in_features = in_features

    def forward(self, x):
        from bigrabbit.kernel import ggml

        weight = torch.empty(len(self.bias), self._in_features, dtype=self.bias.dtype, device=x.device)
        for i, s in enumerate(self._segments):
            ggml.dequantize(getattr(self, segment_param(i))[:s.rows], s.ggml_type, self._in_features,
                            out=weight[s.out_start:s.out_start + s.rows])
        return F.linear(x, weight, self.bias)


class PositionTable(BaseOP):
    def __init__(self, vc):
        self.weight = torch.empty(vc.pos_emb_side**2, vc.hidden_size)
        self._side = vc.pos_emb_side

    def forward(self, grid):
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights

        rows, weights = get_vision_interpolation_indices_and_weights(
            grid, self._side, mode="bilinear", align_corners=False, spatial_merge_size=1, padding="zeros")
        device = self.weight.device
        return F.embedding_bag(rows.to(device), self.weight.float(), mode="sum",
                               per_sample_weights=weights.to(device))


class PatchEmbedder(BaseOP):
    def __init__(self, vc):
        self.patch_embedding = LinearReplicated(
            vc.temporal_patch_size * 3 * vc.patch_size**2, vc.hidden_size, False)
        self.position_embedding_table = PositionTable(vc)

    def forward(self, pixels, grid):
        x = self.patch_embedding.forward(pixels)
        return x + self.position_embedding_table.forward(grid).to(x.dtype)


class Attention(BaseOP):
    def __init__(self, vc):
        self.qkv = LinearReplicated(vc.hidden_size, 3 * vc.hidden_size, True)
        self.proj = LinearReplicated(vc.hidden_size, vc.hidden_size, True)
        self._heads = vc.num_heads

    def forward(self, x, rope, segments):
        from transformers.models.muse_glimmer.modeling_muse_glimmer import apply_rotary_pos_emb_vision

        rows = len(x)
        q, k, v = self.qkv.forward(x).view(rows, 3, self._heads, -1).unbind(1)
        q, k = apply_rotary_pos_emb_vision(q, k, *rope)
        parts = (t.transpose(0, 1).unsqueeze(0).split(segments, dim=2) for t in (q, k, v))
        y = torch.cat([F.scaled_dot_product_attention(*part) for part in zip(*parts)], dim=2)
        return self.proj.forward(y[0].transpose(0, 1).reshape(rows, -1))


class MLP(BaseOP):
    def __init__(self, vc):
        self.fc1 = LinearReplicated(vc.hidden_size, vc.intermediate_size, True)
        self.fc2 = LinearReplicated(vc.intermediate_size, vc.hidden_size, True)

    def forward(self, x):
        return self.fc2.forward(F.gelu(self.fc1.forward(x)))


class Block(BaseOP):
    def __init__(self, vc):
        # The reference fixes this eps in code; vc.layer_norm_eps covers only ln_pre and ln_post.
        self.norm1 = LayerNorm(vc.hidden_size, eps=1e-5)
        self.attn = Attention(vc)
        self.norm2 = LayerNorm(vc.hidden_size, eps=1e-5)
        self.mlp = MLP(vc)

    def forward(self, x, rope, segments):
        x = x + self.attn.forward(self.norm1.forward(x), rope, segments)
        return x + self.mlp.forward(self.norm2.forward(x))


class Adapter(BaseOP):
    def __init__(self, vc):
        self.fc1 = LinearReplicated(vc.hidden_size * vc.merge_size**2, vc.projector_hidden_size, False)
        self.fc2 = LinearReplicated(vc.projector_hidden_size, vc.projector_hidden_size, False)

    def forward(self, x):
        return F.gelu(self.fc2.forward(F.gelu(self.fc1.forward(x))))


class MuseGlimmerVision(BaseOP):
    # What the start's trial of the encoder (Engine._probe_image) reserved for the largest image,
    # 0.92 GiB for 4,096 tokens, for each of its tokens.
    TOKEN_BYTES = 236 << 10

    # The text may compute in fp16; activations inside the blocks exceed its range.
    @torch_dtype(torch.bfloat16)
    def __init__(self, vc):
        self.patch_embedder = PatchEmbedder(vc)
        self.ln_pre = LayerNorm(vc.hidden_size, vc.layer_norm_eps)
        self.layers = OPList([Block(vc) for _ in vc.layer_types])
        self.ln_post = LayerNorm(vc.hidden_size, vc.layer_norm_eps)
        self.adapter = Adapter(vc)
        self.projection = LinearReplicated(vc.projector_hidden_size, vc.text_hidden_size, False)
        self._config = vc

    def _rope(self, grid, order, device):
        from transformers.vision_utils import get_vision_position_ids

        vc = self._config
        positions = get_vision_position_ids(grid, 1).flip(-1)[order] + 1  # (column, row), from 1
        axis = vc.hidden_size // vc.num_heads // 2
        frequencies = 1.0 / vc.rope_theta ** (torch.arange(0, axis, 2).float() / axis)
        angles = (positions[..., None] * frequencies).flatten(1).repeat(1, 2).to(device)
        return angles.cos(), angles.sin()

    @torch.inference_mode()
    def forward(self, item):
        from transformers.vision_utils import get_vision_window_index

        vc, pixels = self._config, item.feature
        grid = torch.tensor([item.grid_thw])
        _, h, w = item.grid_thw
        # Windowed layers attend within tiles the size of the position table. Rows stay in tile
        # order through all layers.
        order, bounds = get_vision_window_index(
            grid, spatial_merge_size=1, window_size=vc.pos_emb_side * vc.patch_size, patch_size=vc.patch_size)
        rope = self._rope(grid, order, pixels.device)
        segments = {"window_attention": bounds.diff().tolist(), "full_attention": [h * w]}

        x = self.ln_pre.forward(self.patch_embedder.forward(pixels, grid))[order.to(pixels.device)]
        for kind, block in zip(vc.layer_types, self.layers.op_list):
            x = block.forward(x, rope, segments[kind])
        x = self.ln_post.forward(x[order.argsort().to(pixels.device)])

        m = vc.merge_size
        x = x.view(h // m, m, w // m, m, -1).permute(0, 2, 4, 1, 3).reshape(h * w // m**2, -1)
        x = self.projection.forward(self.adapter.forward(x))
        return F.rms_norm(x, x.shape[-1:], eps=vc.text_rms_norm_eps)
