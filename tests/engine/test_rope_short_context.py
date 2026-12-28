"""An engine with a short context, MTP drafts and CUDA graphs looks up no position past its rope tables."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pytest
import torch
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
H, HEADS, HEAD, EXPERTS, WIDTH, INDEX, RANK = 256, 4, 256, 8, 64, 128, 32
SHORT, ALIGNED = 80, 128  # Flash-Next has KV pages of 64 tokens


def _checkpoint(path):
    """A small Flash-Next. The engine makes up the weights, but it reads those of the MTP layer from a file."""
    text = {
        "hidden_size": H, "num_hidden_layers": 4, "num_attention_heads": HEADS, "max_position_embeddings": 4096, "vocab_size": 512,
        "eos_token_id": 0, "num_experts": EXPERTS, "num_experts_per_tok": 2, "moe_intermediate_size": WIDTH,
        "shared_expert_intermediate_size": WIDTH, "linear_num_key_heads": 2, "linear_num_value_heads": 4, "indexer_head_dim": INDEX,
        "indexer_kv_heads": 1, "indexer_n_heads": 4, "indexer_budget": 2048, "indexer_compress_ratio": 4, "hc_lowrank": RANK,
        "ple_layer_ids": [2], "ngram_vocab_size_base": 4096, "split_ngram_parts": 4, "mtp_num_hidden_layers": 1,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}}
    config = {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp", "text_config": text}
    (path / "config.json").write_text(json.dumps(config))
    shapes = {
        "fc_embedding.weight": (H, H), "fc_hidden.weight": (H, H), "pre_fc_norm_embedding.weight": (H,), "pre_fc_norm_hidden.weight": (4 * H,),
        "layers.0.mlp.gate.weight": (EXPERTS, H), "layers.0.mlp.shared_expert_gate.weight": (1, H),
        "layers.0.mlp.experts.gate_up_proj": (EXPERTS, 2 * WIDTH, H), "layers.0.mlp.experts.down_proj": (EXPERTS, H, WIDTH),
        "layers.0.self_attn.q_proj.weight": (2 * HEADS * HEAD, H), "layers.0.self_attn.o_proj.weight": (H, HEADS * HEAD),
        "layers.0.self_attn.indexer.index_qk_proj.weight": (5 * INDEX, H), "layers.0.mlp.shared_expert.down_proj.weight": (H, WIDTH)}
    shapes |= {f"layers.0.mlp.shared_expert.{name}_proj.weight": (WIDTH, H) for name in ("gate", "up")}
    shapes |= {f"layers.0.self_attn.{name}_proj.weight": (2 * HEAD, H) for name in "kv"}
    shapes |= {f"layers.0.self_attn.{name}_norm.weight": (HEAD,) for name in "qk"}
    shapes |= {f"layers.0.self_attn.indexer.{name}_layernorm.weight": (INDEX,) for name in "qk"}
    for part in ("hyper_connection_mixer", "layers.0.attn_hyper_connection", "layers.0.mlp_hyper_connection"):
        shapes |= {f"{part}.hc_norm.weight": (4 * H,), f"{part}.input_mix_weight_down.weight": (RANK, 4 * H),
                   f"{part}.input_mix_weight_up.weight": (4 * H, RANK), f"{part}.block_inject_weight.weight": (4, 4 * H)}
    del shapes["hyper_connection_mixer.block_inject_weight.weight"]
    generator = torch.Generator().manual_seed(0)
    tensors = {f"mtp.{name}": (torch.randn(shape, generator=generator) / 16 if len(shape) > 1 else torch.ones(shape)).bfloat16()
               for name, shape in shapes.items()}
    save_file(tensors, path / "mtp.safetensors")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "mtp.safetensors")}))


def _serve(path, context):
    """The replies to prompts that end with the short context, and (largest position, rows) of every rope table in use."""
    from bigrabbit.core import SamplingParams
    from bigrabbit.layers.rotary import RotaryEmbedding
    from bigrabbit.llm import LLM

    forward, largest = RotaryEmbedding.forward, {}

    def recorded(rope, positions, query, key):
        # On the GPU, so that a captured graph records the positions of each replay
        seen = largest.setdefault(rope, torch.zeros((), dtype=torch.int64, device=positions.device))
        seen.copy_(torch.maximum(seen, positions.max()))
        return forward(rope, positions, query, key)

    RotaryEmbedding.forward = recorded
    torch.manual_seed(0)
    llm = LLM(str(path), use_dummy_weight=True, text_model_only=True, safety_config="off", dense_quantization="bf16",
              moe_backend="offload", moe_cache_size=32, runtime_cache_gib=1, prefix_cache_host_gib=0, max_seq_len_override=context,
              max_extend_tokens=64,  # one prefill tile for both contexts: random weights turn the rounding of another split into other tokens
              max_running_req=32, cuda_graph_max_bs=32, speculative_method="mtp", speculative_num_steps=2)
    replies = [llm.generate([[5 + i % 7 for i in range(length)]], SamplingParams(temperature=0, max_tokens=SHORT - length, ignore_eos=True))
               for length in (60, 71, 77, 79)]
    tables = [(int(seen), len(rope._cos_sin_cache)) for rope, seen in largest.items()]
    llm.shutdown()
    return [reply[0]["token_ids"] for reply in replies], tables


def test_short_contexts_stay_in_the_rope_table(tmp_path):
    _checkpoint(tmp_path)
    # A process per engine: the engine binds its card before CUDA starts
    def run_isolated(context):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            return pool.submit(_serve, tmp_path, context).result()

    short, short_tables = run_isolated(SHORT)
    aligned, aligned_tables = run_isolated(ALIGNED)
    assert [len(reply) for reply in short] == [20, 9, 3, 1]
    assert short == aligned
    tables = short_tables + aligned_tables
    assert short_tables and all(largest < rows for largest, rows in tables), f"(largest position, rows of its rope table): {tables}"
