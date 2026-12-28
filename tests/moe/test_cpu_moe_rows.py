"""Rows of one step that use the same GGUF expert on the CPU: each result has the bits that the row gets alone."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from bigrabbit.moe.expert_format import ExpertLayout, ExpertMath, GgufExpertState, bind_expert_method
from bigrabbit.third_party.gguf import GGMLQuantizationType, quants

from .test_hybrid_prefill_cpu import SPLIT_REL_ERR, E, H, I, _gguf_banks, _gguf_reference, _rel

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
ROWS = 16


def _q4_k_banks(gen):
    """The same as _gguf_banks. The Python quantizer has no Q4_K, so the codes are random.

    A block of 256 weights takes 144 bytes and begins with two FP16 scales, of the steps and of the offsets."""
    banks, decoded = {}, []
    for name, rows, columns in (("gate_up", 2 * I, H), ("down", H, I)):
        blocks = torch.randint(256, (E, rows, columns // 256, 144), dtype=torch.uint8, generator=gen)
        scales = torch.rand(E, rows, columns // 256, 2, generator=gen) * torch.tensor([3e-4, 2e-3])
        blocks[..., :4] = scales.half().view(torch.uint8)
        banks[name] = blocks.flatten(1)
        decoded.append(torch.from_numpy(quants.dequantize(blocks.flatten(2).numpy(), GGMLQuantizationType.Q4_K)))
    return banks, *decoded


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("kind, make_banks", [("Q4_K", _q4_k_banks), ("Q8_0", _gguf_banks)], ids=["Q4_K", "Q8_0"])
def test_rows_that_share_an_expert_keep_their_bits(kind, make_banks, top_k):
    from bigrabbit.moe.cpu_executor import CpuMoeExecutor

    device, math, gen = torch.device("cuda"), ExpertMath(), torch.Generator().manual_seed(0)
    banks, gate_up, down = make_banks(gen)
    cache = SimpleNamespace(quant_format="gguf", bank_sources={name: [bank.pin_memory()] for name, bank in banks.items()},
                            host_shared={}, num_layers=1, num_experts=E, decode_target="cpu", cpu_executor=None)
    state = GgufExpertState(((int(GGMLQuantizationType[kind]),) * 2,), H, I)
    method = bind_expert_method(math, ExpertLayout("gguf", H, I, E), state, device=device, backend="hybrid")
    executor = CpuMoeExecutor(cache, top_k=top_k, math=math, num_threads=4, max_tokens=ROWS, device=device, expert_method=method)

    def step(x, weights, ids):
        return executor.decode(0, x.to(device), weights.to(device), ids.to(device)).cpu()

    size = torch.ones(ROWS, 1)
    size[[0, 7, 13]], size[[1, 8]], size[[5, 15]] = 30, 0, 0.03
    one = torch.tensor([[3, 5]]).expand(ROWS, 2)
    two = torch.where(torch.arange(ROWS)[:, None] % 3 == 1, torch.tensor([5, 6]), one)
    for draw in range(24):  # results are rounded to BF16, which hides most differences in the last bits of FP32
        x = torch.randn(ROWS, H, generator=gen) * (size if draw % 2 else 1)
        x, weights = x.bfloat16(), torch.rand(ROWS, top_k, generator=gen) * 0.6 + 0.2
        ids = (two if draw % 4 > 1 else one)[:, :top_k].int()
        alone = torch.cat([step(x[i:i + 1], weights[i:i + 1], ids[i:i + 1]) for i in range(ROWS)])
        used = x.any(1)
        assert _rel(alone.float()[used], _gguf_reference(x, weights, ids, gate_up, down)[used]) < SPLIT_REL_ERR
        for rows in range(1, ROWS + 1):
            together = step(x[:rows], weights[:rows], ids[:rows])
            different = (together.view(torch.uint8) != alone[:rows].view(torch.uint8)).any(1).nonzero().flatten()
            assert not len(different), f"{rows} rows on experts {ids[:rows].tolist()}: rows {different.tolist()} differ"
