"""Compare direct CUDA attention against dense, causal FP32 PyTorch attention."""

import math

import pytest


@pytest.mark.parametrize("window,remap", [(None, False), (32, False), (32, True)])
def test_paged_attention_accuracy(window, remap):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from bigrabbit.kernel.triton.attention import paged_attention

    rng = torch.Generator().manual_seed(206)
    width = 96
    count = 7 * width
    scale = 1 / math.sqrt(64)
    table = torch.randperm(count, generator=rng, dtype=torch.int32).view(7, width)
    slots = torch.tensor([4, 6, 2, 1, 3], dtype=torch.int64)
    requests = torch.tensor([3, 0, 4, 2, 1, 3], dtype=torch.int32)
    positions = torch.tensor([31, 0, 63, 64, 78, 32], dtype=torch.int32)
    mapping = torch.randperm(count, generator=rng, dtype=torch.int32) if remap else None
    q = torch.randn(len(requests), 4, 64, generator=rng, dtype=torch.float32)
    k, v = torch.randn(2, count, 2, 64, generator=rng, dtype=torch.float32)

    # CPU reference uses the whole history with a causal mask, independent of page order.
    history = table[slots[requests]]
    if remap:
        history = mapping[history]
    keys = k[history].repeat_interleave(2, dim=2)
    values = v[history].repeat_interleave(2, dim=2)
    age = positions[:, None] - torch.arange(width)
    valid = age >= 0
    if window:
        valid &= age < window
    scores = torch.einsum("bhd,bthd->bht", q, keys) * scale
    weights = scores.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
    expected = torch.einsum("bht,bthd->bhd", weights, values)

    out = torch.full_like(q, torch.nan, device="cuda") if remap else None
    result = paged_attention(
        q.cuda(),
        k.cuda(),
        v.cuda(),
        torch.arange(len(slots) + 1, dtype=torch.int32, device="cuda"),
        torch.empty(0, dtype=torch.int32, device="cuda"),
        requests.cuda(),
        positions.cuda(),
        scale,
        sliding_window=window,
        page_table=table.cuda(),
        table_idx=slots.cuda(),
        slot_mapping=mapping.cuda() if remap else None,
        out=out,
    )
    actual = out if remap else result
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-4)
