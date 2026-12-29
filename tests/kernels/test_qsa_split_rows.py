import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("with_mass", [False, True])
def test_qsa_split_rows(with_mass):
    from bigrabbit.kernel.triton.qsa import qsa_sparse_paged_attention

    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(1228)
    q = torch.randn(512, 8, 256, device=device, dtype=torch.bfloat16, generator=rng)

    def quantized_cache():
        x = torch.randn(8, 64, 1, 256, device=device, generator=rng)
        scale = x.abs().amax(-1) / 127
        return (x / scale[..., None]).round().to(torch.int8), scale.bfloat16()

    k, k_scale = quantized_cache()
    v, v_scale = quantized_cache()
    pages = torch.arange(8, device=device, dtype=torch.int32)[None, :]
    req = torch.zeros(512, device=device, dtype=torch.int32)
    col = torch.arange(2051, device=device, dtype=torch.int32)
    indices = torch.where(col <= col[:512, None], col, -1)

    def run(boundaries, **kwargs):
        out = torch.empty_like(q)
        mass = torch.empty(512, 513, device=device, dtype=torch.float32) if with_mass else None
        start = 0
        for end in boundaries:
            rows = slice(start, end)
            qsa_sparse_paged_attention(
                q[rows], k, v, indices[rows], pages, req[rows], out[rows],
                k_scale=k_scale, v_scale=v_scale,
                group_mass=mass[rows] if with_mass else None, **kwargs,
            )
            start = end
        return out, mass

    ref_out, ref_mass = run([512])
    for cut in (510, 416):
        out, mass = run([cut, 512], split_rows=512)
        assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16)), cut
        if with_mass:
            assert torch.equal(mass.view(torch.int32), ref_mass.view(torch.int32)), cut
