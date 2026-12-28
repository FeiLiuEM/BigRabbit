import torch

from bigrabbit.moe.fused_nvfp4 import fused_experts_nvfp4
from check_nvfp4003 import params, reference


H, I, K = 2048, 512, 8


def half_params(e, rows, cols):
    packed, scale, factor = params(e, rows, cols, False)
    return packed, scale, factor.half()


def run(m, e, first, down):
    x = torch.randn(m, H, dtype=torch.bfloat16, device="cuda")
    logical = torch.rand(m, e, device="cuda").topk(K).indices.sort().values.int()
    order = torch.arange(e, dtype=torch.int32, device="cuda") ^ 1
    physical = order[logical]
    w = torch.arange(1, K + 1, device="cuda", dtype=torch.float32).repeat(m, 1)
    w /= w.sum(dim=1, keepdim=True)
    gu32 = (*first[:2], first[2].float())
    down32 = (*down[:2], down[2].float())
    full = reference(x, gu32, down32, w, physical)
    masked_w = w[-1:].clone()
    masked_w[:, -2:] = 0
    partial = reference(x[-1:], gu32, down32, masked_w, physical[-1:])
    failed = 0
    for position, ref, tail in zip(("after", "before"), full, partial):
        opts = {"apply_router_weight_on_input": True} if position == "before" else {}
        for mode, dropped in (("direct", 0), ("mapped", 0), ("partial", 2), ("tail", K)):
            ids = physical if mode == "direct" else logical.clone()
            if mode != "direct":
                opts["expert_map"] = order
            expected = ref.clone()
            if dropped:
                ids[-1, -dropped:] = -1
                expected[-1] = 0 if dropped == K else tail[0]
            out = fused_experts_nvfp4(x, *first, *down, w, ids, e, **opts)
            if out.shape != (m, H) or out.dtype != torch.bfloat16:
                raise ValueError((out.shape, out.dtype))
            if mode == "mapped":
                normal = out.clone()
            changed = ((out[:-1].view(torch.int16) != normal[:-1].view(torch.int16))
                       .sum().item() if dropped else 0)
            nonzero = out[-1].count_nonzero().item() if dropped == K else 0
            diff = out.float() - expected
            denom = expected.norm(dim=1)
            rel = (diff.norm(dim=1) / denom.masked_fill(denom == 0, 1)).max().item()
            peak = diff.abs().max().item()
            print(f"{m=} {e=} {position} {mode} max_row_rel_l2={rel:.7g} "
                  f"max_abs={peak:.7g} {changed=} {nonzero=}", flush=True)
            failed += not (rel <= 0.02 and changed == 0 and nonzero == 0)
    return failed


def main():
    torch.manual_seed(206)
    torch.backends.cuda.matmul.allow_tf32 = False
    failed = 0
    for e in (8, 256):
        first = half_params(e, 2 * I, H)
        down = half_params(e, H, I)
        for m in (1, 4, 8, 24):
            failed += run(m, e, first, down)
    print(f"cases=64 {failed=}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
