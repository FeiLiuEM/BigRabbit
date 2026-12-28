import argparse
from math import sqrt

import torch
import torch.nn.functional as F

from bigrabbit.moe.fused_nvfp4 import fused_experts_nvfp4


def params(e, rows, cols, known):
    shape = (e, rows, cols // 2)
    blocks = (e, rows, cols // 16)
    if known:
        packed = torch.full(shape, 0x22, device="cuda", dtype=torch.uint8)
        scale = torch.ones(blocks, device="cuda")
        factor = torch.full((e, rows), 1 / cols, device="cuda")
    else:
        packed = torch.randint(256, shape, device="cuda", dtype=torch.uint8)
        scale = torch.rand(blocks, device="cuda").add_(0.25)
        factor = (torch.rand(e, rows, device="cuda") + 0.5) / (2 * sqrt(cols))
    return packed, scale.to(torch.float8_e4m3fn), factor


def reference(x, first, down, weights, ids):
    positive = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    table = torch.tensor(positive + [-v for v in positive], device="cuda")

    def decode(params, expert):
        packed, scale, factor = params
        p = packed[expert]
        codes = torch.stack((p & 15, p >> 4), dim=-1).reshape(*p.shape[:2], -1, 16)
        scales = scale.view(torch.uint8)[expert].view(torch.float8_e4m3fn).float()
        blocks = table[codes.long()].mul_(scales.unsqueeze(-1))
        return blocks.flatten(2).mul_(factor[expert].unsqueeze(-1))

    x = x.float()
    after, before = torch.zeros_like(x), torch.zeros_like(x)
    for expert, w in zip(ids.T, weights.T):
        w = w[:, None]
        gate, up = torch.bmm(decode(first, expert), x.unsqueeze(-1)).squeeze(-1).chunk(2, dim=1)
        activated = torch.stack((F.silu(gate) * up, F.silu(gate * w) * (up * w)), dim=-1)
        y = torch.bmm(decode(down, expert), activated)
        after.add_(y[..., 0] * w)
        before.add_(y[..., 1])
    return after, before


def run(m, h, i, k, e, known, baseline, saving):
    torch.manual_seed(206)
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    if known:
        x.fill_(1)
    scores = torch.randn(m, e, device="cuda")
    ids = scores.topk(k).indices.sort().values
    weights = scores.gather(1, ids).softmax(dim=1)
    ids = ids.int()
    first = params(e, 2 * i, h, known)
    down = params(e, h, i, known)
    refs = reference(x, first, down, weights, ids)
    failed = 0
    for position, ref in zip(("after", "before"), refs):
        name = f"{m=} {h=} {i=} {k=} {e=} {known=} {position}"
        options = {"apply_router_weight_on_input": True} if position == "before" else {}
        out = fused_experts_nvfp4(x, *first, *down, weights, ids, num_experts=e, **options)
        if out.shape != (m, h) or out.dtype != torch.bfloat16:
            raise ValueError((name, out.shape, out.dtype))
        diff = out.float() - ref
        rel = (diff.norm() / ref.norm()).item()
        peak = diff.abs().max().item()
        bits = out.cpu().view(torch.int16)
        if saving:
            baseline[name] = bits
        changed = (bits != baseline[name]).sum().item()
        print(f"{name} rel_l2={rel:.7g} max_abs={peak:.7g} {changed=}", flush=True)
        failed += not (rel <= 0.02 and changed == 0)
    return failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "check"))
    parser.add_argument("file")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    saving = args.action == "save"
    baseline = {} if saving else torch.load(args.file, map_location="cpu", weights_only=True)
    shapes = ((8, 128, 64, 2, 4), (16, 256, 128, 4, 8), (8, 2048, 512, 8, 256),
              (8, 256, 128, 2, 4), (16, 128, 64, 2, 8))
    failed = sum(run(*shape, known, baseline, saving) for shape in shapes for known in (True, False))
    if saving:
        torch.save(baseline, args.file)
    print(f"cases={len(baseline)} {failed=}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
