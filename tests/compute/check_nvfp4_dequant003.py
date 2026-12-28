import argparse
from itertools import permutations

import torch

from bigrabbit.kernel.triton.nvfp4_dequant import dequant_nvfp4
from check_nvfp4003 import params


def run(shape, known, baseline, saving):
    m, h, i, k, e = shape
    torch.manual_seed(206)
    # Match the hidden-state draw in the fused projection cases.
    torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    scores = torch.randn(m, e, device="cuda")
    slots = scores.topk(k).indices[0].sort(descending=True).values.int()
    table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                          -0., -.5, -1., -1.5, -2., -3., -4., -6.], device="cuda")
    failed = 0
    for rows, cols in ((2 * i, h), (h, i)):
        name = f"{e=} {rows=} {cols=} {k=} {known=}"
        packed, scale, factor = params(e, rows, cols, known)
        p = packed[slots].int()
        codes = torch.stack((table[p % 16], table[p // 16]), dim=-1).flatten(-2)
        s = scale.view(torch.uint8)[slots].view(torch.float8_e4m3fn).float()
        terms = {"code": codes, "scale": s.repeat_interleave(16, dim=-1),
                 "global": factor[slots, :, None]}
        out = dequant_nvfp4(packed, scale, factor, slots, dtype=torch.bfloat16)
        if out.shape != (k, rows, cols) or out.dtype != torch.bfloat16:
            raise ValueError((name, out.shape, out.dtype))
        counts = {}
        for a, b, c in permutations(terms):
            product = (terms[a] * terms[b]) * terms[c]
            order = f"{a}*{b}*{c}"
            counts[order] = (out != product.bfloat16()).sum().item()
            if order == "code*scale*global":
                ref = product
        wrong = counts["code*scale*global"]
        best = min(counts, key=counts.get)
        print(f"{name} {counts=} {best=} minimum={counts[best]}")
        diff = out.float() - ref
        rel = (diff.norm() / ref.norm()).item()
        peak = diff.abs().max().item()
        bits = out.cpu().view(torch.int16)
        if saving:
            baseline[name] = bits
        changed = (bits != baseline[name]).sum().item()
        print(f"{name} rel_l2={rel:.7g} max_abs={peak:.7g} {wrong=} {changed=}", flush=True)
        failed += bool(wrong or changed)
    return failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "check"))
    parser.add_argument("file")
    args = parser.parse_args()
    saving = args.action == "save"
    baseline = {} if saving else torch.load(args.file, map_location="cpu", weights_only=True)
    shapes = ((8, 128, 64, 2, 4), (16, 256, 128, 4, 8), (8, 2048, 512, 8, 256))
    failed = sum(run(shape, known, baseline, saving) for shape in shapes for known in (True, False))
    if saving:
        torch.save(baseline, args.file)
    print(f"cases={len(baseline)} {failed=}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
