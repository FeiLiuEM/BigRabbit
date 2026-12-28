import argparse
from statistics import median

import torch

from bigrabbit.kernel.moe_impl import moe_sum_reduce_triton


def cases():
    for m in (1, 2, 4, 6, 8, 9, 16, 32, 64, 128, 151, 217, 256, 257, 1024):
        for h in (2048, 2560, 3072, 4096, 7168):
            yield m, 8, h, torch.bfloat16
    for m in (1, 8, 151, 257):
        yield m, 8, 4096, torch.float16
        for k, h in ((4, 2048), (6, 4096), (10, 2560)):
            for dtype in (torch.bfloat16, torch.float16):
                yield m, k, h, dtype


def graph_time(x, out, original):
    graph = torch.cuda.CUDAGraph()
    x.zero_()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(32):
            moe_sum_reduce_triton(x, out)
    graph.replay()
    x.copy_(original)
    out.fill_(float("nan"))
    graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(8):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (8 * 32))
    return median(samples)


def run(m, k, h, dtype, name, baseline, saving):
    generator = torch.Generator(device="cuda").manual_seed(303)
    original = torch.randn((m, k, h), device="cuda", dtype=dtype, generator=generator)
    original[:, 0, :2] = 16
    original[:, 1, 0] = 2**-9
    original[:, 1, 1] = 2**-21
    original[:, 2, :2] = -16
    original[:, 3:, :2] = 0
    acc = original[:, 0].float()
    for j in range(1, k):
        acc.add_(original[:, j])
    expected = acc.to(dtype)
    x = original.clone()
    out = torch.full_like(expected, float("nan"))
    failures = []
    for mode in ("eager", "graph"):
        if mode == "eager":
            if moe_sum_reduce_triton(x, out) is not None:
                failures.append("return")
            if saving:
                baseline[name] = out.cpu()
        else:
            us = graph_time(x, out, original)
        checks = [("input", x, original), ("fp32", out, expected)]
        if not saving or mode == "graph":
            checks.append(("baseline", out, baseline[name].cuda()))
        for label, actual, target in checks:
            if not torch.equal(actual.view(torch.int16), target.view(torch.int16)):
                failures.append(f"{mode}/{label}")
    print(f"{name} us/call={us:.3f} failures={failures}", flush=True)
    return bool(failures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "check"))
    parser.add_argument("file")
    args = parser.parse_args()
    saving = args.action == "save"
    baseline = {} if saving else torch.load(args.file, map_location="cpu", weights_only=True)
    failed = 0
    for m, k, h, dtype in cases():
        name = f"{m}x{k}x{h} {dtype}"
        failed += run(m, k, h, dtype, name, baseline, saving)
    if saving:
        torch.save(baseline, args.file)
    print(f"cases={len(baseline)} {failed=}")
    return int(bool(failed))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        raise SystemExit(main())
