import argparse
from statistics import median

import torch

from bigrabbit.kernel.triton.router_streaming import streaming_router


def cases():
    for experts, k in ((64, 4), (128, 8), (256, 8), (384, 8), (512, 8), (512, 10)):
        for rows in (1, 2, 7, 8, 16, 32, 126, 151, 256, 4096):
            yield rows, experts, k, True, torch.float32, "random"
        yield 16, experts, k, True, torch.bfloat16, "random"
        yield 7, experts, k, False, torch.bfloat16, "padded"
        yield 151, experts, k, True, torch.float32, "padded"
        yield 2, experts, k, True, torch.float32, "ties"
        yield 8, experts, k, False, torch.float32, "close"


def inputs(rows, experts, k, norm, dtype, kind):
    width = experts + (16 if kind == "padded" else 0)
    x = torch.randn(rows, width, generator=torch.Generator().manual_seed(303))
    if kind == "ties":
        x[:, ::2] = 8
    if kind == "close":
        x[:, :k + 1] = 8 + torch.arange(k + 1) * 2**-20
    x = x.to(device="cuda", dtype=dtype)[:, :experts]
    scores = x.float()
    ids = scores.argsort(descending=True, stable=True)[:, :k].sort().values
    weights = (scores.gather(1, ids).softmax(1) if norm
               else scores.softmax(1).gather(1, ids))
    return x, weights.cpu(), ids.int().cpu()


def replay(x, k, norm, name, timed):
    buf = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype).zero_()
    graph = torch.cuda.CUDAGraph()
    count = 32 if timed else 1
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(count):
            outputs = streaming_router(buf, k, norm)
    buf.copy_(x)
    graph.replay()
    if timed:
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(5):
            start.record()
            for _ in range(16):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / (16 * count))
        print(f"{name} us/call={median(samples):.3f}")
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "check"))
    parser.add_argument("file")
    args = parser.parse_args()
    saving = args.action == "save"
    baseline = {} if saving else torch.load(args.file, map_location="cpu", weights_only=True)
    run = unsupported = changed = violations = 0
    for case in cases():
        rows, experts, k, norm, dtype, kind = case
        x, ref_w, ref_ids = inputs(*case)
        timed = kind == "random" and dtype == torch.float32 and rows in (1, 8, 32, 126, 151, 256)
        for mode in ("eager", "graph"):
            name = f"{rows}x{experts} k={k} norm={int(norm)} {dtype} {kind} {mode}"
            if not saving and isinstance(baseline[name], str):
                print(name, "baseline unsupported", baseline[name])
                unsupported += 1
                if mode == "eager":
                    break
                continue
            try:
                out = (streaming_router(x, k, norm) if mode == "eager"
                       else replay(x, k, norm, name, timed))
                w, ids = (t.cpu() for t in out)
            except Exception as exc:
                error = f"{type(exc).__name__} {str(exc)[:300]}"
                if saving:
                    baseline[name] = error
                    unsupported += 1
                    print(name, "baseline unsupported", error)
                else:
                    changed += 1
                    print(name, "failed", error)
                break
            run += 1
            if saving:
                baseline[name] = w, ids
            else:
                old_w, old_ids = baseline[name]
                if not (torch.equal(w, old_w) and torch.equal(ids, old_ids)
                        and w.dtype == old_w.dtype and ids.dtype == old_ids.dtype):
                    changed += 1
                    print(name, "baseline differs", "weights equal", torch.equal(w, old_w),
                          "ids equal", torch.equal(ids, old_ids))
            valid = (w.dtype == torch.float32 and ids.dtype == torch.int32
                     and w.shape == ids.shape == ref_ids.shape)
            if not valid or not torch.equal(ids, ref_ids) or not torch.allclose(
                    w, ref_w, rtol=1e-5, atol=1e-7):
                violations += 1
                print(name, "rule mismatch", "shape/dtype valid", valid,
                      "ids equal", torch.equal(ids, ref_ids),
                      "max weight error", (w - ref_w).abs().max().item() if valid else None)
    if saving:
        torch.save(baseline, args.file)
    print(f"{run=} {unsupported=} {changed=} {violations=}")
    return int(not run or changed or violations)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        raise SystemExit(main())
