import argparse
from itertools import product

import torch

from bigrabbit.moe.fused import fused_topk


def run(m, config, dtype, norm, baseline, saving):
    experts, k = config
    name = f"{m}x{experts} k={k} {dtype} norm={int(norm)}"
    rng = torch.Generator(device="cuda").manual_seed(206)
    hidden = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16, generator=rng)
    scores = torch.randn(m, experts, device="cuda", dtype=dtype, generator=rng)
    if m == 8 and experts == 128 and dtype == torch.float32 and norm:
        scores[0].zero_()
    args = hidden, scores, k, norm
    full = fused_topk(*args)
    if saving:
        baseline[name] = tuple(t.cpu() for t in full)
    old_w, old_ids = baseline[name]
    failures = []

    def verify(out, n, mode):
        w, ids = out
        label = f"{mode}/{n}"
        if not (w.shape == ids.shape == (m, k) and w.is_contiguous() and ids.is_contiguous()
                and w.dtype == torch.float32 and ids.dtype == torch.int32):
            failures.append(label + "/layout")
            return
        w, ids = w.cpu(), ids.cpu()
        if not torch.equal(w[:n].view(torch.int32), old_w[:n].view(torch.int32)):
            failures.append(label + "/weights")
        if not torch.equal(ids[:n], old_ids[:n]):
            failures.append(label + "/ids")
        if (ids[n:] != -1).any():
            failures.append(label + "/padding")

    verify(full, m, "full")
    count = torch.tensor([m], device="cuda", dtype=torch.int32)
    sizes = (0, m // 2, m) if m > 1 else (0, m)
    for n in sizes:
        count.fill_(n)
        verify(fused_topk(*args, count), n, "eager")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = fused_topk(*args, count)
    for n in sizes:
        count.fill_(n)
        graph.replay()
        verify(outputs, n, "graph")
    if failures:
        print(name, failures, flush=True)
    return bool(failures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "check"))
    parser.add_argument("file")
    args = parser.parse_args()
    saving = args.action == "save"
    baseline = {} if saving else torch.load(args.file, map_location="cpu", weights_only=True)
    configs = ((64, 4), (128, 8), (256, 8), (384, 8), (512, 10))
    cases = product((1, 8, 151, 1023, 1024, 1025), configs,
                    (torch.float32, torch.bfloat16), (True, False))
    failed = sum(run(*case, baseline, saving) for case in cases)
    if saving:
        torch.save(baseline, args.file)
    print(f"cases={len(baseline)} {failed=}")
    return int(bool(failed))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        raise SystemExit(main())
