import argparse
from functools import partial
from itertools import product

import torch

from bigrabbit.kernel import ggml


def packed(kind, shape, k):
    block, size, scales = {8: (32, 34, 1), 12: (256, 144, 2),
                           17: (256, 74, 1), 18: (256, 98, 1), 22: (256, 82, 1)}[kind]
    dims = (*shape, k // block)
    blocks = torch.randint(256, (*dims, size), device="cuda", dtype=torch.uint8)
    heads = ((1 + torch.rand(*dims, scales, device="cuda")) / 512).half()
    blocks[..., :2 * scales] = heads.view(torch.uint8)
    return blocks.flatten(-2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "check"))
    parser.add_argument("file")
    args = parser.parse_args()
    saving = args.action == "save"
    baseline = {} if saving else torch.load(args.file, map_location="cpu", weights_only=True)
    torch.manual_seed(206)
    failed = 0

    def compare(label, got, ref):
        nonlocal failed
        if got.shape != ref.shape or got.dtype != ref.dtype or not got.isfinite().all():
            raise ValueError((label, got.shape, got.dtype, "invalid output"))
        if not torch.equal(got, ref):
            failed += 1
            delta = got.float() - ref.float()
            print(label, "different", delta.count_nonzero().item(),
                  "max_abs", delta.abs().max().item(),
                  "rel_l2", (delta.norm() / ref.float().norm()).item(), flush=True)

    def exercise(name, *case):
        try:
            run_case(name, *case)
        except Exception:
            print("failed", name, flush=True)
            raise

    def run_case(name, call, x, n, ids=None):
        shape = (len(x), n) if ids is None else (*ids.shape, n)
        eager = call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            replay = call()
        for step in range(2):
            key = f"{name} step={step}"
            if step:
                if ids is None:
                    x.neg_()
                else:
                    ids.copy_(ids.flip((0, 1)))
                    x.copy_(x.flip((0, 1) if x.ndim == 3 else (0,)))
                    reordered = eager.flip((0, 1))
                eager = call()
                if ids is not None:
                    compare(key + " reordered", eager, reordered)
            graph.replay()
            if eager.shape != shape or eager.dtype != x.dtype:
                raise ValueError((key, eager.shape, eager.dtype))
            if saving:
                baseline[key] = eager.cpu()
            ref = baseline[key].cuda()
            compare(key + " eager", eager, ref)
            compare(key + " graph", replay, ref)
            if ids is not None:
                if eager[ids == -1].count_nonzero() or replay[ids == -1].count_nonzero():
                    raise ValueError(key + " nonzero masked output")
            else:
                out = torch.full_like(eager, float("nan"))
                call(out=out)
                compare(key + " out", out, ref)
                xq = ggml.quantize_q8_1(x)
                compare(key + " xq", call(xq=xq), ref)

    def dense_cases(kind, k, n, sizes, dtypes, cut=0):
        w = packed(kind, (n,), k)
        parts = [("", w, None)]
        if cut and ggml.reads_two_places(kind):
            offset = w.shape[1] * cut // k
            parts.append((f" {cut=}", w[:, :offset].contiguous(), w[:, offset:].contiguous()))
        for m, dtype in product(sizes, dtypes):
            data = torch.randn(m, k, device="cuda", dtype=dtype)
            name = f"dense {kind=} {m=} {k=} {n=} {dtype}"
            for suffix, head, tail in parts:
                x = data.clone()
                exercise(name + suffix, partial(ggml.mul_mat, head, kind, x, tail=tail), x, n)

    dense = [*product((8, 17, 22), (2048,), (272, 1024)), (8, 4096, 2048), (8, 8192, 272)]
    for kind, k, n in dense:
        sizes = (1, 2, 3, 4, 8) if kind == 8 else range(1, 10)
        dense_cases(kind, k, n, sizes, (torch.float16, torch.bfloat16, torch.float32))

    mul_id = partial(ggml.mul_mat_id, inactive=True, tile_experts=16)

    def route_ids(t, slots):
        return slots[torch.rand(t, len(slots), device="cuda").topk(8).indices]

    for kind, sizes in ((12, (1, 3, 8, 9, 16, 33, 128)),
                        (17, (*range(1, 10), 16, 33, 128)), (22, range(1, 10))):
        w = packed(kind, (512, 256), 512)
        slots = torch.randperm(512, device="cuda", dtype=torch.int32)[:16]
        for t, routed in product(sizes, (False, True)):
            ids = route_ids(t, slots)
            if t > 1:
                ids[1::3, -2:] = -1
                ids[-1] = -1
            shape = (t, 8, 512) if routed else (t, 512)
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            exercise(f"mul_mat_id {kind=} {t=} n=256 {x.dtype} {routed=}",
                     partial(mul_id, w, kind, x, ids), x, 256, ids)

    for kind in (8, 12, 17, 18, 22):
        for k, n, cut in ((6656, 256, 4096), (6656, 4096, 4096), (4096, 6656, 2048)):
            dense_cases(kind, k, n, (9, 15, 16, 32, 33, 64, 128), (torch.bfloat16,), cut)
        dense_cases(kind, 19968, 6656, (33, 128), (torch.bfloat16,), 13312)
    dense_cases(8, 256, 8192, range(1, 9), (torch.bfloat16,))
    dense_cases(18, 512, 2048, range(1, 10), (torch.float16, torch.bfloat16, torch.float32))

    gate, up = (packed(22, (512, 512), 2048) for _ in range(2))
    down = packed(18, (512, 2048), 512)
    slots = torch.randperm(512, device="cuda", dtype=torch.int32)[:16]

    def project(x, ids):
        activated = torch.nn.functional.silu(mul_id(gate, 22, x, ids)) * mul_id(up, 22, x, ids)
        return mul_id(down, 18, activated, ids)

    for t in range(1, 10):
        ids = route_ids(t, slots)
        if t == 9:
            ids[-1, -1] = -1
        x = torch.randn(t, 2048, device="cuda", dtype=torch.bfloat16)
        exercise(f"IQ2_S gate/up IQ3_XXS down {t=}", partial(project, x, ids), x, 2048, ids)

    if saving:
        torch.save(baseline, args.file)
    print(f"cases={len(baseline)} {failed=}")
    return int(bool(failed))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        raise SystemExit(main())
