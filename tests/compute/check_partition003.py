import torch

from bigrabbit.kernel.nvfp4_grouped import module


E, FIRST = 256, 19 * 256


def verify(slots, rows, expected, context):
    left = expected.copy()
    for phase, (bank, groups) in enumerate(zip(slots.tolist(), rows.tolist())):
        for slot, group in zip(bank, groups):
            if all(pos == -1 for pos in group):
                assert slot == -1, (context, slot)
                continue
            for pos in group:
                if pos != -1:
                    assert left.pop(pos, None) == (phase, slot), (context, phase, slot, pos)
    assert not left, (context, len(left))


def run(partition, m):
    def buf(*shape, dtype=torch.int32):
        return torch.empty(shape, device="cuda", dtype=dtype)

    n = m * 8
    capacity = min(n, (n + 7 * (E + 1)) // 8)
    ids, owner, missing = buf(m, 8), buf(2 * E), buf(E)
    count = buf(1, dtype=torch.int64)
    slots, rows = buf(2, capacity), buf(2, capacity, 8)
    args = ids, missing, count, owner, FIRST, E, slots, rows
    graph = torch.cuda.CUDAGraph()
    for mode in ("none", "some", "all"):
        physical = torch.randperm(2 * E, dtype=torch.int32)
        owner.copy_(physical.argsort() + FIRST)
        scores = torch.randn(m, E)
        scores[:, :12] += 1.5
        logical = scores.topk(8).indices
        batch = physical[logical]
        if mode == "some":
            batch[::17] = -1
            batch[-3:] = -1
        ids.copy_(batch)
        active = logical[batch >= 0].unique()
        active = active[torch.randperm(len(active))]
        size = {"none": 0, "some": len(active) // 2, "all": len(active)}[mode]
        missing.fill_(-1)[:len(active)].copy_(active)
        count.fill_(size)
        absent = set(active[:size].tolist())
        pairs = zip(logical.flatten().tolist(), batch.flatten().tolist())
        expected = {p: (int(s != -1 and e in absent), s) for p, (e, s) in enumerate(pairs)}
        for execution in ("eager", "graph"):
            slots.fill_(-2)
            rows.fill_(-2)
            if execution == "eager":
                partition(*args)
            else:
                if mode == "none":
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        partition(*args)
                graph.replay()
            verify(slots, rows, expected, (m, mode, execution))
    print(f"{m=} passed", flush=True)


if __name__ == "__main__":
    torch.manual_seed(206)
    partition = module().partition
    with torch.cuda.stream(torch.cuda.Stream()):
        for m in (126, 128, 129, 151, 181, 217, 256):
            run(partition, m)
