from itertools import accumulate

import torch
import triton

from bigrabbit.kernel.triton.speculative_metadata import commit_argmax_tiles, greedy_commit_kernel


V, EOS = 248320, 42


def run(batch, width):
    def ints(*shape, dtype=torch.int32):
        return torch.empty(shape, device="cuda", dtype=dtype)

    physical = batch * width
    tile = 2048 if batch == 1 else 4096
    parts = triton.cdiv(V, tile)
    logits = torch.empty(physical, V, device="cuda", dtype=torch.float32)
    target = ints(physical, 2, parts)
    proposals, counts, cu = ints(batch, width), ints(batch), ints(batch + 1)
    starts, limits, tables = ints(batch), ints(batch), ints(batch)
    ignore = ints(batch, dtype=torch.int8)
    eos = ints(V, dtype=torch.int8).zero_()
    eos[EOS] = 1
    pool = ints(batch, width + 8)
    pool_ptr = torch.tensor([pool.data_ptr()], device="cuda", dtype=torch.int64)
    packet, retained, next_starts = ints(batch, width + 2), ints(batch), ints(batch)
    terminal = ints(batch, dtype=torch.int8)
    outputs = dict(packet=packet, retained=retained, next_starts=next_starts,
                   terminal=terminal, pool=pool)

    def launch():
        commit_argmax_tiles[(parts, physical)](logits, cu[batch:], target, V, tile)
        greedy_commit_kernel[(batch,)](
            target, proposals, counts, cu, starts, limits, ignore, eos, pool_ptr, tables,
            packet, retained, next_starts, terminal, proposals.stride(0), packet.stride(0),
            pool.shape[1], width, triton.next_power_of_2(width), parts)

    graph = torch.cuda.CUDAGraph()
    failed = 0
    for step, phase in enumerate(("full", "mixed", "empty", "resume")):
        sizes = [width] * batch
        if phase == "mixed":
            sizes = [(3 * i + width // 2) % (width + 1) for i in range(batch)]
        if phase == "empty":
            sizes = [0] * batch
        offsets = list(accumulate(sizes, initial=0))
        counts.copy_(torch.tensor(sizes))
        cu.copy_(torch.tensor(offsets))
        kinds = [(i + 2 * step) % 8 for i in range(batch)]
        rows = torch.arange(physical, device="cuda")
        logits.fill_(-4)
        logits[rows, (rows * 8009 + 103 + step) % V] = -1
        logits[::4, tile - 1] = 1
        logits[::4, V - 1] = 1
        logits[1::4, V - 1] = 2
        for i, n in enumerate(sizes):
            if n and kinds[i] in (5, 6, 7):
                logits[offsets[i] + min(1, n - 1), EOS] = 3
        winners = logits[:offsets[-1]].argmax(dim=1).tolist()
        expected = {key: torch.full_like(t, -1, device="cpu") for key, t in outputs.items()}
        proposals.zero_()
        for i, n in enumerate(sizes):
            kind = kinds[i]
            start = 2 + i % 3
            room = {3: 2, 4: 0, 7: 1}.get(kind, width + 1)
            table = batch - 1 - i
            starts[i], limits[i], tables[i], ignore[i] = start, start + 1 + room, table, kind == 6
            tokens = winners[offsets[i]:offsets[i + 1]]
            draft = tokens.copy()
            if n >= 2 and kind in (1, 2):
                j = 0 if kind == 1 else n - 2
                draft[j] = (draft[j] + 1) % V
            proposals[i, :n].copy_(torch.tensor(draft, dtype=torch.int32))
            accepted = 0
            while accepted < n - 1 and draft[accepted] == tokens[accepted]:
                accepted += 1
            kept = tokens[:accepted + 1][:room]
            hit = kind != 6 and EOS in kept
            if hit:
                kept = kept[:kept.index(EOS) + 1]
            length = len(kept)
            expected["packet"][i, :length] = torch.tensor(kept, dtype=torch.int32)
            expected["packet"][i, -2:] = torch.tensor([accepted, n])
            expected["retained"][i] = length
            expected["next_starts"][i] = start + length
            expected["terminal"][i] = n == 0 or length == room or hit
            expected["pool"][table, start + 1:start + 1 + length] = expected["packet"][i, :length]
        for mode in ("eager", "graph"):
            target.zero_()
            for tensor in outputs.values():
                tensor.fill_(-1 if tensor is pool else -7)
            if mode == "eager":
                launch()
            else:
                if step == 0:
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        launch()
                graph.replay()
            for key, tensor in outputs.items():
                actual = tensor.cpu()
                bad = (actual != expected[key]).nonzero()
                if len(bad):
                    index = tuple(bad[0].tolist())
                    print(batch, width, phase, mode, key, index,
                          "got", actual[index].item(), "expected", expected[key][index].item())
                    failed += 1
    print(f"{batch=} {width=} {failed=}", flush=True)
    return failed


if __name__ == "__main__":
    shapes = [(b, 8) for b in (1, 2, 8, 16, 32)] + [(1, 1), (2, 2), (8, 3), (16, 5), (8, 16)]
    with torch.cuda.stream(torch.cuda.Stream()):
        raise SystemExit(int(sum(run(*shape) for shape in shapes) > 0))
