import torch

from bigrabbit.kernel.triton.dflash_short import project_top16, recent_ids


V, H, HEAD = 248320, 2048, 32768
HISTORIES = ((2, 7, V - 1), (1, 740, HEAD), (0, 0, 31))
BATCHES = (2, 3, 8, 15, 16, 17, 31, 32, 33, 48, 64, 65)


def verify(result, extras, vocab, scores, winners):
    recent, (unary, ids) = result
    assert recent.dtype == torch.int32 and recent.shape == (len(extras), 512)
    expected = torch.full_like(recent, -1)
    expected[:, :extras.shape[1]] = extras
    assert torch.equal(recent.sort().values, expected.sort().values)
    assert unary.shape == ids.shape == (scores.shape[0], 16)
    assert unary.dtype == torch.float32 and ids.dtype == torch.int64
    assert (ids.sort().values.diff() > 0).all()
    assert (ids[:len(winners)] == winners[:, None]).any(1).all()
    cols = torch.searchsorted(vocab, ids.contiguous()).clamp_max(vocab.numel() - 1)
    assert torch.equal(vocab[cols], ids)
    selected = scores.gather(1, cols)
    assert selected.isfinite().all()
    torch.testing.assert_close(unary, selected, rtol=0.004, atol=1e-4)
    best_omitted = scores.scatter(1, cols, -torch.inf).amax(1)
    worst_selected = selected.amin(1)
    assert ((best_omitted - 1e-4).bfloat16() <= (worst_selected + 1e-4).bfloat16()).all()


def run(groups, pool, weight, scale):
    batch = len(groups[0])
    n = sum(row[-1] for row in groups[0])
    tables = torch.empty(batch, device="cuda", dtype=torch.int32)
    firsts = torch.empty_like(tables)
    cu = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
    hidden = torch.empty(n, H, device="cuda", dtype=torch.bfloat16)

    def project():
        recent = recent_ids(pool, tables, firsts)
        return recent, project_top16(hidden, weight, scale, recent, cu)

    graph = torch.cuda.CUDAGraph()
    for i, group in enumerate(groups):
        slots, ends, tokens, lengths = torch.tensor(group, device="cuda", dtype=torch.int32).T
        tables.copy_(slots)
        firsts.copy_(ends)
        cu[1:] = (lengths + 1).cumsum(0)
        if batch == 1:
            slot, end, _, _ = group[0]
            history = pool[slot, max(0, end - 511):end + 1]
            extras = history[history >= HEAD].unique()[None, :]
            winners = tokens
        else:
            extras = tokens[:, None]
            winners = tokens.repeat_interleave(lengths)
        hidden.normal_()
        hot = weight.view(torch.uint8)[winners].view(weight.dtype)
        hidden[:len(winners)].add_(hot.bfloat16(), alpha=0.5)
        vocab = torch.cat((torch.arange(HEAD, device="cuda"), extras.unique().long()))
        rows = weight.view(torch.uint8)[vocab].view(weight.dtype)
        scores = (hidden.float() @ rows.float().T) * scale[vocab]
        if batch > 1:
            scores[:, HEAD:].masked_fill_(vocab[HEAD:] != winners[:, None], -torch.inf)
        verify(project(), extras, vocab, scores, winners)
        if i == 0:
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = project()
        graph.replay()
        verify(captured, extras, vocab, scores, winners)
    print(f"{batch=} {n=} eager and graph passed", flush=True)


def main():
    torch.manual_seed(206)
    torch.backends.cuda.matmul.allow_tf32 = False
    pool = torch.randint(V, (3 + max(BATCHES), 768), device="cuda", dtype=torch.int32)
    pool[:, ::3] = 45000
    pool[:, 1::5] = 17
    pool[3:].remainder_(HEAD)
    histories = [(j + 3, 11 * j + 4, HEAD + j + 1) for j in range(max(BATCHES))]
    for slot, end, winner in (*HISTORIES, *histories):
        pool[slot, end] = winner
    weight = torch.randn(V, H, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scale = torch.rand(V, device="cuda").add_(1).mul_(0.01)
    for n in range(1, 8):
        run([[(*history, n)] for history in HISTORIES], pool, weight, scale)
    for batch in BATCHES:
        group = [(*history, (j + 1) % 8) for j, history in enumerate(histories[:batch])]
        group[-1] = (*histories[batch - 1], 7)
        run((group, group[::-1]), pool, weight, scale)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
