"""Paged attention and packed matrix products against their definition, computed here with torch in FP64.

The packed products compile their kernels once per machine, on first use. That can take several minutes, so they come last."""
import statistics
import time

import pytest
import torch
from bigrabbit.kernel.ggml import mul_mat, quantize_q8_1
from bigrabbit.kernel.triton.attention import (
    decode_paged_attention,
    extend_paged_attention,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

# query heads, KV heads, head size, window
SHAPES = {"muse": (32, 2, 128, 2048), "dim64": (16, 8, 64, 256), "dim256": (8, 4, 256, 1000),
          "dim384": (4, 2, 384, 1000), "dim512": (4, 2, 512, 1000)}
STORES = ("indices", "table", "table and mapping")
SPARE = 500                         # slots that belong to no sequence
each_shape = pytest.mark.parametrize("shape", ["muse", "dim64", "dim256"])
each_store = pytest.mark.parametrize("store", STORES)


def ints(values, dtype=torch.int32):
    return torch.as_tensor(values, dtype=dtype, device="cuda")


def normal(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, device="cuda").to(dtype)


def starts(lens):
    return ints([0, *torch.tensor(lens).cumsum(0).tolist()])


class Batch:
    """Key and value rows of several sequences in shuffled slots. k and v hold them in order, sequence after sequence."""

    def __init__(self, shape, lens, store, seed=0, dtype=torch.bfloat16):
        torch.manual_seed(seed)
        self.q_heads, self.kv_heads, self.dim, _ = SHAPES[shape]
        self.lens, self.store, total = lens, store, sum(lens)
        self.k, self.v = (normal(total, self.kv_heads, self.dim, dtype=dtype) for _ in "kv")
        self.slot = torch.randperm(total + SPARE, device="cuda")
        self.free, self.slot = self.slot[total:], self.slot[:total]
        self.k_cache, self.v_cache = (100 * normal(total + SPARE, self.kv_heads, self.dim, dtype=dtype) for _ in "kv")
        self.k_cache[self.slot], self.v_cache[self.slot] = self.k, self.v
        self.scale = self.dim ** -0.5

    def rows(self, s):
        start = sum(self.lens[:s])
        return slice(start, start + self.lens[s])

    def address(self):
        """(indptr, indices, keyword arguments) that lead from sequence and row to the slot."""
        if self.store == "indices":
            return starts(self.lens), self.slot.int(), {}
        slots, batch, extra = len(self.k_cache), len(self.lens), {}
        entry = self.slot
        if self.store == "table and mapping":
            mapping = torch.randperm(slots, device="cuda")
            entry = mapping.argsort()[self.slot]
            extra["slot_mapping"] = mapping.int()
        table_idx = torch.randperm(batch + 3, device="cuda")[:batch]
        table = torch.randint(slots, (batch + 3, max(self.lens) + 77), device="cuda")
        for s in range(batch):
            table[table_idx[s], :self.lens[s]] = entry[self.rows(s)]
        return starts(self.lens), ints([0]), {"page_table": table.int(), "table_idx": table_idx.int(), **extra}


def attend(q, k, v, positions, scale, window=None, sinks=None):
    """The definition, for one sequence: q [n, q_heads, dim] at positions [n], k and v [rows, kv_heads, dim]."""
    head = torch.arange(q.shape[1], device="cuda") // (q.shape[1] // k.shape[1])
    k, v, row, out = k.double()[:, head], v.double()[:, head], torch.arange(len(k), device="cuda"), []
    for part, p in zip(q.double().split(128), positions.split(128)):
        scores = scale * torch.einsum("nhd,jhd->hnj", part, k)
        seen = row <= p[:, None]
        if window:
            seen &= row + window > p[:, None]
        scores.masked_fill_(~seen, -torch.inf)
        if sinks is not None:
            scores = torch.cat([scores, sinks.double()[:, None, None].expand(-1, len(p), 1)], -1)
        out.append(torch.einsum("hnj,jhd->nhd", scores.softmax(-1)[..., :len(row)], v))
    return torch.cat(out)


def check(got, want, dtype=torch.bfloat16, allowed=1 / 128):
    """The error of each head's result vector stays within one BF16 unit, 1/128. With 2,048 rows of
    equal weight, one row too few or too many already moves a vector by more."""
    assert got.dtype == dtype and got.shape == want.shape
    worst = ((got.double() - want).norm(dim=-1) / (want.norm(dim=-1) + 1e-6)).max().item()
    assert worst <= allowed, f"a result vector is off by {worst:.2%}, {dtype} rounding allows {allowed:.2%}"


# ---- one query per sequence ----

def decode(batch, q, splits, positions=None, window=None, **options):
    indptr, indices, address = batch.address()
    n = len(batch.lens)
    positions = ints([x - 1 for x in batch.lens] if positions is None else positions, torch.int64)
    logits = torch.empty(n, batch.q_heads, splits, batch.dim, device="cuda")
    lse = torch.empty(n, batch.q_heads, splits, device="cuda")
    return decode_paged_attention(q, batch.k_cache, batch.v_cache, indptr, indices, positions, logits, lse, splits,
                                  batch.scale, sliding_window=window, **address, **options)


def decode_reference(batch, q, positions=None, **options):
    positions = [x - 1 for x in batch.lens] if positions is None else positions
    return torch.cat([attend(q[s:s + 1], batch.k[batch.rows(s)], batch.v[batch.rows(s)], ints([p]), batch.scale, **options)
                      for s, p in enumerate(positions)])


def lengths(window):
    """Shorter than the window, around it, far longer, and no multiples of 32 or 64."""
    return [1, 2, 45, window // 2 + 7, window - 1, window, window + 1, window + 45, 3 * window + 77]


@each_store
@each_shape
def test_decode(shape, store):
    window = SHAPES[shape][3]
    batch = Batch(shape, lengths(window), store)
    q = normal(len(batch.lens), batch.q_heads, batch.dim)
    sinks = torch.randn(batch.q_heads, device="cuda") + 3
    for options in ({}, {"window": window}, {"sinks": sinks}, {"window": window, "sinks": sinks}):
        want = decode_reference(batch, q, **options)
        for splits in (1, 16):
            check(decode(batch, q, splits, **options), want)


@pytest.mark.parametrize("window", [None, 2048])
def test_decode_splits_change_speed_only(window):
    """Every number of splits, also more than a sequence has rows."""
    batch = Batch("muse", [1, 3, 40, 63, 65, 2500, 5001], "table")
    q = normal(len(batch.lens), batch.q_heads, batch.dim)
    want = decode_reference(batch, q, window=window)
    for splits in range(1, 65):
        check(decode(batch, q, splits, window=window), want)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 17, 32])
def test_decode_batch_sizes(n):
    batch = Batch("muse", [(377 * s + 1) % 4999 + 1 for s in range(n)], "table and mapping", seed=n)
    q = normal(n, batch.q_heads, batch.dim)
    check(decode(batch, q, 8, window=2048), decode_reference(batch, q, window=2048))


def test_decode_sees_no_rows_after_its_position():
    batch = Batch("dim64", [700, 700, 300], "indices")
    q, positions = normal(3, batch.q_heads, batch.dim), [0, 411, 255]
    for window in (None, 256):
        check(decode(batch, q, 8, positions, window=window), decode_reference(batch, q, positions, window=window))


@each_shape
def test_one_row_takes_all_the_weight(shape):
    """Scores of a trained model are far apart. Here one row of each sequence scores hundreds above the others."""
    batch = Batch(shape, [1500, 90], "indices")
    q = torch.stack([batch.k[batch.rows(s)][40] for s in range(2)]).repeat_interleave(batch.q_heads // batch.kv_heads, 1)
    batch.scale = 5.0
    check(decode(batch, q, 16), decode_reference(batch, q))


# ---- several queries per sequence ----

def extend(batch, q, prefix, new_in_cache=False, window=None, **options):
    """batch holds stored and new rows. The new ones go in as k_extend and v_extend, their slots then hold other values."""
    indptr, indices, address = batch.address()
    new = [x - p for x, p in zip(batch.lens, prefix)]
    if not new_in_cache:
        fresh = torch.cat([torch.arange(x - n, x) + batch.rows(s).start for s, (x, n) in enumerate(zip(batch.lens, new))]).cuda()
        options |= {"k_extend": batch.k[fresh], "v_extend": batch.v[fresh]}
        batch.k_cache[batch.slot[fresh]] = batch.v_cache[batch.slot[fresh]] = 77
    return extend_paged_attention(q, batch.k_cache, batch.v_cache, starts(new), indptr, indices, ints(prefix), max(new),
                                  batch.scale, sliding_window=window, **address, **options)


def extend_reference(batch, q, prefix, **options):
    out, at = [], 0
    for s, (total, stored) in enumerate(zip(batch.lens, prefix)):
        part, at = q[at:at + total - stored], at + total - stored
        out.append(attend(part, batch.k[batch.rows(s)], batch.v[batch.rows(s)], torch.arange(stored, total, device="cuda"),
                          batch.scale, **options))
    return torch.cat(out)


def queries(batch, prefix):
    return normal(sum(batch.lens) - sum(prefix), batch.q_heads, batch.dim, dtype=batch.k.dtype)


@each_store
@each_shape
def test_extend(shape, store):
    window = SHAPES[shape][3]
    prefix, new = [0, 0, 45, window - 1, window, window + 45, 3 * window + 77], [1, 130, 77, 64, 33, 200, 5]
    batch = Batch(shape, [a + b for a, b in zip(prefix, new)], store)
    q, sinks = queries(batch, prefix), torch.randn(batch.q_heads, device="cuda") + 3
    for options in ({}, {"window": window}, {"sinks": sinks}, {"window": window, "sinks": sinks}):
        want = extend_reference(batch, q, prefix, **options)
        check(extend(batch, q, prefix, **options), want)


@pytest.mark.parametrize("window", [None, 200])
@pytest.mark.parametrize("dtype, allowed", [(torch.float32, 1 / 200), (torch.bfloat16, 1 / 128), (torch.float16, 1 / 1024)],
                         ids=["FP32", "BF16", "FP16"])
@pytest.mark.parametrize("shape", ["dim64", "muse"])
def test_extend_types(shape, dtype, allowed, window):
    """FP32 takes the most shared memory. Its bound is above that of FP16, since tensor cores cut FP32 inputs
    to 10 mantissa bits (TF32), and below the error of a result computed from inputs in BF16."""
    prefix = [256, 45]
    batch = Batch(shape, [384, 122], "table", dtype=dtype)
    q = queries(batch, prefix)
    want = extend_reference(batch, q, prefix, window=window)
    for new_in_cache in (True, False):
        check(extend(batch, q, prefix, new_in_cache, window), want, dtype, allowed)


@pytest.mark.parametrize("window", [None, 1000])
@pytest.mark.parametrize("shape", ["dim384", "dim512"])
def test_extend_large_heads(shape, window):
    prefix = [0, 45, 3077]
    batch = Batch(shape, [130, 122, 3277], "table")
    q = queries(batch, prefix)
    check(extend(batch, q, prefix, window=window), extend_reference(batch, q, prefix, window=window))


@pytest.mark.parametrize("new", [1, 2, 31, 64, 65, 255, 1000, 2047, 2048])
def test_extend_numbers_of_new_rows(new):
    """A prefill step of one sequence: at the start, after a short history and after one longer than the window."""
    for prefix in (0, 1000, 5003):
        batch = Batch("muse", [prefix + new], "table", seed=new)
        q = queries(batch, [prefix])
        for window in (None, 2048):
            check(extend(batch, q, [prefix], window=window), extend_reference(batch, q, [prefix], window=window))


def test_extend_more_new_rows_than_the_window():
    batch, prefix = Batch("dim64", [2048, 2348, 500], "table"), [0, 300, 0]
    q = queries(batch, prefix)
    check(extend(batch, q, prefix, window=256), extend_reference(batch, q, prefix, window=256))


@each_store
def test_extend_with_the_new_rows_in_the_cache(store):
    batch, prefix = Batch("muse", [130, 2500, 64], store), [0, 2411, 63]
    q = queries(batch, prefix)
    for window in (None, 2048):
        check(extend(batch, q, prefix, new_in_cache=True, window=window), extend_reference(batch, q, prefix, window=window))


@pytest.mark.parametrize("n", [2, 7, 32])
def test_a_batch_gives_each_sequence_the_result_it_has_alone(n):
    prefix = [(701 * s) % 4999 for s in range(n)]
    new = [(37 * s) % 150 + 1 for s in range(n)]
    batch = Batch("muse", [a + b for a, b in zip(prefix, new)], "table", seed=n)
    q = queries(batch, prefix)
    together, at = extend(batch, q, prefix, window=2048), 0
    check(together, extend_reference(batch, q, prefix, window=2048))
    for s in range(n):
        one = Batch("muse", [batch.lens[s]], "table")
        one.k, one.v = batch.k[batch.rows(s)], batch.v[batch.rows(s)]
        one.k_cache[one.slot], one.v_cache[one.slot] = one.k, one.v
        alone = extend(one, q[at:at + new[s]], prefix[s:s + 1], window=2048)
        check(together[at:at + new[s]], alone.double())
        at += new[s]


# ---- the first and the last visible row ----

@pytest.mark.parametrize("kind", ["one query", "several queries"])
@pytest.mark.parametrize("inside, outside", [(-2047, -2048), (0, 1)], ids=["window edge", "own row"])
def test_the_visible_rows_end_exactly_there(kind, inside, outside):
    """Each query scores two neighbouring rows far above all others. One is the last it sees, the other the first it does not."""
    batch, prefix = Batch("muse", [2700, 5003], "table"), [2600, 4700]
    batch.scale = 5.0
    positions = [torch.arange(p, p + 1 if kind == "one query" else x, device="cuda") for p, x in zip(prefix, batch.lens)]
    rows = [(p + batch.rows(s).start, batch.rows(s).stop - 1) for s, p in enumerate(positions)]
    q = torch.cat([batch.k[at + inside] + batch.k[(at + outside).clamp(max=end)] for at, end in rows]).repeat_interleave(16, 1)
    if kind == "one query":
        check(decode(batch, q, 16, prefix, window=2048), decode_reference(batch, q, prefix, window=2048))
    else:
        check(extend(batch, q, prefix, window=2048), extend_reference(batch, q, prefix, window=2048))


# ---- rows outside the window ----

each_value = pytest.mark.parametrize("value", [1e30, float("inf"), float("nan")])


@each_value
@each_store
def test_rows_outside_the_window_have_no_effect(store, value):
    """Their contents change, then their table entries name slots of other sequences."""
    window = 2048
    prefix, new = [5003, window + 1, 2 * window], [70, 1, 300]
    batch = Batch("muse", [a + b for a, b in zip(prefix, new)], store)
    q = queries(batch, prefix)
    want = extend_reference(batch, q, prefix, window=window)
    before = extend(batch, q, prefix, window=window)
    check(before, want)
    # the first new query, at position prefix, sees rows from prefix - window + 1 on
    outside = torch.cat([torch.arange(p - window + 1) + batch.rows(s).start for s, p in enumerate(prefix)]).cuda()
    batch.k_cache[batch.slot[outside]] = batch.v_cache[batch.slot[outside]] = value
    assert torch.equal(extend(batch, q, prefix, window=window), before)
    batch.slot[outside] = batch.slot[torch.randint(len(batch.slot), (len(outside),), device="cuda")]
    assert torch.equal(extend(batch, q, prefix, window=window), before)


@each_value
@each_store
def test_decode_ignores_rows_outside_the_window(store, value):
    batch = Batch("muse", [2049, 2100, 6001], store)
    q = normal(3, batch.q_heads, batch.dim)
    before = decode(batch, q, 16, window=2048)
    outside = torch.cat([torch.arange(x - 2048) + batch.rows(s).start for s, x in enumerate(batch.lens)]).cuda()
    batch.k_cache[batch.slot[outside]] = batch.v_cache[batch.slot[outside]] = value
    assert torch.equal(decode(batch, q, 16, window=2048), before)


def seconds(run):
    times = []
    for _ in range(12):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return statistics.median(times[2:])


def test_time_of_a_windowed_layer_does_not_grow_with_the_history():
    def step(prefix):
        batch = Batch("muse", [prefix + 512] * 2, "table")
        q = queries(batch, [prefix] * 2)
        indptr, indices, address = batch.address()
        new = torch.cat([torch.arange(prefix, prefix + 512) + batch.rows(s).start for s in range(2)]).cuda()
        k, v, ptr, stored = batch.k[new], batch.v[new], starts([512, 512]), ints([prefix] * 2)
        return seconds(lambda: extend_paged_attention(q, batch.k_cache, batch.v_cache, ptr, indptr, indices, stored, 512, batch.scale,
                                                      sliding_window=2048, k_extend=k, v_extend=v, **address))

    short, long = step(2500), step(80_000)
    print(f"history of 2,500 rows: {short * 1e3:.2f} ms, 80,000 rows: {long * 1e3:.2f} ms")
    assert long < 3 * short


def test_out_receives_the_result():
    batch = Batch("dim64", [100, 300], "indices")
    q = normal(2, batch.q_heads, batch.dim)
    out = torch.empty_like(q)
    result = decode(batch, q, 4, out=out)
    assert torch.equal(out, result)
    check(out, decode_reference(batch, q))
    q = queries(batch, [90, 100])
    out = torch.empty_like(q)
    result = extend(batch, q, [90, 100], out=out)
    assert torch.equal(out, result)
    check(out, extend_reference(batch, q, [90, 100]))


# ---- packed matrix products ----

Q4_K, Q5_K = 12, 13                 # ggml_type numbers of ggml.h


def packed(rows, columns, bits):
    """A random matrix as Q4_K (bits=4) or Q5_K (bits=5) rows of a GGUF file, and the same matrix decoded.

    A block holds 256 weights: step and offset scale in FP16, 6-bit steps and offsets of 8 groups of 32, then the codes.
    weight = step scale * step[group] * code - offset scale * offset[group]"""
    blocks = rows * columns // 256
    scale = (torch.rand(blocks, 2, device="cuda") * 1e-3 + 1e-4).half()
    six = torch.randint(64, (2, blocks, 8), device="cuda")                         # steps, offsets
    code = torch.randint(2 ** bits, (blocks, 256), device="cuda")
    low, high = six[..., :4], six[..., 4:]
    # bytes 0-3 and 4-7: low four entries with two bits of the high four on top; bytes 8-11: their other four bits
    first = low | (high >> 4) << 6
    last = (high[0] & 15) | (high[1] & 15) << 4
    halves = code.view(blocks, 4, 2, 32)                                           # 64 weights share 32 bytes
    parts = [scale.view(torch.uint8), first[0], first[1], last]
    if bits == 5:
        top = halves >> 4
        parts.append((top << (2 * torch.arange(4, device="cuda")[:, None, None] + torch.arange(2, device="cuda")[:, None])).sum((1, 2)))
    parts.append(((halves[:, :, 0] & 15) | (halves[:, :, 1] & 15) << 4).flatten(1))
    data = torch.cat([p.to(torch.uint8) for p in parts], 1).view(rows, -1)
    step, offset = (scale[:, i, None].float() * six[i] for i in (0, 1))
    weights = step[..., None] * code.view(blocks, 8, 32) - offset[..., None]
    return data, weights.view(rows, columns)


@pytest.mark.parametrize("bits, kind", [(4, Q4_K), (5, Q5_K)], ids=["Q4_K", "Q5_K"])
def test_product_agrees_with_the_decoded_matrix(bits, kind):
    """8-bit input rounding: every input is off by at most half a step, 1/127 of the largest input of its row."""
    torch.manual_seed(bits)
    data, weights = packed(5120, 6656, bits)
    for rows in (1, 2, 4, 8, 9, 16, 17, 32, 33, 128, 512):
        x = normal(rows, 6656)
        got, want = mul_mat(data, kind, x), x.float() @ weights.T
        assert got.dtype == x.dtype and got.shape == want.shape
        step = x.float().abs().amax(1, keepdim=True) / 127
        # rounding errors are independent: 8 standard deviations of their sum, and BF16 rounding of the result
        allowed = 8 * step / 12 ** 0.5 * weights.norm(dim=1) + want.abs() * 2 ** -8
        worst = ((got.float() - want).abs() / allowed).max().item()
        assert worst <= 1, f"{rows} rows: {worst:.2f} times the allowed error"


@pytest.mark.parametrize("shape", [(5120, 5120), (6656, 19968)], ids=str)
@pytest.mark.parametrize("bits, kind", [(4, Q4_K), (5, Q5_K)], ids=["Q4_K", "Q5_K"])
def test_nine_to_sixteen_rows_match_a_larger_product(bits, kind, shape):
    torch.manual_seed(bits)
    data, _ = packed(*shape, bits)
    x = normal(32, shape[1])
    for larger in (17, 24, 32):
        whole = mul_mat(data, kind, x[:larger])
        for rows in range(9, 17):
            first = larger - rows
            assert torch.equal(mul_mat(data, kind, x[:rows]), whole[:rows]), f"rows 0 to {rows - 1} of {larger}"
            assert torch.equal(mul_mat(data, kind, x[first:larger]), whole[first:]), f"rows {first} to {larger - 1} of {larger}"


def with_zero_row(data):
    """If the columns are no multiple of 512, larger products read zeros behind the last row."""
    return torch.cat([data, torch.zeros_like(data[:1])])[:-1]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=str)
@pytest.mark.parametrize("shape", [(19968, 6656), (6656, 19968), (6656, 6912)], ids=str)
def test_a_matrix_in_two_places_gives_the_same_bits(shape, dtype):
    torch.manual_seed(0)
    rows, columns = shape
    data = with_zero_row(packed(rows, columns, 4)[0])
    memory = torch.empty(5 * 2 ** 29, dtype=torch.uint8, device="cuda")
    inputs = [normal(count, columns, dtype=dtype) for count in (1, 8, *range(9, 17), 17, 32, 300, 2048)]
    wholes = [mul_mat(data, Q4_K, x) for x in inputs]
    for start in (256, columns // 1024 * 512, columns // 512 * 256, columns - 256):
        views = data[:, :start // 256 * 144], data[:, start // 256 * 144:]
        # copies more than 2 GiB apart, the tail in front; nothing follows w
        w = memory[-views[0].numel():].view(views[0].shape).copy_(views[0])
        tail = memory[:views[1][0].numel() * (rows + 1)].view(rows + 1, -1)
        tail[:-1], tail[-1] = views[1], 0
        for x, whole in zip(inputs, wholes):
            for place, (first, last) in {"views": views, "copies": (w, tail[:-1])}.items():
                out = torch.empty(len(x), rows + 8, dtype=dtype, device="cuda")[:, :rows]
                mul_mat(first, Q4_K, x, tail=last, xq=quantize_q8_1(x), out=out)
                for how, got in (("plain", mul_mat(first, Q4_K, x, tail=last)), ("xq and out", out)):
                    assert torch.equal(got, whole), f"{len(x)} rows, tail from column {start}, {place}, {how}"


@pytest.mark.parametrize("bits, end, start, rows", [(5, 176, 176, 64), (4, 72, 72, 64), (4, 0, 0, 64), (4, 576, 576, 64),
                                                    (4, 288, 288, 63), (4, 288, 432, 64), (4, 432, 288, 64)],
                         ids=["Q5_K", "start inside a block", "empty w", "empty tail", "fewer rows", "columns missing", "columns twice"])
def test_two_places_that_are_no_matrix_are_refused(bits, end, start, rows):
    data, _ = packed(64, 1024, bits)
    for count in (1, 32):
        with pytest.raises(RuntimeError):
            mul_mat(data[:, :end], {4: Q4_K, 5: Q5_K}[bits], normal(count, 1024), tail=data[:rows, start:])


def test_the_zero_rows_must_follow_the_tail():
    data, _ = packed(64, 768, 4)
    with pytest.raises(ValueError):
        mul_mat(with_zero_row(data[:, :144]), Q4_K, normal(32, 768), tail=data[:, 144:].clone())
