#!/usr/bin/env python3
"""Row-layout tests for the /v1/score readout under wave/layered prefill and mixed batches.

Run: ``python3 tests/test_score_wave_readout.py`` — exit 0 on pass, 1 on any failure.
Standard library only (math/sys/re): no torch, no numpy, and no import of the bigrabbit
engine/server packages (they carry CUDA-init risk; this suite must run anywhere).

Why this suite exists
---------------------
tests/test_score_readout.py mirrors the readout's NUMERIC formula (full-vocab log-softmax,
fp32 upcast, last-position semantics). It never exercises ``gather_score_readout``'s ROW
INDEXING — the arithmetic that maps a score request's position in ``reqs`` onto the rows of
the compact ``x`` produced by ``last_logits.index_select(0, picked_ids)``. That indexing is
where the production device-side assert lived (2026-12-28, br-serve.log 105774-105960:
``IndexKernel.cu:111 ... index out of bounds`` x3 threads, score probe + giant wave request
both dead; the sequential repro — score alone — passed 200).

Tracing basis (copied from the code as it stands; line numbers = python/bigrabbit/engine/)
-------------------------------------------------------------------------------------------
score.py ``gather_score_readout`` (score.py:33-66):

  rows      = [(index, req.score_token_ids) for index, req in enumerate(reqs) if ...]
              -> ``index`` is the request's ABSOLUTE position in ``reqs``.
  row_ids   = [index for index, _ in rows]                     (score.py:46)  ABSOLUTE
  counts    = [len(ids) for _, ids in rows]                     (score.py:47)
  flat_ids  = flattened requested token ids                     (score.py:48)
  row_of    = the per-flat-entry ROW INDEX INTO x (score.py:49-50)
  picked_ids= row_ids as a tensor                                (score.py:51)
  x         = last_logits.index_select(0, picked_ids).float()    (score.py:57)
              -> index_select GATHERS: x is COMPACT. x.shape[0] == len(row_ids) == k
                 (the number of score requests); x[j] is the logits of reqs[row_ids[j]].
                 index_select is itself in range: picked_ids are positions within reqs and
                 every hook passes a logits tensor with one row per reqs entry (see below).
  gathered  = x[rows_t, ids]                                     (score.py:59)
              -> aten::index (advanced indexing). rows_t indexes x's DIM 0 (the k compact
                 rows); ids index DIM 1 (vocab, double-validated < config vocab_size at
                 openai_api.py handle_score and scheduler.py _enqueue). rows_t MUST be the
                 COMPACT position of each flat entry's score request (0..k-1): flat entries
                 of the j-th score request must read x[j]. If rows_t instead carries the
                 ABSOLUTE position p_j (>= j, equality iff every preceding entry is also a
                 score request), the gather is exactly correct only when the score requests
                 occupy the FIRST k entries of reqs; otherwise p_j >= k and the dim-0 check
                 ``-sizes[0] <= index && index < sizes[0]`` fails in IndexKernel.cu — one
                 failing thread per requested id (the production assert printed exactly 3
                 threads for a 3-id probe).

Hook A — engine.py ``forward_batch`` (engine.py:1948-1964):
  batch_logits = logits[: batch.size]; gather_score_readout(batch.reqs, batch_logits).
  logits rows: eager extend-path forwards materialize one last-position row per request in
  reqs order (layers/embedding.py ParallelLMHead.forward gathers attn_metadata
  get_last_indices(batch.size); qsa_sparse/grouped_index.py prepare_metadata builds
  last_indices = cumsum(padded_reqs extend_len) - 1, and every wave/direct prepare uses
  graph_pad=False so padded_reqs == reqs). A score request can never ride a decode-only
  (graph) or verify/draft batch: after batches.register -> Req.complete_one,
  remain_len == 0 -> can_decode False (core.py), and DecodeManager.filter_reqs admits only
  can_decode requests. So batch_logits has exactly batch.size rows, one per batch.reqs
  entry, and picked_ids (absolute positions within batch.reqs) are in range.
  MIXED BATCH (chat decode row + score prefill row in one forward_batch — the production
  case): compose_mixed_batch (scheduler/llm/batch_composition.py:55-71) puts the decode
  reqs FIRST: reqs = [*decode_reqs, *prefill_reqs], decode_size = len(decode_reqs). A score
  request behind any decode row therefore sits at position >= 1 in the list handed to the
  gather — the sequential score-alone test (reqs=[score], position 0) never covered this.

Hook B — engine.py ``finish_layer_group_prefill`` (engine.py:2161-2217):
  selected_reqs = [batch.reqs[index] for index in request_indices]  (engine.py:2185)
  logits = model.finish_layer_group_prefill(state, output_indices)  (engine.py:2195)
  gather_score_readout(selected_reqs, logits)                       (engine.py:2211)
  The model gather (models/qwen4_exp/model.py:275-286) returns exactly len(output_indices)
  rows (state.streams[output_indices] -> mixer -> lm_head.forward_selected); engine.py:2181
  enforces len(request_indices) == output_indices.numel(), so logits has one row per
  selected_reqs entry, in order. The row correspondence selected_reqs[j] <-> logits[j]
  holds; the DEFECT is one level up, inside the gather: rows_t must index the COMPACT x,
  not the absolute positions — the same one-line contract as hook A.

Wave finish callers (engine/layered_execution.py):
  finish_prefill_wave non-tiled (:593-623): output_indices = cumulative extend_len - 1 per
  selected request over prefill_input.batch.prefill_reqs; the state's rows are exactly that
  cumsum (state built at open_wave from the same reqs' input_ids; nothing mutates
  cached_len/device_len during the wave — register/complete_one and ChunkedReq.complete_one
  run AFTER finish_prefill_wave, resident_execution.py:388 vs 391-400; tile_prefill_input
  mutates only shallow copies). finish_wave (resident_execution.py:383-389) selects
  non-aborted, non-ChunkedReq requests: an intermediate chunk of a long prompt is a
  ChunkedReq and is NEVER selected (selected_reqs then holds the score request alone —
  position 0 — safe), while the LONG PROMPT'S TERMINAL CHUNK IS A Req and IS selected: a
  wave [terminal-chunk, score] selects both, and the score request sits at position 1 in
  selected_reqs -> the gather's dim-0 index 1 vs x.shape[0]=1 -> assert.
  finish_prefill_wave tiled (:625-661): output_indices are tile-LOCAL rows against the
  tile's own state (tile.terminal_rows from tile_prefill_input:390-400); the same
  selected_reqs/logits row correspondence, the same gather, the same contract.
  finish_decode (:516-535): decode batches never carry score requests (can_decode False) ->
  the gather returns None on its first line — safe.

What this suite checks
----------------------
1. The row-index expression actually lives in python/bigrabbit/engine/score.py: the suite
   EXTRACTS the ``row_of = ...`` line from the source file and EVALUATES that exact
   expression against the pure-python mirror's inputs. The test is therefore red on the
   unfixed source and green on the fixed source without importing torch.
2. Positive controls: score-alone (the sequential case production passed) and
   score-requests-first batches must gather the correct full-vocab log-softmax values of
   the score request's last-position row (independent fp64 reference, 1e-9).
3. The mixed-batch and wave layouts that production exercises: [chat-decode, score] and
   [long-prompt, score] under hook A; wave [ChunkedReq excluded -> score alone] (safe),
   wave [terminal Req, score] and tiled variants under hook B — every one must gather the
   score request's OWN last-position row with NO out-of-range row index. On the unfixed
   code these raise the simulated device-side assert (red).
4. The OOB is on the ROW dimension only: ids are double-validated below vocab, and the
   mirror's dim-1 check never fires for valid ids (documented, not the bug).
5. ``entries`` keep ABSOLUTE rows (the delivery contract: Completion.score_logprob matches
   them against the output view's rows; split_score_readout re-indexes per half) — the fix
   must not touch them; asserted here.
"""

import math
import re
import sys
import unittest
from pathlib import Path

VOCAB = 64  # small synthetic vocab; the contract is dimension-relative, not vocab-relative

SCORE_PY = Path(__file__).resolve().parent.parent / "python" / "bigrabbit" / "engine" / "score.py"

# --------------------------------------------------------------------------- #
# Tiny assertion harness (same style as tests/test_score_readout.py).
# --------------------------------------------------------------------------- #
_failures: list[str] = []
_checks = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global _checks
    _checks += 1
    if condition:
        print(f"  PASS  {name}")
    else:
        _failures.append(name)
        print(f"  FAIL  {name}" + (f" — {detail}" if detail else ""))


class DeviceSideAssert(Exception):
    """The production failure mode: aten::index dim check in IndexKernel.cu:111."""


# --------------------------------------------------------------------------- #
# Extract the REAL row-index expression from engine/score.py.
# --------------------------------------------------------------------------- #
def extract_row_of_expr() -> str:
    """The RHS of the ``row_of = ...`` assignment in gather_score_readout.

    The suite evaluates THIS expression (not a paraphrase) against its mirrors of
    row_ids/counts, so a change to score.py's row indexing changes the suite's verdict.
    """
    src = SCORE_PY.read_text(encoding="utf-8")
    m = re.search(r"^\s*row_of\s*=\s*(.+)$", src, re.MULTILINE)
    if m is None:
        raise AssertionError("score.py no longer contains a `row_of = ...` line — "
                             "the gather's row-index contract moved; update this suite")
    expr = m.group(1).strip()
    # Anchor the rest of the gather's shape contract: the compact x comes from
    # index_select(0, picked_ids) and the gather is x[rows_t, ids].
    if "index_select(0, picked_ids)" not in src or "x[rows_t, ids]" not in src:
        raise AssertionError("score.py gather shape changed (index_select / x[rows_t, ids] "
                             "anchors missing) — update this suite's mirror")
    return expr


ROW_OF_EXPR = extract_row_of_expr()


# --------------------------------------------------------------------------- #
# Pure-python mirrors of the tensor ops (lists of fp64 values stand in for rows).
# --------------------------------------------------------------------------- #
def gather(reqs_score_ids: list, logits_rows: list[list[float]]):
    """Mirror of score.py gather_score_readout's INDEX ARITHMETIC + values.

    ``reqs_score_ids``: one entry per request — a list of token ids (score request) or
    None (ordinary request). ``logits_rows``: the last-position logits, ONE ROW PER
    REQUEST in the same order (the contract both hooks deliver — see module docstring).
    Returns (gathered_values, entries) or raises DeviceSideAssert exactly where the
    device kernel would.
    """
    rows = [(index, ids) for index, ids in enumerate(reqs_score_ids) if ids]
    if not rows:
        return None
    row_ids = [index for index, _ in rows]
    counts = [len(ids) for _, ids in rows]
    flat_ids = [token_id for _, ids in rows for token_id in ids]
    # THE LINE UNDER TEST: the real expression from score.py, evaluated here.
    row_of = eval(ROW_OF_EXPR, {"row_ids": row_ids, "counts": counts,
                                "enumerate": enumerate, "zip": zip, "range": range,
                                "len": len})
    # index_select(0, picked_ids): compact gather of the score rows (dim-0 bounds check).
    n_logits_rows = len(logits_rows)
    for p in row_ids:
        if not 0 <= p < n_logits_rows:
            raise DeviceSideAssert(
                f"index_select dim0 index {p} >= {n_logits_rows} logits rows")
    x = [list(logits_rows[p]) for p in row_ids]  # x[j] = reqs[row_ids[j]]'s row; COMPACT
    # x -= logsumexp(x, dim=-1): normalization (value-exact in fp64 here).
    # x[rows_t, ids]: advanced indexing; per-element dim checks (IndexKernel.cu:111).
    gathered = []
    k = len(x)
    for r, t in zip(row_of, flat_ids):
        if not 0 <= r < k:
            raise DeviceSideAssert(
                f"x[rows_t={r}, ids={t}] dim0 index {r} >= x.shape[0]={k} "
                "(IndexKernel.cu:111 index out of bounds)")
        if not 0 <= t < VOCAB:
            raise DeviceSideAssert(f"x[..., ids={t}] dim1 >= {VOCAB}")
        gathered.append(x[r][t] - math.log(math.fsum(math.exp(v) for v in x[r])))
    entries = []
    offset = 0
    for row, count in zip(row_ids, counts):
        entries.append((row, offset, count))
        offset += count
    return gathered, entries


def synthetic_logits(n_rows: int) -> list[list[float]]:
    """Identifiable rows: row r carries a unique bounded marker (r * 0.001) so a
    wrong-row read is observable, plus a small per-column variation. Values stay in a
    range where fp64 exp()/log() are exact and overflow-free for any n_rows this suite
    builds (wave scenarios run a few thousand rows)."""
    return [[r * 0.001 + (c % 4) * 0.25 for c in range(VOCAB)] for r in range(n_rows)]


def expected_readout(row: list[float], token_ids: list[int]) -> list[float]:
    lse = math.log(math.fsum(math.exp(v) for v in row))
    return [row[t] - lse for t in token_ids]


def close_lists(a: list[float], b: list[float], tol: float = 1e-9) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))


# --------------------------------------------------------------------------- #
# Wave/layered finish mirrors (engine/layered_execution.py + engine.py hook B).
# --------------------------------------------------------------------------- #
def wave_finish_non_tiled(extend_lens: list[int], reqs_score_ids: list,
                          selected: list[int], streams: list[list[float]]):
    """Mirror of: finish_prefill_wave non-tiled (layered_execution.py:600-623) ->
    engine.finish_layer_group_prefill request_indices branch (engine.py:2180-2195) ->
    qwen4 model gather (models/qwen4_exp/model.py:285-286) -> gather_score_readout.

    extend_lens: one per prefill request (= batch.reqs order, prefill-only wave).
    selected: request_indices from finish_wave (non-aborted, non-ChunkedReq).
    streams: the wave state's rows (== cumsum of extend_lens).
    Returns the gather's result for selected_reqs, or raises DeviceSideAssert.
    """
    # finish_prefill_wave: output_indices = cumulative extend_len - 1 of selected reqs.
    rows: list[int] = []
    row = 0
    sel = set(selected)
    for index, ext in enumerate(extend_lens):
        row += ext
        if index in sel:
            rows.append(row - 1)
    if len(rows) != len(selected):
        raise AssertionError("mirror invariant: one output row per selected request")
    # model finish: logits = streams[output_indices] (one row per output index, in order).
    logits = [streams[i] for i in rows]
    # engine: selected_reqs = [batch.reqs[index] for index in request_indices] (same order).
    selected_score_ids = [reqs_score_ids[i] for i in selected]
    # gather(selected_reqs, logits) — the hook's call.
    return gather(selected_score_ids, logits)


def wave_finish_tiled(tile_rows: int, tile_extend: list[int], tile_local_terminals: list[int],
                      reqs_score_ids: list, selected: list[int]):
    """Mirror of the TILED branch (layered_execution.py:625-661): output_indices are
    tile-LOCAL rows against the tile's own state; selected_reqs keep the wave-batch
    request_indices. tile_extend/tile_local_terminals: one entry per request whose
    terminal row falls in this tile. Returns gather's result or DeviceSideAssert."""
    tile_requests = [i for i in range(len(tile_extend)) if i in set(selected)]
    local_rows = [tile_local_terminals[tile_requests.index(i)] for i in tile_requests]
    streams = synthetic_logits(tile_rows)  # the tile's state: tile_rows rows
    logits = [streams[r] for r in local_rows]
    selected_score_ids = [reqs_score_ids[i] for i in tile_requests]
    return gather(selected_score_ids, logits)


# --------------------------------------------------------------------------- #
# Tests.
# --------------------------------------------------------------------------- #
def test_row_of_expression_contract():
    print("[row-index expression contract]")
    check("score.py row_of expression extracted", bool(ROW_OF_EXPR))
    # The expression must be built from the score rows' data (counts) — anything else
    # cannot produce per-flat-entry row indices.
    check("expression references counts (per-request id counts)", "counts" in ROW_OF_EXPR)
    # A compact rows_t reads x[j] for the j-th score request; an absolute one reads
    # x[p_j]. Evaluate both forms on the production shape and show the difference.
    row_ids, counts = [1], [3]  # one score request at ABSOLUTE position 1 (mixed batch)
    compact = [j for j, count in enumerate(counts) for _ in range(count)]
    absolute = [row for row, count in zip(row_ids, counts) for _ in range(count)]
    check("compact form == [0,0,0] (indexes the k=1 compact x in range)", compact == [0, 0, 0])
    check("absolute form == [1,1,1] (production rows_t: index 1 vs x.shape[0]=1 -> OOB)",
          absolute == [1, 1, 1])
    # The real expression must behave like the compact form on this shape (and NOT like
    # the absolute form) — this is the red/green discriminator.
    real = eval(ROW_OF_EXPR, {"row_ids": row_ids, "counts": counts,
                              "enumerate": enumerate, "zip": zip, "range": range, "len": len})
    check("score.py row_of produces COMPACT positions on the production shape",
          real == compact, f"real={real} compact={compact} (absolute={absolute} is the bug)")


def test_score_alone_sequential_control():
    print("[control: score alone — the sequential case production passed]")
    # reqs=[score]: position 0 — in range under BOTH the buggy and the fixed expression.
    # This is why the sequential repro (chat mt=1/mt=2, score alone) returned 200.
    ids = [3, 5, 7]
    logits = synthetic_logits(1)
    got = gather([ids], logits)
    check("score-alone gathers without OOB", got is not None)
    values, entries = got
    check("score-alone values == own last-position log-softmax",
          close_lists(values, expected_readout(logits[0], ids)))
    check("score-alone entries use the ABSOLUTE row (delivery contract)",
          entries == [(0, 0, 3)], str(entries))


def test_score_requests_first_control():
    print("[control: score requests first — in range under both expressions]")
    # reqs=[s1, s2]: positions 0,1; k=2; compact rows_t=[0,0,1,1] < 2 — correct even
    # when rows_t were absolute (0,1 < 2): the no-silent-wrong-value regime's safe half.
    s1, s2 = [1, 2], [4, 8]
    logits = synthetic_logits(2)
    got = gather([s1, s2], logits)
    values, entries = got
    want = expected_readout(logits[0], s1) + expected_readout(logits[1], s2)
    check("first-k score requests gather correct values", close_lists(values, want))
    check("entries absolute rows [0, 1]", entries == [(0, 0, 2), (1, 2, 2)], str(entries))


def test_mixed_batch_hook_a():
    print("[hook A mixed batch: [chat-decode, score-prefill] — the production case]")
    # compose_mixed_batch puts decode reqs FIRST: reqs=[giant-decode, score-prefill].
    # The score request sits at position 1; the compact x has 1 row.
    chat_ids, score_ids = None, [0, 1, 2]
    logits = synthetic_logits(2)  # one last-position row per request
    try:
        got = gather([chat_ids, score_ids], logits)
    except DeviceSideAssert as exc:
        check("mixed batch must not trigger a device-side assert", False, str(exc))
        return
    values, entries = got
    check("mixed batch gathers the score request's OWN row (row 1, not row 0)",
          close_lists(values, expected_readout(logits[1], score_ids)),
          f"got={values}")
    check("entries keep the ABSOLUTE row 1 (delivery view pairing)",
          entries == [(1, 0, 3)], str(entries))


def test_pure_prefill_hook_a():
    print("[hook A pure prefill: [long-prompt, score] — same defect, no decode rider]")
    long_ids, score_ids = None, [2, 4]
    logits = synthetic_logits(2)
    try:
        got = gather([long_ids, score_ids], logits)
    except DeviceSideAssert as exc:
        check("[long, score] must not trigger a device-side assert", False, str(exc))
        return
    values, entries = got
    check("[long, score] gathers the score request's own row",
          close_lists(values, expected_readout(logits[1], score_ids)))
    check("[long, score] entries absolute row 1", entries == [(1, 0, 2)], str(entries))


def test_interleaved_scores():
    print("[hook A interleaved: [score, chat, score] — second score at position 2, k=2]")
    s1, s2 = [1], [3]
    logits = synthetic_logits(3)
    try:
        got = gather([s1, None, s2], logits)
    except DeviceSideAssert as exc:
        check("interleaved scores must not trigger a device-side assert", False, str(exc))
        return
    values, entries = got
    check("interleaved: first score reads row 0", close_lists(values[:1],
          expected_readout(logits[0], s1)))
    check("interleaved: second score reads row 2 (compact x row 1)",
          close_lists(values[1:], expected_readout(logits[2], s2)))
    check("interleaved entries absolute rows [0, 2]",
          entries == [(0, 0, 1), (2, 1, 1)], str(entries))


def test_wave_intermediate_chunk_safe():
    print("[hook B wave: [ChunkedReq(long), score] — chunk excluded, score selected alone]")
    # finish_wave never selects a ChunkedReq (resident_execution.py:384-385): a score
    # probe folded into an INTERMEDIATE chunk wave is selected alone -> position 0 ->
    # safe under both expressions. (This is why mid-prefill probes may not assert.)
    extend = [8192, 5]
    streams = synthetic_logits(sum(extend))
    try:
        got = wave_finish_non_tiled(extend, [None, [0, 1, 2]], [1], streams)
    except DeviceSideAssert as exc:
        check("intermediate-chunk wave (score alone selected) must not assert", False,
              str(exc))
        return
    values, entries = got
    # The score request's last row is the wave's last row (5th new token).
    check("intermediate-chunk wave gathers the prompt-end row",
          close_lists(values, expected_readout(streams[-1], [0, 1, 2])))
    # gather's reqs list here is selected_reqs=[probe] (the ChunkedReq was never
    # selected), so the entry's row is the position within the DELIVERY VIEW
    # (request_output_view([reqs[i] for i in request_indices]) — resident_execution.py:406).
    check("intermediate-chunk wave entry row = delivery-view position 0",
          entries == [(0, 0, 3)], str(entries))


def test_wave_terminal_chunk_and_score():
    print("[hook B wave: [terminal-Req(long), score] — both selected, score second]")
    # The LONG prompt's TERMINAL chunk is a Req (admission.py:340: cls = ChunkedReq if
    # end < input_len else Req) and IS selected; the wave [terminal, score] selects both
    # -> selected_reqs=[terminal, score] -> score at position 1 -> compact x has 1 row.
    # This is the wave-path instance of the same defect (the task's repro scenario).
    extend = [8192, 5]
    streams = synthetic_logits(sum(extend))
    try:
        got = wave_finish_non_tiled(extend, [None, [0, 1, 2]], [0, 1], streams)
    except DeviceSideAssert as exc:
        check("[terminal, score] wave must not trigger a device-side assert", False,
              str(exc))
        return
    values, entries = got
    check("[terminal, score] wave gathers the score request's prompt-end row",
          close_lists(values, expected_readout(streams[-1], [0, 1, 2])))
    check("[terminal, score] wave entries absolute row 1",
          entries == [(1, 0, 3)], str(entries))


def test_wave_tiled_layouts():
    print("[hook B wave tiled: tile-local output_indices, same gather contract]")
    # Tiled branch: output_indices are tile-local against the tile state; the engine's
    # selected_reqs keep the wave request_indices. A tile holding [long-partial, score
    # terminal] with both selected -> score at position 1 -> same defect.
    tile_extend = [8000, 5]          # rows within the tile
    terminals = {0: 7999, 1: 8004}   # tile-local last rows (long ends here too)
    try:
        got = wave_finish_tiled(sum(tile_extend), tile_extend,
                                [terminals[i] for i in range(len(tile_extend))],
                                [None, [0, 1, 2]], [0, 1])
    except DeviceSideAssert as exc:
        check("tiled [long, score] must not trigger a device-side assert", False, str(exc))
        return
    values, entries = got
    tile_streams_row = None
    # Recompute the expected value independently: the score's tile-local last row.
    streams = synthetic_logits(sum(tile_extend))
    tile_streams_row = streams[terminals[1]]
    check("tiled wave gathers the score request's tile-local prompt-end row",
          close_lists(values, expected_readout(tile_streams_row, [0, 1, 2])))


def test_dim1_ids_are_not_the_bug():
    print("[dimension check: the OOB is on rows, not vocab ids]")
    # ids are double-validated below config vocab_size (openai_api handle_score,
    # scheduler _enqueue); the mirror's dim-1 check must never fire for valid ids.
    score_ids = [0, VOCAB - 1]  # boundary ids: 0 and vocab-1
    logits = synthetic_logits(1)
    got = gather([score_ids], logits)
    values, _ = got
    check("boundary ids (0, vocab-1) gather without dim-1 OOB",
          close_lists(values, expected_readout(logits[0], score_ids)))
    # And a truly out-of-range id is caught by the MIRROR (documenting the validation's
    # role): the production gather would assert at dim 1 if it ever saw one.
    try:
        gather([[VOCAB]], synthetic_logits(1))
        check("out-of-vocab id is rejected by the bounds mirror", False, "no raise")
    except DeviceSideAssert as exc:
        check("out-of-vocab id is rejected by the bounds mirror", "dim1" in str(exc))


def test_entries_absolute_delivery_contract():
    print("[entries: rows within the gathered reqs list are the delivery contract]")
    # Completion.score_logprob(i) matches entries' rows against the OUTPUT VIEW's req
    # rows (results.py:58-70); split_score_readout re-indexes per half
    # (score.py:69-85); request_output_view delivers [reqs[i] for i in request_indices]
    # (resident_execution.py:406). All three pair on positions within the SAME reqs
    # list the gather was called with — the fix must leave entries alone. Scenario:
    # score requests first (in range under both row-index forms) so the contract check
    # is independent of the rows_t defect.
    got = gather([[1, 2], [3], None], synthetic_logits(3))
    values, entries = got
    check("entries rows [0, 1] with contiguous offsets",
          entries == [(0, 0, 2), (1, 2, 1)], str(entries))
    check("values read each score request's own row, in order",
          close_lists(values, expected_readout(synthetic_logits(3)[0], [1, 2])
                      + expected_readout(synthetic_logits(3)[1], [3])))


def main() -> int:
    print(f"row_of expression under test (from {SCORE_PY.name}):")
    print(f"    row_of = {ROW_OF_EXPR}")
    print()
    test_row_of_expression_contract()
    test_score_alone_sequential_control()
    test_score_requests_first_control()
    test_mixed_batch_hook_a()
    test_pure_prefill_hook_a()
    test_interleaved_scores()
    test_wave_intermediate_chunk_safe()
    test_wave_terminal_chunk_and_score()
    test_wave_tiled_layouts()
    test_dim1_ids_are_not_the_bug()
    test_entries_absolute_delivery_contract()
    print()
    if _failures:
        print(f"RESULT: FAIL — {len(_failures)}/{_checks} checks failed:")
        for name in _failures:
            print(f"  - {name}")
        return 1
    print(f"RESULT: PASS — all {_checks} checks passed (row-index contract, mixed-batch "
          "hook A, wave hook B layouts, delivery entries).")
    return 0


class TestScoreWaveReadout(unittest.TestCase):
    """unittest shim so ``python3 -m unittest discover -s tests -p 'test_score*.py'``
    actually executes this suite (the script-style main() stays the direct-run entry)."""

    def test_row_layout_contract(self):
        self.assertEqual(main(), 0, "score readout row-layout checks failed (see output)")


if __name__ == "__main__":
    sys.exit(main())
