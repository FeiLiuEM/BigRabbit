#!/usr/bin/env python3
"""Pure-python unit tests for the /v1/score readout formula and request validation.

Run: ``python3 tests/test_score_readout.py`` — exit 0 on pass, 1 on any failure.
Standard library only (math/struct): no torch, no numpy, no pytest, and no import of
the bigrabbit engine/server packages (they carry CUDA-init risk; this suite must run
anywhere).

What is tested, and how it maps to the production code:

1. POSITIVE CONTROLS — ``score_readout_formula`` is a pure-python mirror of the gather
   in ``python/bigrabbit/engine/score.py`` (``gather_score_readout``): read the LAST
   row only (the prompt's last position), upcast to fp32 FIRST, log-softmax over the
   FULL vocabulary (logsumexp over the whole row, never over just the requested ids),
   gathered at the requested ids in request order. Synthetic logits are hand-computable
   (bf16-exact values) and the formula must match independent analytical references to
   1e-9. Coverage required by the task:
     - full-vocabulary normalization (not subset normalization),
     - fp32 semantics (the upcast step; bf16-exact inputs upcast exactly — asserted),
     - last-position semantics (prompt-length invariance: prefix rows may change, the
       readout may not).

   Precision note: Python floats are fp64; the engine computes in fp32. The formula and
   the analytical reference therefore both operate in fp64 over identical (bf16-exact,
   hence fp32-exact) inputs, which is what makes the 1e-9 tolerance meaningful; the
   fp32-upcast STEP itself is covered by asserting bf16->fp32 exactness and by the
   planted "skip upcast" mutant below, whose bf16-arithmetic result the same comparisons
   must catch.

2. MUTATION SELF-TEST — the file plants three deliberately wrong implementations
   (the task's "种了 bug 的实现"对照): subset-only normalization, reading the wrong
   row, and skipping the fp32 upcast (bf16 arithmetic). Each mutant MUST be caught:
   the assertions below FAIL (exit 1) if any mutant slips through the same comparisons
   that the correct formula passes — i.e. a positive control without teeth is rejected.

3. BOUNDARY LOGIC — ``validate_score_request`` mirrors the request validation of
   ``python/bigrabbit/server/openai_api.py`` (``_score_normalize`` + the vocabulary
   range checks in ``handle_score``): duplicate ids allowed, out-of-range ids rejected,
   empty prompt / empty id list rejected, count mismatch rejected, the 64-prompt and
   1..256-ids caps. (The production validator lives behind fastapi imports and cannot
   be imported here; this mirror encodes the same rules — if the endpoint's rules
   change, change both.)
"""

import math
import struct
import sys

TOL = 1e-9

# --------------------------------------------------------------------------- #
# Tiny assertion harness (no pytest).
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


def close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(a - b) <= tol


def close_lists(a: list[float], b: list[float], tol: float = TOL) -> bool:
    return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))


# --------------------------------------------------------------------------- #
# Precision helpers: the engine's logits are bf16; the readout upcasts to fp32
# before the log-softmax (engine/score.py: x = ... .float()).
# --------------------------------------------------------------------------- #
def to_fp32(x: float) -> float:
    """Round-to-nearest-even fp64 -> fp32 (what .float() feeds the kernel)."""
    return struct.unpack(">f", struct.pack(">f", x))[0]


def to_bf16(x: float) -> float:
    """Round an fp32 value to bfloat16 (RNE on the truncated low 16 bits), returned
    as the fp32 value it represents. Models the engine's native logits dtype."""
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", rounded))[0]


# --------------------------------------------------------------------------- #
# The formula under test — mirror of engine/score.py gather_score_readout.
# --------------------------------------------------------------------------- #
def score_readout_formula(matrix: list[list[float]], token_ids: list[int]) -> list[float]:
    """Last row only, fp32 upcast first, FULL-vocabulary log-softmax, gather in order.

    ``matrix`` stands in for the forward's materialized last-position logits (one row
    per position of the prompt's life; only the final row — the prompt's last position
    — is what /v1/score reads). Duplicates in ``token_ids`` return duplicates.
    """
    row = matrix[-1]
    x = [to_fp32(v) for v in row]                      # fp32 upcast FIRST
    m = max(x)
    # logsumexp over the ENTIRE row (full-vocabulary normalization), not over the
    # requested ids only.
    lse = m + math.log(math.fsum(math.exp(v - m) for v in x))
    return [x[t] - lse for t in token_ids]


def readout_last_row(matrix: list[list[float]], token_ids: list[int]) -> list[float]:
    """The endpoint's readout shape: only the last row matters (prompt-length
    invariance — extra/changed prefix rows cannot move the result)."""
    return score_readout_formula(matrix, token_ids)


def reference_log_softmax(logits: list[float], token_ids: list[int]) -> list[float]:
    """Independent analytical reference: plain fp64 log-softmax without the max-shift
    trick (a different code path than the formula, same inputs)."""
    lse = math.log(math.fsum(math.exp(v) for v in logits))
    return [logits[t] - lse for t in token_ids]


# --------------------------------------------------------------------------- #
# Planted mutants (mutation self-test). Each encodes one of the three semantic
# traps the task names; the suite asserts every one of them is CAUGHT.
# --------------------------------------------------------------------------- #
def mutant_subset_norm(matrix: list[list[float]], token_ids: list[int]) -> list[float]:
    """PLANTED BUG: softmax over only the requested ids (the vLLM processed_logprobs
    trap — exact only when the labels are the whole vocabulary)."""
    row = matrix[-1]
    x = [to_fp32(row[t]) for t in token_ids]
    m = max(x)
    lse = m + math.log(math.fsum(math.exp(v - m) for v in x))
    return [v - lse for v in x]


def mutant_wrong_row(matrix: list[list[float]], token_ids: list[int]) -> list[float]:
    """PLANTED BUG: reads the FIRST row instead of the last (llama.cpp pre/post-
    sampling-style position confusion)."""
    row = matrix[0]
    x = [to_fp32(v) for v in row]
    m = max(x)
    lse = m + math.log(math.fsum(math.exp(v - m) for v in x))
    return [x[t] - lse for t in token_ids]


def mutant_skip_upcast(matrix: list[list[float]], token_ids: list[int]) -> list[float]:
    """PLANTED BUG: no fp32 upcast — the log-softmax arithmetic stays in bf16 (the
    SGLang temperature/precision-style trap), emulated by rounding every intermediate
    to bf16."""
    row = matrix[-1]
    x = [to_bf16(v) for v in row]
    m = max(x)
    shifted = [to_bf16(v - m) for v in x]
    total = to_bf16(math.fsum(math.exp(v) for v in shifted))
    lse = to_bf16(m + math.log(total))
    return [to_bf16(x[t] - lse) for t in token_ids]


# --------------------------------------------------------------------------- #
# Validation mirror of openai_api.py (/v1/score rules). Returns an error message or
# None. Encodes: text-only prompts (token-id prompts rejected), non-empty prompts,
# <= 64 prompts, flat-vs-nested token_ids pairing, 1..256 ids per prompt, and
# 0 <= id < vocab_size.
# --------------------------------------------------------------------------- #
SCORE_MAX_PROMPTS = 64
SCORE_MAX_TOKEN_IDS = 256


def validate_score_request(
    prompt,
    token_ids,
    vocab_size: int | None,
    max_prompts: int = SCORE_MAX_PROMPTS,
    max_ids: int = SCORE_MAX_TOKEN_IDS,
):
    """Mirror of openai_api._score_normalize + handle_score's vocabulary checks.
    ``prompt``: str | list | token-id shape. Returns an error string, or None."""
    # _is_token_prompt: non-empty list whose items are all ints, or all int lists.
    if (isinstance(prompt, list) and prompt
            and (all(isinstance(i, int) for i in prompt)
                 or all(isinstance(i, list) and all(isinstance(t, int) for t in i)
                        for i in prompt))):
        return "OpenAI token-id prompt inputs are not supported; pass text prompt strings instead"
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    if not prompts or any(not isinstance(p, str) or not p for p in prompts):
        return "prompt must not be empty"
    if len(prompts) > max_prompts:
        return f"at most {max_prompts} prompts per request, got {len(prompts)}"
    if (isinstance(token_ids, list) and token_ids
            and all(isinstance(t, int) and not isinstance(t, bool) for t in token_ids)):
        if len(prompts) != 1:
            return "a flat token_ids list applies to a single prompt; send one list per prompt"
        rows = [token_ids]
    else:
        if not isinstance(token_ids, list) or not all(isinstance(row, list) for row in token_ids):
            return ("token_ids must be a flat list of token ids (single prompt) or one list "
                    "of token ids per prompt")
        rows = [list(row) for row in token_ids]
        if len(rows) != len(prompts):
            return (f"prompt and token_ids counts differ: {len(prompts)} prompts vs "
                    f"{len(rows)} token-id lists")
    for row in rows:
        if not 1 <= len(row) <= max_ids:
            return f"each prompt needs between 1 and {max_ids} token ids, got {len(row)}"
    if vocab_size is not None:
        for row in rows:
            for tid in row:
                if not isinstance(tid, int) or isinstance(tid, bool) or not 0 <= tid < vocab_size:
                    return f"token_id {tid} is outside the vocabulary [0, {vocab_size})"
    elif any(tid < 0 for row in rows for tid in row):
        return "token_ids must be non-negative"
    return None


# --------------------------------------------------------------------------- #
# Tests.
# --------------------------------------------------------------------------- #
def test_precision_helpers():
    print("[precision helpers]")
    # bf16-exact values round-trip exactly; the upcast bf16->fp32 is exact (bf16 subset
    # of fp32). This is what makes "upcast first" well-defined for the engine's logits.
    exact = [0.0, 1.0, -1.0, 2.0, 0.5, -0.25, 30.0, 15.0, 5.0, 3.0]
    check("bf16-exact values are fixed points of to_bf16",
          all(to_bf16(v) == v for v in exact))
    check("bf16 -> fp32 upcast is exact",
          all(to_fp32(to_bf16(v)) == to_bf16(v) for v in exact + [0.1, 1 / 3, 123.456]))
    check("bf16 rounding really loses precision (mutation detection has margin)",
          to_bf16(0.1) != 0.1 and to_bf16(1.0000003) != 1.0000003)


def test_positive_controls():
    print("[positive controls]")
    # (a) Hand-computable case: logits bf16-exact; expected values assembled from
    # math.e directly (independent of both the formula and the reference).
    logits = [1.0, 2.0, 0.0, -1.0]
    ids = [0, 2, 0]  # duplicate id 0: returned twice, same value
    denom = math.log(math.e + math.e ** 2 + 1.0 + 1.0 / math.e)
    expected = [1.0 - denom, 0.0 - denom, 1.0 - denom]
    got = score_readout_formula([logits], ids)
    check("formula matches hand-assembled expectation (1e-9)",
          close_lists(got, expected), f"{got} vs {expected}")
    check("formula matches independent reference (1e-9)",
          close_lists(got, reference_log_softmax(logits, ids)), f"{got}")
    check("duplicate ids return duplicates in request order",
          got[0] == got[2] and len(got) == 3)
    # Probabilities over the FULL vocabulary sum to 1: exp(logprobs of all ids) == 1.
    all_ids = list(range(len(logits)))
    full = score_readout_formula([logits], all_ids)
    check("full-vocabulary exp(logprob) sums to 1",
          close(math.fsum(math.exp(v) for v in full), 1.0, 1e-9))

    # (b) Full-vocabulary normalization is observable: requested ids are a proper
    # subset, so subset normalization would give a different (wrong) answer.
    logits2 = [1.0, 2.0, 3.0, 4.0, 5.0]
    ids2 = [0, 4]
    got2 = score_readout_formula([logits2], ids2)
    ref2 = reference_log_softmax(logits2, ids2)
    subset2 = mutant_subset_norm([logits2], ids2)
    check("subset case: formula matches full-vocab reference (1e-9)",
          close_lists(got2, ref2), f"{got2} vs {ref2}")
    check("subset case: formula differs from subset-normalized result (coverage)",
          not close_lists(got2, subset2),
          "subset normalization would pass silently — detection has no margin")

    # (c) Last-position semantics: prefix rows may vary arbitrarily; the readout of
    # the last row is unchanged (prompt-length invariance).
    last = [1.0, 2.0, 0.0, -1.0]
    short_matrix = [[99.0, -99.0, 0.0, 50.0], last]
    long_matrix = [[0.5, -0.5, 7.0, 3.0], [-8.0, 2.0, 2.0, 2.0], last]
    ids3 = [1, 3, 1]
    a = readout_last_row(short_matrix, ids3)
    b = readout_last_row(long_matrix, ids3)
    check("last-position semantics: prefix changes do not move the readout",
          close_lists(a, b, 1e-12), f"{a} vs {b}")
    check("last-position semantics: single-row matrix agrees",
          close_lists(a, score_readout_formula([last], ids3), 1e-12))


def test_mutation_self_test():
    """The planted-bug implementations MUST be caught by the same comparisons the
    correct formula passes. If a mutant slips through, this suite fails."""
    print("[mutation self-test — planted bugs must FAIL]")
    # Detection inputs: each mutant's bug is observable on these.
    logits = [1.0, 2.0, 3.0, 4.0, 5.0]          # subset-norm + wrong-row detection
    matrix = [[9.0, 8.0, 7.0, 6.0, 5.0], logits]  # first row != last row
    ids = [0, 4]
    correct = score_readout_formula(matrix, ids)
    ref = reference_log_softmax(logits, ids)
    check("baseline: formula passes the reference comparison on the detection input",
          close_lists(correct, ref))

    m_subset = mutant_subset_norm(matrix, ids)
    check("MUTANT caught: subset-only normalization is wrong (full-vocab normalization "
          "is load-bearing)", not close_lists(m_subset, ref),
          f"mutant={m_subset} ref={ref} — subset norm slipped through")

    m_row = mutant_wrong_row(matrix, ids)
    check("MUTANT caught: reading the wrong row is wrong (last-position semantics are "
          "load-bearing)", not close_lists(m_row, ref),
          f"mutant={m_row} ref={ref} — wrong row slipped through")

    # Skip-upcast detection needs values whose bf16 intermediates round visibly.
    logits_precise = [1.0, 2.0, 3.0, 4.0, 5.0]
    matrix_precise = [logits_precise]
    correct_precise = score_readout_formula(matrix_precise, [0, 4])
    m_precise = mutant_skip_upcast(matrix_precise, [0, 4])
    check("baseline: formula passes the reference comparison on the precision input",
          close_lists(correct_precise, reference_log_softmax(logits_precise, [0, 4])))
    check("MUTANT caught: skipping the fp32 upcast (bf16 arithmetic) is wrong "
          "(fp32 semantics are load-bearing)",
          not close_lists(m_precise, correct_precise),
          f"mutant={m_precise} correct={correct_precise} — skip-upcast slipped through")

    # A wide-dynamic-range case: bf16 intermediates lose the log-sum entirely.
    logits_wide = [30.0, 0.0, -30.0, 15.0, -15.0]
    correct_wide = score_readout_formula([logits_wide], [0, 3])
    m_wide = mutant_skip_upcast([logits_wide], [0, 3])
    check("MUTANT caught on wide-dynamic-range logits",
          not close_lists(m_wide, correct_wide),
          f"mutant={m_wide} correct={correct_wide}")
    # And the correct formula still matches its reference there (the max-shift path
    # stays accurate where a naive fp64 sum would overflow-free but lose bits).
    check("wide-dynamic-range: formula still matches reference (1e-9)",
          close_lists(correct_wide, reference_log_softmax(logits_wide, [0, 3])))


def test_validation_boundaries():
    print("[validation boundaries — mirror of openai_api /v1/score rules]")
    V = 152000
    # Accepted shapes.
    check("single prompt + flat ids accepted", validate_score_request("hi", [1, 2, 3], V) is None)
    check("batch prompts + nested ids accepted",
          validate_score_request(["a", "b"], [[1], [2, 3]], V) is None)
    check("id 0 and vocab-1 accepted", validate_score_request("x", [0, V - 1], V) is None)
    check("256 ids (cap) accepted", validate_score_request("x", list(range(256)), V) is None)
    check("64 prompts (cap) accepted",
          validate_score_request([f"p{i}" for i in range(64)], [[i] for i in range(64)], V) is None)
    check("duplicate ids accepted (each returned separately)",
          validate_score_request("x", [5, 5, 5], V) is None)

    # Rejected: vocabulary range.
    check("negative id rejected", validate_score_request("x", [-1], V) is not None)
    check("id == vocab rejected", validate_score_request("x", [V], V) is not None)
    check("huge id rejected", validate_score_request("x", [10 ** 12], V) is not None)
    check("negative id rejected even with unknown vocab",
          validate_score_request("x", [-3], None) is not None)

    # Rejected: empty prompt / empty id lists.
    check("empty prompt rejected", validate_score_request("", [1], V) is not None)
    check("empty prompt inside a batch rejected",
          validate_score_request(["ok", ""], [[1], [2]], V) is not None)
    check("empty prompt list rejected", validate_score_request([], [1], V) is not None)
    check("flat empty token_ids rejected", validate_score_request("x", [], V) is not None)
    check("empty id row rejected", validate_score_request("x", [[]], V) is not None)
    check("empty id row in batch rejected",
          validate_score_request(["a", "b"], [[1], []], V) is not None)

    # Rejected: pairing / caps.
    check("count mismatch (2 prompts, flat ids) rejected",
          validate_score_request(["a", "b"], [1, 2], V) is not None)
    check("count mismatch (2 prompts, 1 id row) rejected",
          validate_score_request(["a", "b"], [[1, 2]], V) is not None)
    check("count mismatch (1 prompt, 2 id rows) rejected",
          validate_score_request("a", [[1], [2]], V) is not None)
    check("257 ids rejected", validate_score_request("x", list(range(257)), V) is not None)
    check("65 prompts rejected",
          validate_score_request([f"p{i}" for i in range(65)], [[i] for i in range(65)], V)
          is not None)

    # Rejected: token-id prompts (same rule as /v1/completions).
    check("token-id prompt (list[int]) rejected", validate_score_request([1, 2, 3], [1], V) is not None)
    check("token-id prompt (list[list[int]]) rejected",
          validate_score_request([[1], [2]], [1], V) is not None)

    # Rejected: non-str prompt entries (structural; the production endpoint 422s these
    # at the pydantic boundary — the mirror 400s them).
    check("non-str prompt entry rejected", validate_score_request(["ok", 5], [[1], [2]], V) is not None)

    # Whitespace-only prompt is NOT empty (tokenizes to >=1 token): accepted.
    check("whitespace prompt accepted", validate_score_request(" ", [1], V) is None)


def main() -> int:
    test_precision_helpers()
    test_positive_controls()
    test_mutation_self_test()
    test_validation_boundaries()
    print()
    if _failures:
        print(f"RESULT: FAIL — {len(_failures)}/{_checks} checks failed:")
        for name in _failures:
            print(f"  - {name}")
        return 1
    print(f"RESULT: PASS — all {_checks} checks passed (positive controls, mutation "
          f"self-test, validation boundaries).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
