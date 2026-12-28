"""Score readout for ``POST /v1/score``: full-vocabulary log-softmax values at the
prompt's last position, gathered at caller-requested token ids.

The endpoint never samples for the client: a score request rides the ordinary prefill
pipeline (``max_tokens=1``, its sampled token discarded by the API handler) and the
readout gathers ``log p(token | prompt)`` from the PRE-sampling last-position logits a
forward already materializes for sampling (``engine.forward_batch`` /
``engine.finish_layer_group_prefill``). This module owns only the gather:

- full-vocabulary normalization: ``logsumexp`` runs over the whole logits row, never
  over just the requested ids (the AnyJev backend contract, anyjev/backends/base.py);
- fp32 upcast first, then the log-softmax arithmetic (numerical stability);
- no resident buffers: the only allocations are the small fp32 upcast of the score
  rows and the [N] gather result, both transient per score forward; ordinary forwards
  (no request carries ``score_token_ids``) get ``None`` back from their first line and
  execute exactly the path they executed before;
- the host copy is issued non-blocking on the current stream: callers must record their
  ``copy_done_event`` after this returns so the reply path stays overlap-safe (the same
  discipline ``next_tokens_cpu`` follows).

The returned ``readout`` is ``(cpu_tensor, entries)``: ``cpu_tensor`` is a 1-D fp32 CPU
tensor holding every requested logprob in (score row, requested-id) order; ``entries``
is ``[(row, offset, count), ...]`` — ``row`` indexes the request rows of the logits
tensor this readout was gathered from, ``[offset, offset + count)`` that row's slice of
the flat tensor, in the request's id order (duplicates allowed, each returned separately).
"""

from __future__ import annotations

import torch


def gather_score_readout(reqs, last_logits: torch.Tensor):
    """Gather the score requests' last-position log-softmax values, or None.

    ``last_logits`` is ``[rows, vocab]`` of PRE-sampling logits with one last-position
    row per request, in ``reqs`` order — the same rows ``sampler.sample`` consumes.
    A request participates when it carries a non-empty ``score_token_ids`` list.
    Read-only with respect to ``last_logits``: the sampler reads the same tensor next.
    """
    rows = [(index, req.score_token_ids) for index, req in enumerate(reqs)
            if getattr(req, "score_token_ids", None)]
    if not rows:
        return None
    device = last_logits.device
    row_ids = [index for index, _ in rows]
    counts = [len(ids) for _, ids in rows]
    flat_ids = [token_id for _, ids in rows for token_id in ids]
    # Each flat entry's row in the GATHERED x: index_select compacts the score rows, so
    # x's row j is the j-th score request — rows_t must be that compact position, never
    # the request's position in reqs (a score request behind any ordinary request would
    # index past x.shape[0]: device-side assert, IndexKernel.cu). `entries` below keep
    # the absolute rows — the delivery view pairs on those.
    row_of = [j for j, count in enumerate(counts) for _ in range(count)]
    picked_ids = torch.tensor(row_ids, dtype=torch.int64, device=device)
    ids = torch.tensor(flat_ids, dtype=torch.int64, device=device)
    rows_t = torch.tensor(row_of, dtype=torch.int64, device=device)
    # fp32 upcast of the score rows first, then the full-vocabulary log-softmax:
    # log_softmax(x)[t] = x[t] - logsumexp(x) over the ENTIRE row. The in-place
    # subtract keeps the transient to one [score_rows, vocab] fp32 buffer.
    x = last_logits.index_select(0, picked_ids).float()
    lse = torch.logsumexp(x, dim=-1, keepdim=True)
    x -= lse
    gathered = x[rows_t, ids]
    cpu = gathered.to("cpu", non_blocking=True)
    entries = []
    offset = 0
    for row, count in zip(row_ids, counts):
        entries.append((row, offset, count))
        offset += count
    return cpu, entries


def split_score_readout(readout, start: int, stop: int):
    """The entries of ``readout`` whose rows fall in ``[start, stop)``, re-indexed to a
    split output's row space; None when the split carries no score rows (or the readout
    is None — the ordinary path).

    Mixed-batch outputs are split into decode/prefill views (``TextExecution.direct``);
    without this the view's row indices would point at the wrong requests. The flat
    tensor is never copied here: its slices stay views read only after the caller's
    copy-done event synchronized (``Completion.__init__``), so an in-flight async D2H
    is safe.
    """
    if readout is None:
        return None
    flat, entries = readout
    kept = [(row - start, offset, count)
            for row, offset, count in entries if start <= row < stop]
    return (flat, kept) if kept else None
