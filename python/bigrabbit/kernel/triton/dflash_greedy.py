"""Batched DFlash2 greedy selection with one BF16 einsum per step."""

import torch
import triton
import triton.language as tl


@triton.jit
def _advance(U, IDS, DOT, SCORES, PATH, H, PRED, JOINT, steps):
    b = tl.program_id(0)
    k = tl.arange(0, 16)
    i = b * steps * 16 + k
    scores = tl.load(U + i) + tl.load(DOT + b * 16 + k).to(tl.float32)
    tl.store(SCORES + i, scores)
    winner = tl.argmax(scores, axis=0, tie_break_left=True)
    token = tl.load(IDS + b * steps * 16 + winner)
    tl.store(PATH + b * steps, token)
    if H is not None:
        r = tl.arange(0, 256)
        h = tl.load(H + b * steps * 256 + r).to(tl.float32)
        p = tl.load(PRED + token * 256 + r).to(tl.float32)
        tl.store(JOINT + b * 256 + r, h * p)


def greedy_path(hidden, unary, candidates, anchor_ids, predecessor, successor):
    """Given projected BF16 rows [B,T,256], return path, candidates, None, confidence."""
    batch, steps, rank = hidden.shape
    ids = candidates.transpose(0, 1).reshape(-1)
    followers = successor.index_select(0, ids).view(steps, batch, 16, rank)
    joint = predecessor.index_select(0, anchor_ids) * hidden[:, 0]
    scores = torch.empty_like(unary)
    path = candidates.new_empty((batch, steps))
    for step in range(steps):
        # Keep the original 1xR by Rx16 reduction and its BF16 rounding.
        dot = torch.einsum("br,bkr->bk", joint, followers[step])
        next_h = hidden[:, step + 1] if step + 1 < steps else None
        _advance[(batch,)](unary[:, step], candidates[:, step], dot, scores[:, step],
                           path[:, step], next_h, predecessor, joint, steps, num_warps=1)
    confidence = torch.softmax(scores, dim=-1).amax(-1)
    return path, candidates, None, confidence
