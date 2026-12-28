"""One DFlash2 request, from the page and token rows to independent round outputs."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["slot", "actual", "physical", "mask_token", "dummy"],
            do_not_specialize_on_alignment=["tokens", "pages", "firsts"])
def _stage_one(slot, firsts, tokens, pages, inputs, positions, locations, starts, selected,
               plan, actual, physical, mask_token, dummy, BLOCK: tl.constexpr):
    # The attention plan consumes the same table, width and two query offsets.
    tl.store(plan, slot)
    tl.store(plan + 1, actual)
    tl.store(plan + 2, 0)
    tl.store(plan + 3, actual)
    j = tl.arange(0, BLOCK)
    first = tl.load(firsts)
    anchor = tl.load(tokens + first)
    live = j < actual
    location = tl.load(pages + first + j, live, other=dummy)
    tl.store(inputs + j, tl.where(j == 0, anchor, mask_token), j < physical)
    tl.store(positions + j, tl.where(live, first + j, 0), j < physical)
    tl.store(locations + j, location, j < physical)
    tl.store(starts + j, tl.where(live, 0, j), j < physical)
    tl.store(selected + j, tl.where(j + 1 < actual, j + 1, physical - 1), j + 1 < physical)


def stage_one(slot, firsts, tokens, pages, inputs, positions, locations, starts, selected,
              actual, physical, mask_token, dummy):
    plan = inputs.new_empty((4,))
    _stage_one[(1,)](slot, firsts, tokens[slot], pages[slot], inputs, positions, locations, starts,
                     selected, plan, actual, physical, mask_token, dummy,
                     max(32, triton.next_power_of_2(physical)), num_warps=1)
    return plan.split((1, 1, 2))


@triton.jit(do_not_specialize=["steps"], do_not_specialize_on_alignment=["pool", "firsts", "counts"])
def _publish_one(pool, firsts, counts, tokens, confidence, output, scores, steps, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    token = tl.load(tokens + j, j <= steps, other=0)
    score = tl.load(confidence + j, j < steps, other=0.)
    tl.store(output + j, token, j <= steps)
    tl.store(scores + j, score, j < steps)
    live = j < steps
    if counts is not None:
        live = live & (tl.load(counts) > 0)
    tl.store(pool + tl.load(firsts) + 1 + j, token, live)


def publish_one(pool, batch, tokens, confidence):
    output = tokens.new_empty(tokens.shape)
    scores = confidence.new_empty(confidence.shape)
    width = tokens.shape[1]
    _publish_one[(1,)](pool[batch.reqs[0].table_idx], batch.query_starts_device,
                       batch.query_lengths_device, tokens, confidence, output, scores,
                       width - 1, max(32, triton.next_power_of_2(width)), num_warps=1)
    return output, scores
