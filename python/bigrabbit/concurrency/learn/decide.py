"""The target of the paper's learner: the k with the least modelled time per token,
T(k, C(k)) / k, or the largest within TIE of it: as fast, and fewer requests wait. It is one of
the captured CUDA graph batch sizes (a count between two sizes pads up to the larger graph) or
the number of requests that could run, at most one size above the measured ones. Below them the
law may look as far as it likes: a wrong move costs one round and is then priced as measured.
With probability EXPLORE it is the size next to the best instead, to keep measuring both sides."""
from __future__ import annotations

import random
from bisect import bisect_right

from bigrabbit.scheduler.llm.control_port import at_size

EXPLORE, TIE = 0.2, 0.02


class Decider:
    def __init__(self, sizes: list[int]) -> None:
        self.sizes = sizes  # ascending
        self.rng = random.Random(0)
        self.costs: dict[int, float] = {}  # modelled ms per token of the last candidates

    def target(self, price, measured: list[int], slots_left, demand: int) -> int:
        """``price(k, slots)``: modelled step ms; ``slots_left(k)``: the expert slots k
        requests leave; ``demand``: the requests that could run."""
        top = bisect_right(self.sizes, max(measured))
        self.costs = {k: price(k, slots_left(k)) / k
                      for k in sorted({min(k, demand) for k in self.sizes[:top + 1]})}
        allowed = {k: v for k, v in self.costs.items() if v > 0}  # a line can fall below 0
        if not allowed:
            return at_size(self.sizes, min(measured))
        least = min(allowed.values())
        best = max(k for k, v in allowed.items() if v <= (1 + TIE) * least)
        if self.rng.random() < EXPLORE:
            near = list(self.costs)
            i = near.index(best) + self.rng.choice((-1, 1))
            if 0 <= i < len(near) and near[i] in allowed:
                best = near[i]
        return best
