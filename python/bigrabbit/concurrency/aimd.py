"""AIMD: the number of requests decoding together, from measured decode throughput alone (tokens
per second of the decode steps' own wall time), so any model can use it. rounds.py says which
steps count and what a round measures.

There is a settled limit and at times a try of another one. A try is one round between two at
the settled limit, and wins, as the new settled limit, when it is faster than what they
measured (``_round``). A try whose number did not run is dropped.

The search tries half of what runs until a half does not win by MARGIN, and starts again when
clearly more or fewer (``changed``) run than at the last one. After it, while the settled limit
holds requests back, the captured CUDA graph sizes (runtime ``graph_sizes``) next to it are
tried in turn. Each upward win doubles the next step, up to demand.

Two rounds in a row, each more than a quarter slower than the last at the same number, halve a
settled limit that is full. Without offloaded experts the limit stays at its start."""
from __future__ import annotations

from collections import deque

from bigrabbit.moe import is_offload_moe_backend
from bigrabbit.scheduler.llm.control_port import Decision, Queue, Step, at_size, changed, target_sizes

from .rounds import Rounds, Sums

ROUND, DROP = 256, 0.75  # long: one round's throughput varies by about a fifth
# A half that wins makes the other requests wait, so a tie must not be left to chance: a try
# that changes nothing measured less than 5% more nine times in ten (Qwen4). Only in the search:
# on the single sizes after it, a margin for the smaller one would make the limit creep up.
MARGIN = 0.05


class Aimd:
    name = "aimd"
    wide_admission = True
    fixed = False

    @classmethod
    def from_config(cls, config, runtime: dict) -> Aimd:
        control = cls(runtime["default_rows"], config.max_running_req, runtime["graph_sizes"])
        control.fixed = not is_offload_moe_backend(config.moe_backend)
        return control

    def __init__(self, start: int, cap: int, sizes: list[int]) -> None:
        """``start``: the engine's default admission count, so short bursts run as without
        concurrency control; ``cap``: the request rows it may climb to; ``sizes``: the
        captured CUDA graph batch sizes. Every limit is one of them, up to ``cap``."""
        self.sizes = target_sizes(sizes, cap)
        self.limit = at_size(self.sizes, start)  # settled; during a try rounds.limit is another
        self.rounds = Rounds(self.limit, self.sizes[-1], ROUND)
        self.base = (0, 0.0)  # what ran in the last round at the settled limit, tokens/s
        self.tried: tuple | None = None  # the limit of a try not yet judged, tokens/s
        self.searching, self.searched = True, 0  # what ran as the search began
        self.direction = -1  # of the next size to try after the search
        self.growth = 0
        self.slow = self.halvings = self.finished = 0
        self.history: deque[dict] = deque(maxlen=32)

    def on_step(self, step: Step) -> None:
        if not self.fixed:
            self.rounds.on_step(step)

    def decide(self, queue: Queue, ledger) -> Decision:
        done = self.rounds.see(queue)
        if done:
            self._round(*done)
        return self.rounds.decision(queue)

    def _round(self, ran: int, sums: Sums) -> None:
        self.finished += 1
        speed = 1000 * sums.tokens / sums.ms
        if self.rounds.limit != self.limit:
            self.tried = (ran, speed) if ran == self.rounds.limit else None
            return self.rounds.start(self.limit)
        before, self.base = self.base, (ran, speed)
        if self.tried:
            (limit, fast), self.tried = self.tried, None
            # The mean of the same number before and after cancels a steady drift, as when
            # contexts grow; the mean of two numbers is a speed that neither ran at.
            beside = (before[1] + speed) / 2 if ran == before[0] else max(before[1], speed)
            won = fast > (1 + MARGIN * self.searching) * beside
            self.history.append(dict(
                phase="probe" if self.searching else "climb", origin=before[0],
                before=round(before[1], 1), after=round(speed, 1), tried=limit,
                tokens_per_s=round(fast, 1), won=won))
            if won:  # a round of its own before the next try, which goes on the same way
                self.direction = 1 if limit > self.limit else -1
                self.growth = max(0, limit - self.limit)
                self.limit = self.searched = limit
                return self.rounds.start(limit)
            self.searching = False
        same = ran == before[0] == self.limit
        self.slow = self.slow + 1 if same and speed < DROP * before[1] else 0
        if self.slow == 2:  # the load itself got heavier
            self.halvings += 1
            self.slow, self.direction = 0, 1  # fewer were just skipped
            self.limit = self.searched = at_size(self.sizes, ran // 2)
            self.history.append(dict(event="halve", target=ran, next=self.limit))
            return self.rounds.start(self.limit, pause=True)
        if self.searching or changed(ran, self.searched):
            self.searching, self.searched = True, ran
        self.rounds.start(self._next(ran))

    def _next(self, ran: int) -> int:
        """The limit to try against what ``ran``, or the settled one when there is none."""
        runs = min(self.rounds.demand, self.limit)  # without a try
        growth, self.growth = self.growth, 0
        half = at_size(self.sizes, ran // 2)
        if changed(runs, ran):  # measured for another load: a try would hold up this one
            return self.limit
        if self.searching and half < ran:
            return half
        self.searching = False
        if ran == self.limit:
            for _ in range(2):
                beyond = [s for s in self.sizes if (s - self.limit) * self.direction > 0]
                size = min(beyond, key=lambda s: abs(s - self.limit), default=runs)
                if growth and self.direction > 0:
                    goal = min(self.rounds.demand, self.limit + 2 * growth)
                    size = max(size, at_size(self.sizes, goal))
                self.direction = -self.direction  # the other way next, unless this try wins
                if size <= self.rounds.demand and size != runs:
                    return size
        return self.limit

    def report(self) -> dict:
        return dict(target=self.rounds.limit, origin=self.limit,
                    phase="fixed" if self.fixed else "probe" if self.searching else "climb",
                    rounds=self.finished, halvings=self.halvings, paused=self.rounds.paused,
                    history=list(self.history))
