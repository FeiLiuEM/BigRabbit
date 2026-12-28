"""The paper's online concurrency learner (Algorithm 1, but started from what runs) as the only
controller: the expert miss law (cost.py) and the limit it implies (decide.py). The engine
prices the experts (runtime ``expert_ms``: pi per expert a step misses, d per cached expert it
reads); everything else comes from served steps. Only the MoE layers whose experts a GPU cache
holds (runtime ``expert_layers``) miss; with none a step is its base time. Steps count once the
expert cache has filled; rounds.py says which ones, and what a round measures.

The first round is without a limit, and so again when there are a third more requests than when
the limit last held nobody back; the next is at half of what ran, unless that is no less or a
clearly different number was measured lately. Every later round refits the law and moves to the
k with the least modelled time per token (``_price``), a measured k at its measured time; when
that is all that could run, nobody is held back. Requests pause at once only when the limit
halves what ran. Limits are captured CUDA graph sizes (runtime ``graph_sizes``)."""
from __future__ import annotations

import numpy as np

from bigrabbit.scheduler.llm.control_port import Decision, Queue, Step, at_size, changed, target_sizes

from ..rounds import Rounds, Sums
from .cost import MissLaw
from .decide import Decider

ROUND, TOLERANCE = 128, 0.05
# Only recent rounds: every round's end discounts the steps of the ones before by DECAY (half-life
# HALF_LIFE rounds, about six minutes at the served load's ~45 s rounds, while its step time at
# one k drifted ~40% in fifteen), and a k counts as measured while RECENT steps remain.
HALF_LIFE = 8
DECAY, RECENT = 0.5 ** (1 / HALF_LIFE), ROUND / 4


def _holders(queue: Queue) -> int:
    """The requests whose memory the ledger's request bytes hold: running ones and those
    still on the GPU while being paused or parked (paused, not yet on the host)."""
    return max(1, len(queue.running) + sum(not on_host for _, _, on_host in queue.paused))


class Learner:
    name = "learn"
    wide_admission = True
    expert_prices = True

    @staticmethod
    def unsupported(config, runtime: dict) -> str | None:
        """The step model knows no draft acceptance."""
        if config.speculative_num_steps:
            return "speculative decoding is on"
        if runtime["expert_layers"] and runtime["expert_ms"] is None:
            return "learn needs the expert prices of a `br bench bw` profile, which is missing"
        return None

    @classmethod
    def from_config(cls, config, runtime: dict) -> Learner:
        """The miss law's geometry: the cached MoE layers and the model's experts."""
        model, layers = config.model_config, runtime["expert_layers"]
        geometry, prices = (((layers, model.num_experts, model.num_experts_per_tok),
                             runtime["expert_ms"]) if layers else ((0, 1, 1), (0.0, 0.0)))
        return cls(config.max_running_req, prices, geometry, runtime["graph_sizes"])

    def __init__(self, max_running: int, prices: tuple[float, float],
                 geometry: tuple[int, int, int], sizes: list[int]) -> None:
        self.miss_ms, self.read_ms = prices
        self.sizes = target_sizes(sizes, max_running)
        self.law, self.decider = MissLaw(*geometry), Decider(self.sizes)
        self.rounds = Rounds(self.sizes[-1], self.sizes[-1], ROUND)
        # opening: until the law has two numbers; asked: the requests there were in the last
        # round whose limit held nobody back
        self.opening, self.asked = True, 0.0
        self.measured: dict[int, Sums] = {}  # k -> its rounds, decayed every round
        self.filled, self.missed = False, 0.0
        # measured base ms by k; the bases' slope in k when two or more were last measured
        # (flat before that)
        self.base: dict[int, float] = {}
        self.slope = 0.0
        self.finished, self.check, self.reason = 0, None, None
        self.beyond, self.deviations = 0, []  # rounds beyond TOLERANCE; the last 64 deviations

    def on_step(self, step: Step) -> None:
        if not self.filled:  # until the cache has turned over once, misses are cold ones
            self.missed += step.misses
            self.filled = self.missed >= step.expert_slots or step.misses == 0
        if self.filled:
            self.rounds.on_step(step)

    def decide(self, queue: Queue, ledger) -> Decision:
        done = self.rounds.see(queue)
        if done:
            self._round(*done, queue, ledger())
        return self.rounds.decision(queue)

    def _round(self, k: int, now: Sums, queue: Queue, ledger) -> None:
        """A round is done: refit the law and choose the next limit."""
        price = self._fit(k, now)
        limit, demand, top = self.rounds.limit, self.rounds.demand, self.sizes[-1]
        pool, each = ledger.pool_bytes, ledger.request_bytes / _holders(queue)
        if pool and each:  # a limit below what memory holds hides that it holds no more
            demand = min(demand, int((pool - ledger.floor_bytes) / each))
        demand = max(1, demand)
        there, half = now.there / now.steps, at_size(self.sizes, k // 2)
        if k < limit or limit == top:
            self.asked = there
        elif there > self.asked and changed(there, self.asked):
            self.opening = True
            return self.rounds.start(top)
        if self.opening and not any(changed(j, k) for j in self.base):
            if changed(demand, k):  # another load by now: measure that first
                return self.rounds.start(top)
            if half < k:
                return self.rounds.start(half, pause=True)
        self.opening = False

        def slots_left(j: int) -> float:
            if not pool or not ledger.slot_bytes:
                return now.slots / now.steps  # a pool that does not move expert slots
            return (pool - j * each) / ledger.slot_bytes

        best = self.decider.target(price, list(self.base), slots_left, demand)
        self.rounds.start(best if best < demand else top, pause=best <= k // 2)

    def _fit(self, k: int, now: Sums):
        """Refits the law to a round that ran k and reports it against that round; returns the
        price of a step (``_price``)."""
        self.finished += 1
        self.measured = {j: s.plus(Sums(), DECAY) for j, s in self.measured.items()}
        self.measured[k] = self.measured.get(k, Sums()).plus(now)
        self.law.fit(self.measured)
        price = self._price(sorted(j for j, s in self.measured.items() if s.steps >= RECENT))
        actual, predicted = now.ms / now.steps, price(k, now.slots / now.steps)
        self.check = dict(k=k, measured_ms=round(actual, 3), predicted_ms=round(predicted, 3))
        deviation = actual / predicted - 1
        self.deviations = self.deviations[-63:] + [round(deviation, 4)]
        if abs(deviation) > TOLERANCE:
            self.beyond += 1
            self.reason = (f"step time at k={k}: measured {actual:.2f} ms, model "
                           f"{predicted:.2f} ms ({deviation:+.1%}), beyond {TOLERANCE:.0%}")
        return price

    def _price(self, measured: list[int]):
        """Step ms at k and C slots: the base measured at k, else the measured bases' line in
        k, plus the modelled d D(k) + pi X(k, C). A base is what the law leaves unexplained at
        the slots measured, so with the same slots a measured k costs what it measured, however
        badly the law fits it. Below the smallest measured k the base per request is at least
        that k's: a slow round at many requests tilts the line and would promise a speed-up at
        every smaller k."""
        def experts(k: int, slots: float) -> float:
            return self.read_ms * self.law.distinct(k) + self.miss_ms * float(
                self.law.misses(k, slots, *self.law.ab))

        rounds = [self.measured[j] for j in measured]
        self.base = {j: s.ms / s.steps - experts(j, s.slots / s.steps) for j, s in zip(measured, rounds)}
        ks, bases = np.array(measured, float), np.array(list(self.base.values()))
        if len(ks) >= 2:
            self.slope, offset = np.polyfit(ks, bases, 1, w=np.sqrt([s.steps for s in rounds]))
        else:
            offset = bases[0] - self.slope * ks[0]

        def price(k: int, slots: float) -> float:
            base = self.base.get(k, offset + self.slope * k)
            if k < ks[0]:
                base = max(base, bases[0] * k / ks[0])
            return base + experts(k, slots)
        return price

    def report(self) -> dict:
        return dict(
            phase="start" if self.opening else "follow", target=self.rounds.limit,
            rounds=self.finished, paused=self.rounds.paused, reason=self.reason,
            beyond_tolerance=self.beyond, deviations=self.deviations, last_round=self.check,
            prices=dict(miss_ms=round(self.miss_ms, 5), read_ms=round(self.read_ms, 5)),
            alpha=round(self.law.ab[0], 4), beta=round(self.law.ab[1], 4),
            samples={str(k): int(s.steps) for k, s in sorted(self.measured.items())},
            base={str(k): round(v, 3) for k, v in sorted(self.base.items())},
            ms_per_token={str(k): round(v, 4) for k, v in sorted(self.decider.costs.items())})
