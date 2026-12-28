"""What the concurrency strategies share: the limit in force, and what the decode steps under it
measured. Three numbers are kept apart. The limit is how many requests may run. The demand is
how many could run now, all there are or as many as memory holds, and only helps to choose the
next limit. What ran is the number a round measured, and only that number owns its speed.

A step counts for the number that ran in it, if that filled the limit or was all there are,
after SETTLE steps at a new limit. A round ends after ``length`` steps, once one number has OWN of
them, and measures the most frequent number, from that number's steps alone."""
from __future__ import annotations

from typing import NamedTuple

from bigrabbit.scheduler.llm.control_port import Decision, Queue, Step, select_for_target

SETTLE = 8
# When the number of requests keeps changing, none has a whole round for minutes. 64 steps
# suffice: with neighbours of 64 steps, AIMD takes a try that changes nothing for 5% faster in 13%
# of cases instead of 11%; with fewer, the learner's half-life would soon forget the number.
OWN = 64


class Sums(NamedTuple):
    steps: float = 0
    slots: float = 0
    misses: float = 0
    ms: float = 0
    tokens: float = 0
    there: float = 0  # requests, those kept out included

    def plus(self, other: Sums, weight: float = 1) -> Sums:
        """This, times ``weight``, and ``other``."""
        return Sums(*(a * weight + b for a, b in zip(self, other)))


class Rounds:
    def __init__(self, limit: int, cap: int, length: int) -> None:
        self.cap, self.length = cap, length
        self.there = self.demand = limit
        self.paused = 0
        self.start(limit)

    def start(self, limit: int, pause: bool = False) -> None:
        """A new round, at ``limit``. Requests above it end by themselves; what is left of them
        after a whole round is paused, or at once with ``pause``."""
        self.limit, self.pause = limit, pause
        self.settle = self.over = 0  # over: steps in a row above the limit
        self.now: dict[int, Sums] = {}  # what ran -> its steps in this round

    def on_step(self, step: Step) -> None:
        self.over = self.over + 1 if step.k > self.limit else 0
        if min(self.limit, self.demand) <= step.k <= self.limit:
            if self.settle < SETTLE:
                self.settle += 1
            else:
                row = Sums(1, step.expert_slots, step.misses, step.wall_ms, step.tokens,
                           self.there)
                self.now[step.k] = self.now.get(step.k, Sums()).plus(row)

    def see(self, queue: Queue) -> tuple[int, Sums] | None:
        """The queue at a decision; returns what ran and its steps if the round is done."""
        running = len(queue.running)
        self.there = min(self.cap, running + queue.waiting_new + len(queue.paused))
        full = queue.mem_short and running < self.limit  # as of the last attempt to admit one
        self.demand = running if full else self.there
        if sum(s.steps for s in self.now.values()) < self.length:
            return None
        ran = max(self.now, key=self.now.get)
        return (ran, self.now[ran]) if self.now[ran].steps >= OWN else None

    def decision(self, queue: Queue) -> Decision:
        """Carries out the limit."""
        decision = select_for_target(queue, self.limit, self.pause or self.over >= self.length)
        if decision.pause:
            self.pause, self.over, self.paused = False, 0, self.paused + len(decision.pause)
        return decision
