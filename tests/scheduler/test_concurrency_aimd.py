"""The concurrency strategies on a made-up machine, and the step times that the scheduler gives them."""

from __future__ import annotations

import random
import time
from collections import Counter
from functools import cache
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

from bigrabbit.concurrency import build
from bigrabbit.core import Ledger
from bigrabbit.engine.window_stats import WindowStats
from bigrabbit.scheduler.llm.control_io import step_view
from bigrabbit.scheduler.llm.control_port import Queue, Step, changed

RANDOM_LOADS = 128                          # for each strategy, in PARTS cases; more of them find more
HISTORIES = 24                              # the same for the loads that a shortage of memory precedes
PARTS = 8
SIZES = [*range(1, 33), *range(36, 97, 4)]
ROUND = {"aimd": 256, "learn": 128}         # steps; 8 more pass before each round
NO_STEP = Step(k=0, wall_ms=0, tokens=0, misses=0, distinct=0, expert_slots=0)
LOOK = {"aimd": 1, "learn": 8}              # steps from one report to the next; the learner's is slow
EXPERTS = 40 * 128                          # in 40 layers, of which a token uses 8 in each
READ_MS = 0.0015
CHUNK, PAUSE = 512, 3                       # tokens of a prompt in one decision; decisions that a pause takes
GROWTH = 32                                 # tokens that the scheduler leaves free for each request


def _model(ms, experts=False):
    """Steps that take ``ms(k)`` with k requests, for a strategy that looks at nothing else."""
    step = cache(lambda k, _=None: Step(k=k, wall_ms=ms(k), tokens=k, misses=0, distinct=k * experts, expert_slots=512 * experts))
    return SimpleNamespace(step=step, pool=0, request=0, expert_ms=(0.05, READ_MS) if experts else None)


def _expert_model(alpha, beta, miss_ms, pool, request, base_ms, request_ms=0):
    """Steps with an expert cache that follow the paper's miss law. The experts have the slots of ``pool`` that the requests leave,
    each of which takes ``request`` slots if ``step`` is not told how many are left."""
    theta = (1 - 8 / 128) ** (-1 / alpha) - 1

    def distinct(tokens):
        return EXPERTS * (1 - (1 + theta * tokens) ** -alpha)

    def step(k, slots=None):
        slots = slots or pool - k * request
        window = (((1 - slots / EXPERTS) ** (-1 / alpha) - 1) / (theta * k)) ** (1 / beta)      # steps whose experts are cached
        misses = distinct(k * (window + 1) ** beta) - slots
        return Step(k=k, wall_ms=base_ms + request_ms * k + READ_MS * distinct(k) + miss_ms * misses, tokens=k,
                    misses=round(misses), distinct=round(distinct(k)), expert_slots=round(slots))
    return SimpleNamespace(step=cache(step), pool=pool, request=request, expert_ms=(miss_ms, READ_MS))


class Machine:
    """Decodes requests in steps, does what the control decides, and notes what a strategy must never do."""

    def __init__(self, strategy, model, cap=96, start=64):
        self.strategy, self.model, self.cap, self.start, self.sizes = strategy, model, cap, start, [k for k in SIZES if k <= cap]
        self.running, self.paused, self.waiting, self.left = [], [], [], []
        self.ran, self.ms, self.held, self.limits, self.faults, self.history = [], [], [], [], [], []
        self.compared_at = self.home = self.searched = None
        self.before = self.just_paused = self.measured = None
        layers, experts = (40, 128) if model.expert_ms else (0, 0)
        config = SimpleNamespace(concurrency_control=strategy, prefill_ahead="off", max_running_req=cap, speculative_method="none",
                                 speculative_num_steps=0, moe_backend="offload" if experts else "gpu",
                                 model_config=SimpleNamespace(num_experts=experts, num_experts_per_tok=8, num_layers=40))
        self.control = build(config, {"expert_layers": layers, "default_rows": min(cap, start), "graph_sizes": self.sizes,
                                      "expert_ms": model.expert_ms})

    def rate(self, k):
        return k / self.model.step(k).wall_ms

    def speeds(self, k):
        """The slowest and the fastest that k at once gave lately."""
        times = [ms for ran, ms in zip(self.ran[-1500:], self.ms[-1500:]) if ran == k] or [float("inf")]
        return k / max(times), k / min(times)

    def speed(self, first, end=None):
        """From one step to another, all numbers that ran included."""
        return sum(self.ran[first:end]) / sum(self.ms[first:end])

    def present(self):
        return len(self.running) + len(self.paused) + len(self.waiting)

    def fit(self):
        """How many of the present requests memory holds, or held in the last round while it was short."""
        return self.present()

    def arrive(self, *tokens):
        self.waiting += range(len(self.left), len(self.left) + len(tokens))
        self.left += tokens

    def step(self):
        there, was_paused, started = self.present(), {*self.paused}, [*self.running, *self.paused]
        queue = Queue([(r, r) for r in self.running], len(self.waiting), [(r, r, True) for r in self.paused], [], mem_short=False)
        ledger = Ledger(round(self.model.pool), round(self.model.request * len(self.running)), 0, 1.0)
        decision = self.control.decide(queue, lambda: ledger)
        resumed = self.paused if decision.resume is None else decision.resume
        if resumed or decision.pause:
            self.running = sorted({*self.running, *resumed} - {*decision.pause})
            self.paused = sorted({*started} - {*self.running})
        admitted = len(self.waiting) if decision.admit_new is None else decision.admit_new
        self.running, self.waiting = self.running + self.waiting[:admitted], self.waiting[admitted:]
        self.watch(there, {*self.paused} - was_paused, look=resumed or decision.pause)
        step = self.model.step(len(self.running)) if self.running else NO_STEP
        if step.k:
            self.control.on_step(step)
        self.run(step)

    def run(self, step):
        self.ran.append(step.k)
        self.ms.append(step.wall_ms)
        self.held.append(bool(self.waiting or self.paused))
        for r in self.running:
            self.left[r] -= 1
        self.running = [r for r in self.running if self.left[r]]

    def watch(self, there, just_paused, look):
        """Notes the limit, and what is wrong with this decision."""
        if look or len(self.ran) % LOOK[self.strategy] == 0:
            self.report = self.control.report()[self.strategy]
        if self.control.switched:
            self.fault(self.control.switched)
        report, limit, last = self.report, self.report["target"], self.ran[-ROUND[self.strategy]:]
        if limit not in self.sizes:
            self.fault(f"the limit {limit} is no graph size")
        if self.before == (there, len(self.left)) and self.just_paused & {*self.running}:
            self.fault("a request was paused for a single step")
        could_run = min(there, self.limits[-1], self.fit()) if just_paused and self.limits else 0
        if just_paused and limit <= could_run / 2 and sum(k > 0.75 * could_run for k in last) < len(last) / 4:
            self.fault(f"{limit} of {there} requests are left to run after a round with {Counter(last).most_common(1)[0][0]}")
        self.before, self.just_paused = (there, len(self.left)), just_paused
        self.limits.append(limit)
        measured, self.measured = self.measured, report.get("last_round")
        if self.measured and self.measured != measured:
            self.booked(self.measured, self.measured["k"], self.measured["k"] / self.measured["measured_ms"])
        history = [entry for entry in report.get("history", ()) if "tried" in entry]
        if history != self.history:
            self.history, self.compared_at = history, len(self.ran)
            self.judge(history[-1])

    def judge(self, verdict):
        """A new verdict of aimd against what ran most in the rounds before and after the try."""
        end, tried = len(self.ran), verdict["tried"]
        last = max(i for i in range(end) if self.limits[i] == tried)
        first = max((i + 1 for i in range(last) if self.limits[i] != tried), default=0)
        around = _most(self.ran[max(0, first - 256):first]), _most(self.ran[max(last + 1, end - 256):end])
        self.booked(verdict, tried, verdict["tokens_per_s"] / 1000)
        self.booked(verdict, verdict["origin"], verdict["before"] / 1000)
        self.home = tried if verdict["won"] else self.limits[end - 1]
        if tried <= verdict["origin"] // 2:
            self.searched = verdict["origin"]
        if verdict["won"] and any(self.speeds(k)[0] >= self.speeds(tried)[1] for k in around if k != tried):
            self.fault(f"{verdict}, but {tried} is not faster than both of {around}")

    def booked(self, entry, k, speed):
        slowest, fastest = self.speeds(k)
        if not 0.95 * slowest <= speed <= 1.05 * fastest:
            self.fault(f"{entry}, but this is not what {k} at once gave")

    def fault(self, text):
        self.faults.append(f"step {len(self.ran)}: {text}")

    def replace(self, ended, longest):
        self.arrive(*(1 + int(longest * (0.618 * (len(self.left) + n) % 1)) for n in range(1, ended + 1)))   # they end one by one

    def decode(self, steps, requests, longest=2000):
        """Every request that ends is replaced a step later."""
        self.running, self.paused = self.running[:requests], self.paused[:max(0, requests - len(self.running))]
        self.waiting = self.waiting[:max(0, requests - len(self.running) - len(self.paused))]
        self.replace(requests - self.present(), longest)
        for _ in range(steps):
            missing = requests - self.present()
            self.step()
            self.replace(missing, longest)

    def decode_until_the_limit_moves(self, requests, longest):
        start = len(self.limits)
        while len({*self.limits[start:]}) < 2 and len(self.limits) < start + 400:
            self.decode(1, requests, longest)


class Engine(Machine):
    """A machine whose requests hold the tokens of their prompt and answer in the pool, with the scheduler's rules for that."""

    def __init__(self, *args):
        super().__init__(*args)
        self.size, self.prompt, self.leaving, self.short, self.late = [], [], {}, False, None
        self.floor, self.pauses, self.shorts, self.load = self.model.pool // 20, [], [], 0

    def arrive(self, *requests):            # tokens of the prompt, tokens of the answer
        super().arrive(*(answer for _, answer in requests))
        self.size += [prompt for prompt, _ in requests]
        self.prompt += [prompt for prompt, _ in requests]

    def replace(self, ended, longest):
        """The clients of the last load send short prompts, the same ones on every machine."""
        parts = [0.618 * (len(self.left) - self.load + n) % 1 for n in range(1, ended + 1)]
        self.arrive(*((1 + int(self.model.pool * (0.005 + 0.025 * part)), 10 + int(longest * part)) for part in parts))

    def used(self):
        return sum(self.size[r] for r in self.running)

    def fit(self):
        needs = accumulate(self.size[r] + GROWTH for r in sorted([*self.running, *self.paused, *self.waiting]))
        now, last = sum(need <= self.model.pool - self.floor for need in needs), -ROUND[self.strategy]
        return min(now, _most([k for k, short in zip(self.ran[last:], self.shorts[last:]) if short] or [now]))

    def place(self, r):
        """Whether the request fits; the first always may."""
        room = self.model.pool - self.floor - self.used() - GROWTH * (len(self.running) + 1)
        self.short = bool(self.running) and self.size[r] > room
        if not self.short:
            (self.paused if r in self.paused else self.waiting).remove(r)
            self.running = sorted([*self.running, r])
        return not self.short

    def pause(self, r):
        self.running.remove(r)
        self.paused = sorted([*self.paused, r])
        self.leaving[r] = PAUSE

    def step(self):
        there = self.present()
        self.leaving = {r: n - 1 for r, n in self.leaving.items() if n > 1}
        queue = Queue([(r, r) for r in self.running], len(self.waiting), [(r, r, r not in self.leaving) for r in self.paused], [],
                      self.short)
        ledger = Ledger(self.model.pool, self.used() + sum(self.size[r] for r in self.leaving), self.floor, 1.0)
        decision = self.control.decide(queue, lambda: ledger if self.model.expert_ms else Ledger(0, 0, 0, 1.0))
        if self.late:                       # a step is reported after the decision for the next one
            self.control.on_step(self.late)
            self.late = None
        for r in decision.pause:
            self.pause(r)
        resumed = self.paused if decision.resume is None else decision.resume
        if not self.leaving:                # else nothing is attempted
            all(self.place(r) for r in [*resumed, *self.waiting[:decision.admit_new]])
        while len(self.running) > 1 and self.used() + len(self.running) > self.model.pool - self.floor:
            self.pause(self.running[-1])
        self.pauses += [len(self.ran)] * bool(decision.pause)
        if len(self.pauses) > 2 and self.pauses[-1] - self.pauses[-3] < ROUND[self.strategy]:
            self.fault("requests were paused by three decisions of one round")
        prompts = [r for r in self.running if self.prompt[r] > 0]
        if prompts:
            self.prompt[prompts[0]] -= CHUNK
        elif self.running:
            self.watch(there, {*decision.pause}, look=decision.pause)
            for r in self.running:
                self.size[r] += 1
            self.shorts.append(self.short)
            self.late = self.model.step(len(self.running), self.model.pool - self.used())
            self.run(self.late)


def _most(numbers):
    return Counter(numbers).most_common(1)[0][0]


def _aimd_at_rest(machine, requests, longest):
    """What is wrong where aimd stays: it tries half as many, one more and one fewer, each within 792 steps."""
    limit = None
    for _ in range(2 * len(machine.sizes)):
        machine.decode(4 * 792, requests, longest)
        compared = machine.compared_at and machine.compared_at > len(machine.ran) - 1500
        moved, limit = limit, machine.home if compared else _most(machine.limits[-1500:])
        if limit < requests:                # some wait
            near = machine.sizes[max(0, machine.sizes.index(limit) - 1):][:3]
            better = [k for k in near if k <= requests and machine.rate(k) > 1.02 * machine.rate(limit)]
        else:                               # a new search is due only after a clear change
            due = not machine.searched or changed(requests, machine.searched)
            better = [k for k in machine.sizes if k == requests // 2 and due and machine.rate(k) > 1.15 * machine.rate(requests)]
        if better and moved == limit:
            return f"it stays at the limit {limit}, though {better} are faster"
        if limit < requests and not compared or requests >= 5 and not machine.history:
            return f"no comparison at the limit {limit}"
        if not better:
            return "requests are held back though all fit" if limit > requests and any(machine.held[1400 - 4 * 792:]) else None
    return "it never stays"


def _learner_at_rest(machine, requests, longest):
    """What is wrong where the learner stays within 60 rounds, of which one in five tries a neighbour."""
    best, share = max((k for k in machine.sizes if k <= requests), key=machine.rate), 0
    for _ in range(12):
        rounds, before = machine.report["rounds"], share
        machine.decode(5 * 136, requests, longest)
        share = machine.rate(_most(machine.ran[-5 * 136:])) / machine.rate(best)
        if requests >= 5 and machine.report["rounds"] == rounds:
            return "no round in 680 steps"
        if before and (min(before, share) >= 0.93 or requests < 5):         # with fewer than 5 it need not measure
            break
    if requests >= 5 and share < 0.93:
        return f"it ends with {share:.0%} of the speed of {best}"
    if best == requests and sum(machine.held[-1360:]) > 0.3 * 1360 and machine.speed(-1360) < 0.98 * machine.rate(best):
        return "requests are held back though all at once are fastest"
    never = {*machine.report["samples"]} - {str(k) for k in machine.ran}
    return f"it books {never}, which never ran" if never else None


def _random_model(rng, strategy, cap):
    base, each = rng.uniform(4, 20), rng.uniform(0, 1)
    if rng.random() < 0.4:
        bend, more = rng.choice((rng.randint(2, cap), 99)), rng.uniform(0.3, 3) if strategy == "aimd" else 0
        return _model(lambda k: base + each * k + more * max(0, k - bend), experts=strategy == "aimd")
    pool = rng.uniform(0.25, 0.9) * EXPERTS
    return _expert_model(rng.uniform(0.3, 3), rng.uniform(0.3, 0.9), rng.uniform(0.02, 0.1), pool,
                         rng.uniform(0.1, 0.9) * pool / cap, base, each / 2)


AT_REST = {"aimd": _aimd_at_rest, "learn": _learner_at_rest}


@pytest.mark.parametrize("part", range(PARTS))
@pytest.mark.parametrize("strategy", ["aimd", "learn"])
def test_random_loads(strategy, part):
    """The number of requests changes one to five times, often some steps after the limit moved, and then stays."""
    wrong = []
    for seed in range(part, RANDOM_LOADS, PARTS):
        rng = random.Random(seed)
        cap, longest = rng.choice((8, 16, 32, 40, 48, 64, 64)), rng.choice((200, 2000, 10**9))
        machine = Machine(strategy, _random_model(rng, strategy, cap), cap, rng.choice((16, 32, 32, 64)))
        first = requests = rng.choice((rng.randint(2, 60), rng.randint(30, 60)))
        load = []
        for _ in range(rng.randint(1, 5)):
            for _ in range(rng.choice((0, 0, 1, 1, 2, 5))):
                machine.decode_until_the_limit_moves(requests, longest)
            machine.decode(rng.choice((1, rng.randint(1, 140), rng.randint(1, 800))), requests, longest)
            load.append((requests, len(machine.ran)))
            near_limit = [machine.limits[-1] + rng.choice((-3, -2, -1, 1, 2, 4, 6))] * 3
            requests = max(2, rng.choice((rng.randint(2, 60), rng.randint(30, 60), rng.randint(2, 6),
                                          min(requests, cap) // 2 - 1, first, *near_limit)))
        fault = machine.faults[:1] or AT_REST[strategy](machine, requests, longest) or machine.faults[:1]
        if fault:
            wrong.append(f"seed {seed}: at most {cap} run, (requests, until step) {load}, then {requests}, "
                         f"answers up to {longest}: {fault}")
    assert len(wrong) == 0, "\n".join(wrong)


@pytest.mark.parametrize("strategy, ms, cap, load, last", [
    ("aimd", lambda k: 10 + k + 2 * max(k - 40, 0), 40, [(36, 36, 1), (34, None, 270)], 40),      # two end while 36 are tried
    ("aimd", lambda k: 10, 16, [(16, 15, 1), (16, 16, 1)], 13),                 # three end after 15 were tried instead of 16
    ("learn", lambda k: 4 + k, 8, [(8, None, 16), (2, None, 100)], 8),          # fewer for most of a round
], ids=["during a try", "after a try", "in the first round"])
def test_requests_that_end_in_a_round(strategy, ms, cap, load, last):
    machine = Machine(strategy, _model(ms, experts=strategy == "aimd"), cap, start=32)
    for requests, limit, steps in load:
        while limit and machine.limits[-1:] != [limit]:
            machine.decode(1, requests, 10**9)
        machine.decode(steps, requests, 10**9)
    at_rest = AT_REST[strategy](machine, last, 10**9)
    assert not machine.faults and not at_rest, machine.faults or at_rest


def _trace(machine, clients, longest):
    """What a last load of short prompts shows of the loads before it, against the same load on a fresh machine."""
    fresh, model = Engine(machine.strategy, machine.model, machine.cap, machine.start), machine.model
    machine.waiting, machine.paused, machine.leaving, machine.load = [], [], {}, len(machine.left)
    start = len(machine.ran)
    for each, end in (machine, start + 6000), (fresh, 6000):
        while len(each.ran) < end:
            each.decode(50, clients, longest)
    first, last = (machine.speed(start + a, start + b) / fresh.speed(a, b) for a, b in ((0, 4000), (4000, 6000)))
    # Two fresh machines with other answers miss these limits against each other in 1.3% (aimd) and 0.3% (learn) of the cases.
    if first < 0.7 or last < 0.9:
        return f"it has {first:.0%}, then {last:.0%} of the speed of a fresh machine, at the limit {machine.limits[-1]}"
    fit = clients <= machine.cap and clients * (0.03 * model.pool + longest + 11 + GROWTH) < model.pool - machine.floor
    if fit and not model.request and clients == max(range(1, clients + 1), key=machine.rate):       # and more are always faster
        share = machine.speed(start + 4000) / machine.rate(clients)
        if share < 0.9:
            return f"it has {share:.0%} of the speed of all {clients} at once"
    return (machine.faults + fresh.faults)[:1]


@pytest.mark.parametrize("part", range(PARTS))
@pytest.mark.parametrize("strategy", ["aimd", "learn"])
def test_a_shortage_of_memory_leaves_no_trace(strategy, part):
    """One to three loads, often of prompts of which the pool holds few, and then many short prompts."""
    wrong = []
    for seed in range(part, HISTORIES, PARTS):
        rng = random.Random(seed)
        cap, clients, longest = rng.choice((8, 16, 32, 40, 64)), rng.randint(4, 40), rng.choice((40, 200, 400))
        model, loads = _random_model(rng, strategy, cap), []
        model.pool = pool = round(model.pool or rng.uniform(0.25, 0.9) * EXPERTS)
        machine = Engine(strategy, model, cap, rng.choice((16, 32, 64)))
        for _ in range(rng.randint(1, 3)):
            share = rng.choice((0.03, *[rng.uniform(0.15, 0.85)] * 2))
            prompts = [int(pool * share * rng.uniform(0.8, 1)) for _ in range(rng.randint(1, 12))]
            answer = rng.choice((100, 300, 700))
            machine.arrive(*((prompt, min(rng.randint(answer // 5, answer), int(0.93 * pool) - prompt)) for prompt in prompts))
            end = len(machine.ran) + rng.choice((rng.randint(1, 600), rng.randint(1, 600), 10**9))
            while machine.present() and len(machine.ran) < end:
                machine.step()
            loads.append((prompts, len(machine.ran)))
        if fault := _trace(machine, clients, longest):
            wrong.append(f"seed {seed}: at most {cap} run, pool {pool}, (prompts, until step) {loads}, then {clients}, "
                         f"answers up to {longest}: {fault}")
    assert len(wrong) == 0, "\n".join(wrong)


@pytest.mark.parametrize("strategy", ["aimd", "learn"])
def test_a_request_that_fills_the_pool_leaves_no_trace(strategy):
    model = _model(lambda k: 4 + k / 2, experts=strategy == "aimd")
    model.pool = 3000
    machine = Engine(strategy, model, 8)
    machine.arrive((2600, 170), *[(900, 700)] * 7)
    while len(machine.ran) < 400:
        machine.step()
    assert not (fault := _trace(machine, 8, 100)), fault


@pytest.mark.parametrize("strategy", ["aimd", "learn"])
def test_requests_that_waited_for_memory_run_together(strategy):
    """Eight end with a round, and the next eight fit only then. The scheduler still says that memory is short."""
    model = _model(lambda k: 4 + k / 2, experts=strategy == "aimd")
    model.pool = 17250
    machine = Engine(strategy, model, 32, 32)
    end = ROUND[strategy] + 1
    machine.arrive(*[(1790, end)] * 8, *[(1790, 250)] * 8)
    while machine.present():
        machine.step()
    assert machine.ran[end] == 8 and min(machine.ran) >= 4, Counter(machine.ran)        # a try of half as many is allowed


@pytest.mark.parametrize("strategy, steps", [("aimd", 1500), ("learn", 400)])
def test_a_verdict_does_not_depend_on_the_next_arrival(strategy, steps, monkeypatch):
    """One more request comes just before the decision that ends a round, instead of after it."""
    monkeypatch.setitem(LOOK, strategy, 1)

    def play(until, model, fall, requests, fewer):
        machine = Machine(strategy, model, 32)
        machine.decode(min(until, fall), requests, 10**9)
        machine.decode(max(0, until - fall), fewer, 10**9)
        return machine

    def verdict(machine):
        return str(machine.history[-1:] if strategy == "aimd" else [machine.report[key] for key in ("last_round", "samples")])

    for seed in range(16):
        rng = random.Random(seed)
        fewer, requests = sorted((rng.randint(2, 40), rng.randint(2, rng.choice((4, 40)))))
        load = _random_model(rng, strategy, 32), rng.randint(1, 1000), requests, fewer
        machine, verdicts = play(load[1], *load), {}
        for step in range(load[1], load[1] + steps):
            machine.decode(1, fewer, 10**9)
            verdicts.setdefault(verdict(machine), step)
        for expected, step in list(verdicts.items())[1:3]:
            machine = play(step, *load)
            machine.arrive(10**9)
            machine.step()
            assert verdict(machine) == expected, f"seed {seed}, step {step}"


@pytest.mark.parametrize("model", [(1, 0.6, 0.05, 3000, 40, 8), (0.6, 0.5, 0.05, 3500, 50, 12), (1, 0.6, 0.05, 4500, 60, 15)])
def test_learner_finds_a_good_size_quickly(model):
    machine = Machine("learn", _expert_model(*model), cap=64)       # all 32 at once give less than 80% of the best speed
    machine.decode(2000, 32)
    assert machine.speed(-1000) > 0.9 * max(machine.rate(k) for k in range(1, 33))


@pytest.mark.parametrize("strategy", ["aimd", "learn"])
def test_a_search_starts_only_after_a_clear_change(strategy):
    """All at once are always fastest. A third more or a quarter fewer than at the last search are a clear change."""
    machine = Machine(strategy, _model(lambda k: 4 + k, experts=strategy == "aimd"))
    for requests, tries in ((12, [1]), (12, [0]), (14, [0]), (5, [0, 1]), (20, [1]), (14, [1])):     # none is due with 5
        compared = len(machine.history)
        machine.decode(1500, requests)
        held, compared = sum(machine.held[-1500:]), len(machine.history) - compared
        assert held <= (550 * tries[-1] if strategy == "aimd" else 375), f"{held} of 1500 steps with {requests} requests"
        assert strategy == "learn" or compared in tries, f"{compared} tries with {requests} requests"


def test_aimd_climbs_quickly_with_a_backlog():
    machine = Machine("aimd", _model(lambda k: 20 + 3 * k, experts=True), cap=15, start=3)
    machine.decode(25 * 264, 16)
    assert machine.report["origin"] == 15
    assert not machine.faults


def test_learner_stays_active_while_requests_end_one_after_another():
    machine = Machine("learn", _expert_model(0.6, 0.5, 0.08, 1500, 30, 1), cap=16)
    machine.arrive(41, 73, 105, *[139] * 6, 176, 208, 240, 300)
    for _ in range(300):
        machine.step()
    assert not machine.faults


def test_overlapping_steps_do_not_count_time_twice(monkeypatch):
    event = SimpleNamespace(record=lambda *_: None, synchronize=lambda: None, query=lambda: True, elapsed_time=lambda _: 1.0)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: event)
    windows = WindowStats(SimpleNamespace(stream=None, moe_offload_cache=None))

    def commit(window):
        return step_view(window, windows.commit(window, 0, 4)).wall_ms / 1000

    start, window, total = time.monotonic(), windows.begin(4), 0
    for _ in range(5):                      # the next step begins long before this one is committed
        time.sleep(0.002)
        following = windows.begin(4)
        time.sleep(0.018)
        total, window = total + commit(window), following
    passed = time.monotonic() - start
    assert 0.8 * passed < total <= passed + 0.001
    commit(window)
    time.sleep(0.02)                        # this pause belongs to no step
    start, window = time.monotonic(), windows.begin(4)
    time.sleep(0.02)
    assert commit(window) == pytest.approx(time.monotonic() - start, rel=0.1)
