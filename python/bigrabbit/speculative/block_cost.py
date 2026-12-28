"""Choose each round's whole DFlash block on the host from measured whole-round costs.

A round costs what the engine stream spends from admission through queued output, timed by
events read only after the scheduler's own output synchronization. Its yield is one token per
request plus the drafts the target accepts. Observations decay by how many decode rounds ago
they were made.
"""
from __future__ import annotations

import time
from collections import Counter

import torch

_HALF_LIFE = 8          # decode rounds over which an old observation loses half its weight
_USUAL_KEEP = 0.995     # weight the usual acceptance keeps at each update
_STALL = 1.5            # times its known price that one round may count for
_PROBE_SHARE = 0.03     # of measured round time saved up for probes
_PROBE_GAP = 16         # rounds between probes
_SWITCH = 0.05          # predicted gain to enter or change a draft length
_KEEP = 0.02            # predicted gain over AR a draft length must keep
_DECISION_BUCKET_US = 5


class BlockController:
    """Per-round choice among AR and the legal 2/4/8/15 blocks, each clipped per request."""

    def __init__(self, engine, *, warmup=False):
        self.engine = engine
        self.limit = engine.config.speculative_num_steps
        self.nominals = [0, *sorted({min(n, self.limit) for n in (2, 4, 8, 15)})]
        self.stats = dict.fromkeys((
            "warmup_rounds", "init_rounds", "probe_rounds", "selected_rounds", "switches",
            "clipped_requests", "samples", "compared_rounds", "compared_candidates",
            "decisions", "round_ms", "proposal_ms", "verify_ms",
            "warmup_ms", "init_ms", "probe_ms", "decision_us"), 0)
        self.decision_hist = [0] * 21
        self.executed = dict.fromkeys(self.nominals, 0)
        self.costs = {n: {} for n in self.nominals}   # nominal length -> batch size -> round ms
        self.accepts = {}         # (greedy, draft position) -> accepted once the ones before are
        self.usual = {}           # greedy -> first drafts accepted and tried, over about 100 rounds
        self.round = 0
        # Adjacent draft rounds exercise cursor kernels that the first draft does not use.
        self.warmup = list(self.nominals) if warmup else []
        self.init = list(self.nominals)
        self.next_init = 0
        self.current = 0          # the nominal length in use
        self.weak = 0             # consecutive rounds the current draft barely beats AR
        self.credit = 0.0
        self.since_probe = 0
        self.probe_at = 0
        self.waiting = None

    # ------------------------------------------------------------------ round
    def mark(self, window):
        if window.block_plan is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record(self.engine.stream)
            window.block_marks.append(event)

    def plan(self, batch, caps, *, window, reserve=None):
        started = time.perf_counter()
        self.round += 1
        greedy = [req.sampling_params.is_greedy for req in batch.reqs]
        # Nominal lengths clipped to the same per-request lengths are one option.
        clipped = {n: tuple(min(n, cap) for cap in caps) for n in self.nominals}
        options = {}
        for nominal in self.nominals:
            options.setdefault(clipped[nominal], nominal)
        if self.waiting is None:
            kind, nominal = self._decide(
                clipped, options, lambda lengths: self._score(options[lengths], lengths, greedy))
        else:
            kind, nominal = self.waiting
            self.waiting = None
        vector = list(clipped[nominal])
        if not window.in_wave and (
                (nominal == 0 and batch.speculative_anchor_device is not None)
                or (nominal > 0 and batch.has_pending_ar)):
            self.waiting = (kind, nominal)
            self.round -= 1
            return vector
        if reserve is not None:
            reserve_started = time.perf_counter()
            vector = reserve(vector)
            started += time.perf_counter() - reserve_started
        if nominal and not any(vector):
            if kind in ("warmup", "init"):
                # Keep the missing draft pending and space out retries under pressure.
                self.next_init = self.round + _PROBE_GAP
            nominal = 0
        elif kind == "warmup":
            self.warmup.remove(nominal)
        elif kind == "init":
            self.init.remove(nominal)
        self.executed[nominal] += 1
        self.stats[f"{kind}_rounds"] += 1
        self.stats["clipped_requests"] += sum(length < nominal for length in vector)
        window.block_plan = (kind, nominal, list(zip(vector, greedy)))
        spent = (time.perf_counter() - started) * 1e6
        self.stats["decision_us"] += spent
        self.stats["decisions"] += 1
        self.decision_hist[min(int(spent // _DECISION_BUCKET_US), 20)] += 1
        return vector

    def observe(self, window, accepted):
        """``accepted[i]``: drafts of request i the target accepted, None when unknown."""
        if window.block_plan is None:
            return
        kind, nominal, drafts = window.block_plan
        # A block reaches a position only when every draft before it is accepted, so blocks of
        # any length tell the same about it.
        reached = Counter((greedy, i, i < a) for (n, greedy), a in zip(drafts, accepted, strict=True)
                          if a is not None for i in range(min(a + 1, n)))
        for (greedy, i, kept), count in reached.items():
            self._update(self.accepts, (greedy, i), kept * count, count)
            if i == 0:
                usual, tried = self.usual.get(greedy, (0.0, 0.0))
                self.usual[greedy] = (_USUAL_KEEP * usual + kept * count, _USUAL_KEEP * tried + count)

        total = window.begin.elapsed_time(window.end)
        proposal, verify = (0.0, 0.0)
        if window.block_marks:
            first, drafted, verified = window.block_marks
            proposal, verify = first.elapsed_time(drafted), drafted.elapsed_time(verified)
        self.stats["samples"] += 1
        self.stats["round_ms"] += total
        self.stats["proposal_ms"] += proposal
        self.stats["verify_ms"] += verify
        if kind in ("warmup", "init", "probe"):
            self.stats[f"{kind}_ms"] += total
        if kind == "warmup":
            return

        known = self.costs[nominal].get(len(drafts))
        price = min(total, _STALL * known[0] / known[1]) if known else total
        self._update(self.costs[nominal], len(drafts), price, 1)
        if kind == "probe":
            self.credit -= price
        elif kind != "init":
            self.credit += _PROBE_SHARE * price

    # ------------------------------------------------------------------ estimates
    def _update(self, table, key, value, weight):
        """Fold one round's sum and weight into ``key``'s decayed record."""
        total, seen, at = table.get(key, (0.0, 0.0, self.round))
        decay = 2.0 ** (-(self.round - at) / _HALF_LIFE)
        table[key] = (decay * total + value, decay * seen + weight, self.round)

    def _score(self, nominal, lengths, greedy):
        """(round price, price per produced token), or None before the length's first round."""
        prices = self.costs[nominal]
        if not prices:
            return None
        # The nearest batch size stands in for one not yet run at this length.
        total, seen, _ = prices[min(prices, key=lambda size: abs(size - len(lengths)))]
        produced = len(lengths)
        for (n, is_greedy), count in Counter(zip(lengths, greedy)).items():
            usual, tried = self.usual.get(is_greedy, (1.0, 1.0))
            rate, chance = usual / tried, 1.0
            for i in range(n):
                kept, reached, at = self.accepts.get((is_greedy, i), (0.0, 0.0, 0))
                # Few or old rounds reached this position: lean on the one before it, and for the
                # first draft on its usual rate.
                fresh = 2.0 ** (-(self.round - at) / _HALF_LIFE)
                rate = (fresh * kept + rate) / (fresh * reached + 1)
                chance *= rate
                produced += count * chance
        return total / seen, total / seen / produced

    def _decide(self, vectors, options, evaluate):
        """(kind, nominal length to run) for this round."""
        if self.init and self.round >= self.next_init:
            for kind, pending in (("warmup", self.warmup), ("init", self.init)):
                for nominal in pending:
                    if options[vectors[nominal]] == nominal:
                        return kind, nominal
        scores = {nominal: evaluate(vector) for vector, nominal in options.items()}
        known = {n: score for n, score in scores.items() if score is not None}
        if len(known) > 1:
            self.stats["compared_rounds"] += 1
            self.stats["compared_candidates"] += len(known)
        current = options[vectors[self.current]]
        probe = self._probe(known, current)
        if probe is not None:
            return "probe", probe
        choice = self._choose(known, current)
        if choice != current:
            self.stats["switches"] += 1
            self.current = choice
        return "selected", choice

    def _probe(self, known, current):
        self.since_probe += 1
        others = [n for n in known if n != current]
        if not others:
            return None
        self.credit = min(self.credit, 2 * max(price for price, _ in known.values()))
        if self.since_probe < _PROBE_GAP:
            return None
        # Wait for the next candidate in turn: cheaper ones must not spend its budget first.
        nominal = others[self.probe_at % len(others)]
        if self.credit < known[nominal][0]:
            return None
        self.probe_at += 1
        self.since_probe = 0
        return nominal

    def _choose(self, known, current):
        if current not in known:
            return current  # keep running it to price this new shape
        best = min(known, key=lambda n: known[n][1])
        ar = known.get(0)
        if current and ar is not None:
            gain = (ar[1] - known[current][1]) / ar[1]
            self.weak = self.weak + 1 if gain < _KEEP else 0
            if self.weak >= 2:
                self.weak = 0
                return 0
        if best != current and known[best][1] < (1 - _SWITCH) * known[current][1]:
            self.weak = 0
            return best
        return current

    def snapshot(self):
        return {
            "dflash_control": "adaptive",
            **{f"dflash_{k}": v for k, v in self.stats.items()},
            "dflash_executed_nominal": {str(n): c for n, c in self.executed.items()},
            "dflash_decision_us_histogram": dict(bucket_us=_DECISION_BUCKET_US,
                                                 counts=list(self.decision_hist)),
            "dflash_timing_scope": (
                "round_ms: engine stream from admission through queued output, including host "
                "gaps; proposal_ms: draft forward, probabilities, sampling and candidate writes; "
                "verify_ms: verification preparation and target forward; round_ms contains both"),
        }
