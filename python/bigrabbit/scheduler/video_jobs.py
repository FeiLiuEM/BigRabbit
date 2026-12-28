"""Event-loop owned video queue. Only the selected job enters the GPU executor."""

import asyncio
import logging
import secrets
import time
from dataclasses import dataclass, field
from threading import Event

CHECKPOINT_LIMIT = 128 << 20
TERMINAL = {"completed", "failed", "cancelled"}


class JobConflict(Exception):
    """The current job state does not allow the requested action."""


@dataclass(frozen=True)
class VideoResult:
    data: bytes
    format: str
    metrics_json: str


@dataclass
class Control:
    """One dispatch. The GPU thread publishes progress and reads cancellation."""

    cancel: Event = field(default_factory=Event)
    pause: Event = field(default_factory=Event)
    stop_after: int | None = None
    checkpoint: object = None
    limit: int = CHECKPOINT_LIMIT
    stage: str = "queued"
    submitted: int = 0


@dataclass(eq=False)
class Job:
    params: dict
    priority: int
    public: bool
    id: str = field(default_factory=lambda: secrets.token_hex(16))
    status: str = "queued"
    control: Control = field(default_factory=Control)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    output: VideoResult | None = None
    total: int = 0
    candidate: dict | None = None
    can_pause: bool = True
    resumed: bool = False
    expiry: asyncio.TimerHandle | None = None
    finished: float = 0

    @classmethod
    def prepare(cls, model, params, *, priority, public, stop_after, candidate):
        w, h, f, _ = model.defaults
        shape = params["width"] or w, params["height"] or h, params["frames"] or f
        model.validate_shape(*shape)
        total = params["steps"] + getattr(model, "sigma_offset", 1) - 1
        bound = getattr(model, "checkpoint_bound", None)
        can_pause = bound is None or bound(*shape, params["prompt"]) <= CHECKPOINT_LIMIT
        if stop_after and not can_pause:
            raise ValueError("Checkpoint would exceed 128 MiB")
        if stop_after and stop_after >= total:
            raise ValueError("stop_after must precede the final update")
        return cls(params, priority, public, control=Control(stop_after=stop_after),
                   total=total, can_pause=can_pause, candidate=candidate)

    def info(self):
        checkpoint = self.control.checkpoint if self.status == "paused" else None
        return dict(id=self.id, candidate=self.candidate, checkpoint_bytes=checkpoint.size if checkpoint else 0,
                    paused_at=checkpoint.step if checkpoint else None, status=self.status, priority=self.priority,
                    stage=self.control.stage, submitted_updates=self.control.submitted, total_updates=self.total)


class VideoJobs:
    def __init__(self, pool, render, capacity, *, ttl=1800, max_results=32, max_bytes=512 << 20):
        self.pool, self.render, self.capacity = pool, render, capacity
        self.ttl, self.max_results, self.max_bytes = ttl, max_results, max_bytes
        self._jobs = {}
        self.queue = []
        self.active = None
        self.task = None
        self.timer = None

    @property
    def pending(self):
        return len(self.queue) + int(self.active is not None)

    def __iter__(self):
        return iter(self._jobs.values())

    def get(self, job_id):
        return self._jobs.get(job_id)

    def _can_reserve(self, count=1):
        reserved = sum(1 for j in self if not j.done.is_set() and (
            j.control.stop_after or j.control.pause.is_set() or j.control.checkpoint is not None))
        return reserved + count <= 8

    def _require_capacity(self, count):
        if self.pending + count > self.capacity:
            raise OverflowError("Video queue full")

    def submit(self, jobs: list[Job]):
        # A rejected batch must never enter the terminal history, even briefly.
        self._require_capacity(len(jobs))
        count = sum(job.control.stop_after is not None for job in jobs)
        if count and not self._can_reserve(count):
            raise OverflowError("Checkpoint capacity reached")
        for job in jobs:
            if job.public:
                self._jobs[job.id] = job
            self._enqueue(job)

    def select(self, group, keep):
        members = [j for j in self if j.candidate and j.candidate["group"] == group]
        if not members:
            raise LookupError("Unknown group")
        if not keep <= {j.id for j in members}:
            raise ValueError("Unknown candidate")
        if any(j.status != "paused" or j.control.submitted != j.candidate["review_step"] for j in members):
            raise JobConflict("Wait for all candidates to reach review or manage jobs individually")
        self._require_capacity(len(keep))
        for job in members:
            if job.id in keep:
                self.resume(job)
            else:
                self.cancel(job)
        return members

    def prioritize(self, job, priority):
        if job.status != "queued":
            raise JobConflict("Only queued jobs can change priority")
        job.priority = priority

    def pause(self, job):
        if job.status in {"pausing", "paused"}:
            return
        if job.status != "running" or job.control.submitted >= job.total:
            raise JobConflict("No remaining updates to pause")
        if not job.can_pause:
            raise JobConflict("Checkpoint would exceed 128 MiB")
        if not job.control.stop_after and not self._can_reserve():
            raise OverflowError("Checkpoint capacity reached")
        job.status = "pausing"
        job.control.pause.set()

    def resume(self, job):
        if job.status in {"queued", "running"} and job.resumed:
            return
        if job.status != "paused":
            raise JobConflict("Job is not paused")
        self._require_capacity(1)
        job.expiry.cancel()
        job.expiry = None
        old = job.control
        target = old.stop_after if old.stop_after and old.stop_after > old.submitted else None
        job.control = Control(submitted=old.submitted, checkpoint=old.checkpoint, stop_after=target)
        job.resumed = True
        job.status = "queued"
        self._enqueue(job)

    def _enqueue(self, job):
        self.queue.append(job)
        if self.task is None:
            self.task = asyncio.create_task(self._dispatch())

    def cancel(self, job):
        if job.status in TERMINAL:
            return
        job.control.cancel.set()
        if job is self.active:
            job.status = "cancelling"
        else:
            if job.status == "queued":
                self.queue.remove(job)
            self._finish(job, "cancelled")

    async def _dispatch(self):
        loop = asyncio.get_running_loop()
        while self.queue:
            job = self.active = max(self.queue, key=lambda j: j.priority)
            self.queue.remove(job)
            job.status = "running"
            try:
                output = await loop.run_in_executor(self.pool, self.render, job.params.copy(),
                                                    job.control if job.public else None)
            except Exception:
                logging.getLogger(__name__).exception("Video generation failed")
                self._finish(job, "failed")
            else:
                if job.control.cancel.is_set():
                    self._finish(job, "cancelled")
                elif job.control.checkpoint is not None:
                    job.status = "paused"
                    job.expiry = loop.call_later(self.ttl, self.cancel, job)
                else:
                    if job.public and len(output.data) > self.max_bytes:
                        self._finish(job, "failed")
                    else:
                        job.output = output
                        self._finish(job, "completed")
                del output
            finally:
                self.active = None
        self.task = None

    def _finish(self, job, status):
        job.status, job.finished = status, time.monotonic()
        if job.expiry:
            job.expiry.cancel()
            job.expiry = None
        job.control.checkpoint = None
        job.params.clear()
        job.done.set()
        if job.public:
            self._expire()

    def _expire(self):
        if self.timer:
            self.timer.cancel()
        now = time.monotonic()
        finished = sorted((j for j in self if j.done.is_set()), key=lambda j: -j.finished)
        size = 0
        self.timer = None
        delay = self.ttl
        for i, job in enumerate(finished):
            if job.output is not None:
                size += len(job.output.data)
            remaining = job.finished + self.ttl - now
            if i >= self.max_results or size > self.max_bytes or remaining <= 0:
                del self._jobs[job.id]
            else:
                delay = min(delay, remaining)
        if any(j.done.is_set() for j in self):
            self.timer = asyncio.get_running_loop().call_later(delay, self._expire)

    async def close(self):
        for job in list(self) + list(self.queue):
            self.cancel(job)
        if self.active:
            self.cancel(self.active)
        if self.task:
            await self.task
        if self.timer:
            self.timer.cancel()
        self._jobs.clear()
