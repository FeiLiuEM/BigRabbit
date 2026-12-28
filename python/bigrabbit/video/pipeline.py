"""Per-request video stages with optional worker-owned transformer storage."""

import gc
import logging
import time
from functools import wraps

import torch
from accelerate import init_empty_weights

from .checkpoint import Checkpoint
from .execution import ForwardRunner
from .inputs import check_schedule, load_reference
from .preview import PreviewPool, PreviewRun
from .weights import (
    STREAMED_WEIGHTS,
    VAE_WEIGHTS,
    bind_slots,
    check_weights,
    load,
    require_file,
)


class _StopSampling(BaseException):
    """Local loop exit. Diffusers reports Exception subclasses as block failures."""


class VideoPipeline:
    control = None
    restored = None
    snapshot = None
    preview_pool = None
    preview_run = None
    vae_dtype = torch.float32
    modalities = ("video",)
    defaults: tuple[int, int, int, int]

    @staticmethod
    def validate_files(root):
        check_weights(root / "transformer", STREAMED_WEIGHTS)
        require_file(root / "scheduler" / "scheduler_config.json")
        check_weights(root / "vae", VAE_WEIGHTS)

    def __init__(self, request, worker):
        self.request, self.worker = request, worker
        self.active = None
        self.cache = None
        self.runner = None
        self.scheduler_events = []
        w, h, f, self.fps = self.defaults
        self.width, self.height, self.frames = request.width or w, request.height or h, request.frames or f
        self.metrics = dict(width=self.width, height=self.height, frames=self.frames, fps=self.fps,
                            execution=request.execution, compile_dit=request.compile_dit,
                            compile_mode=request.compile_mode if request.compile_dit else None, forwards=0)

        if request.vae_dtype:
            self.vae_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[request.vae_dtype]
        self.metrics.update(vae_dtype=str(self.vae_dtype).split(".")[-1], output_format=request.output.suffix[1:],
                            matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32)
        self.schedules = {}
        if request.validate_schedule:
            count = request.steps + self.sigma_offset
            self.schedules = load_reference(
                request.validate_schedule, {k: (count,) for k in self.modalities},
                metrics=self.metrics, digest_key="schedule_sha256",
            )

    def transformer(self, cls, layers, *, recapture_after_first=False):
        start = time.perf_counter()
        hit = self.cache is not None and self.cache.transformer is not None
        if hit:
            dit, stream = self.cache.transformer
            if self.request.execution == "streamed-disk":
                bind_slots(dit, stream, parked=False)
        else:
            folder = self.request.model / "transformer"
            config = cls.load_config(folder, local_files_only=True)
            with init_empty_weights(include_buffers=False):
                dit = cls.from_config(config)
            dit.rope.to(self.worker.device)
            stream = load(dit, layers, folder, self.worker.device, mode=self.request.execution,
                          compile_blocks=self.request.compile_dit, compile_mode=self.request.compile_mode)
            if self.cache is not None:
                self.cache.transformer = dit, stream
        self.active = dit
        self.metrics.update(dit_cache_hit=hit, dit_load_s=time.perf_counter() - start,
                            pinned_bytes=stream.host_bytes if stream else 0,
                            slot_bytes=stream.device_bytes if stream else 0)

        if stream and self.request.execution == "streamed-cyclic" and not stream.cyclic:
            self.metrics.update(execution="streamed-eager", fallback="odd layer count")
        self.runner = ForwardRunner(dit, stream, self.metrics, recapture_after_first=recapture_after_first and not self.restored,
                                    cache=self.cache.graphs if self.cache is not None else None)
        return dit

    def scheduler(self, scheduler, name="video"):
        if self.schedules:
            check_schedule(scheduler, self.schedules[name], name, self.metrics)
        if self.request.metrics is not None or self.cache is not None:
            self.time_scheduler(scheduler)
        if name == "video" and self.request.preview:
            self.start_preview(scheduler, self.request.preview)
        return scheduler

    def time_scheduler(self, scheduler):
        step = scheduler.step

        @wraps(step)
        def timed_step(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = step(*args, **kwargs)
            end.record()
            self.scheduler_events.append((start, end))
            return result

        scheduler.step = timed_step

    def start_preview(self, scheduler, config):
        owner = self.cache or self
        if owner.preview_pool is None:
            try:
                owner.preview_pool = PreviewPool(config, self.worker.device, self.load_preview_decoder)
            except ValueError as exc:
                logging.getLogger(__name__).warning("Disabling preview: %s", exc, exc_info=True)
                self.metrics["preview"] = {"error": str(exc)}
                return
        if owner.preview_pool.key != (config.decoder, config.buffer_mib):
            raise ValueError("preview decoder and buffer size are fixed for a video session")
        run = self.preview_run = PreviewRun(owner.preview_pool, config, self.preview_unpack(),
                                            self.fps, self.preview_trim_interval, self.metrics)
        if self.control:
            run.step = self.control.submitted
        observe = self.preview_observer(scheduler, run)
        step = scheduler.step

        @wraps(step)
        def preview_step(model_output, timestep, sample, *args, **kwargs):
            result = step(model_output, timestep, sample, *args, **kwargs)
            observe(model_output, timestep, sample)
            return result

        scheduler.step = preview_step

    def finish_preview(self):
        try:
            if self.preview_run:
                self.preview_run.finish()
        finally:
            if self.preview_pool:
                self.preview_pool.close()

    def write(self, frames, **kwargs):
        if self.request.output.suffix == ".webm":
            from .webm import encode_webm as encode_video
        else:
            from diffusers.utils import encode_video

        start = time.perf_counter()
        encode_video(frames, self.fps, str(self.request.output), **kwargs)
        self.metrics["write_s"] = time.perf_counter() - start

    def conditioning(self):
        if self.control and self.control.checkpoint:
            self.restored = self.control.checkpoint.restore(self.worker.device)
            self.control.checkpoint = None
            return self.restored.pop("prompt")
        return self.stage("encode", self.encode)

    def after_update(self, *state):
        self.control.submitted += 1
        if self.control.cancel.is_set():
            raise _StopSampling
        k = self.control.submitted
        if k < self.request.steps + self.sigma_offset - 1 and (
            self.control.stop_after == k or self.control.pause.is_set()
        ):
            # Hold the live tensors until stage() drains their producers.
            self.snapshot = self.checkpoint_state(*state)
            raise _StopSampling

    def stage(self, name, fn, *args):
        if self.control:
            self.control.stage = name
            if self.control.cancel.is_set():
                return None
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            try:
                out = fn(*args)
            except _StopSampling:
                out = None
            # Disk reads join at the last layer. Drain CUDA before unbinding slots.
            self.worker.drain()
            if self.snapshot is not None:
                if not self.control.cancel.is_set():
                    self.control.checkpoint = Checkpoint.capture(
                        self.control.submitted, self.snapshot, self.control.limit)
                self.snapshot = None
            if name == "denoise":
                self.restored = None
        except Exception as exc:
            self.metrics["failed_stage"] = name
            exc.add_note(f"{type(self).__name__} {name} stage failed")
            raise
        finally:
            self.metrics[name] = dict(seconds=time.perf_counter() - start,
                                      allocated_bytes=torch.cuda.max_memory_allocated(),
                                      reserved_bytes=torch.cuda.max_memory_reserved())
        self.shutdown()
        # Diffusers hooks may retain a reference to their own model.
        gc.collect()
        return out

    def shutdown(self):
        if self.runner:
            self.runner.close()
            if self.cache is not None and self.request.execution == "streamed-disk":
                bind_slots(self.runner.model, self.runner.stream, parked=True)
            self.metrics["scheduler_ms"] = sum(a.elapsed_time(b) for a, b in self.scheduler_events)
            self.runner = None
        self.active = None
