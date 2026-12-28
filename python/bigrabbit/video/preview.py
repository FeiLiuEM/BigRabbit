"""Best-effort clean-latent snapshots. Only the sampler thread submits work."""

import io
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue

import torch

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Preview:
    decoder: Path
    publish: Callable[[int, bytes], None]
    every: int = 1
    buffer_mib: int = 16
    review_step: int | None = None

    def __post_init__(self):
        if self.every < 1 or self.buffer_mib < 1:
            raise ValueError("preview cadence and buffer size must be positive")
        if not self.decoder.is_file():
            raise ValueError(f"preview decoder not found at {self.decoder}")


def encode(decoder, latents, fps, trim_interval):
    import av

    # Bound CPU work for tall, wide and long requests.
    scale = min(1, 56 / max(latents.shape[-2:]), 32 / min(latents.shape[-2:]))
    if scale < 1:
        size = [max(1, round(n * scale)) for n in latents.shape[-2:]]
        latents = torch.nn.functional.interpolate(latents, size=size, mode="area")
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.options = {"preset": "ultrafast", "crf": "20"}
        stream.thread_count = 1
        stream.pix_fmt = "yuv420p"
        index = 0
        for batch in decoder.frames(latents, trim_interval=trim_interval):
            for rgb in batch:
                if not index:
                    stream.height, stream.width = rgb.shape[:2]
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pts = index
                container.mux(stream.encode(frame))
                index += 1
        container.mux(stream.encode())
    if output.tell() > 4 * 1024**2:
        raise ValueError("preview exceeds 4 MiB")
    return output.getvalue()


class PreviewPool:
    """One GPU snapshot, two host slots and one CPU decoder per worker."""

    def __init__(self, config, device, load_decoder):
        self.key = config.decoder, config.buffer_mib
        try:
            self.decoder = load_decoder(config.decoder)
        except Exception as exc:
            raise ValueError("could not load preview decoder for this model") from exc
        self.stage = torch.empty(config.buffer_mib * 1024**2 // 4, device=device, dtype=torch.float32)
        self.free = SimpleQueue()
        for _ in range(2):
            host = torch.empty_like(self.stage, device="cpu", pin_memory=True)
            self.free.put((host, torch.cuda.Event(blocking=True)))
        self.copy = torch.cuda.Stream(device=device)
        self.snapshot = torch.cuda.Event()
        self.done = torch.cuda.Event()
        self.started = False
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="video-preview")

    def close(self):
        self.executor.shutdown()
        self.copy.synchronize()


class PreviewRun:
    def __init__(self, pool, config, unpack, fps, trim_interval, metrics):
        self.pool, self.config, self.unpack = pool, config, unpack
        self.fps, self.trim_interval = fps, trim_interval
        self.step = 0
        self.pending = []
        metrics["preview"] = self.stats = {"submitted": 0, "skipped": 0, "published": 0}

    def submit(self, sample, write):
        self.step += 1
        review = self.config.review_step
        if review is not None and self.step != review:
            return
        if (review is None and self.step % self.config.every) or "error" in self.stats:
            return
        while self.pending and self.pending[0].done():
            self.pending.pop(0).result()
        pool = self.pool
        n = sample.numel()
        if n > pool.stage.numel():
            self.fail("latent exceeds preview buffer")
            return
        try:
            host, ready = pool.free.get(block=review is not None)
        except Empty:
            self.stats["skipped"] += 1
            return

        # Delay only staging reuse. The next DiT forward can overlap D2H.
        if pool.started:
            torch.cuda.current_stream().wait_event(pool.done)
        stage = pool.stage[:n].view_as(sample)
        write(stage)
        pool.snapshot.record()
        with torch.cuda.stream(pool.copy):
            pool.copy.wait_event(pool.snapshot)
            host[:n].copy_(stage.view(-1), non_blocking=True)
            pool.done.record()
            ready.record()
        pool.started = True
        self.stats["submitted"] += 1
        self.pending.append(pool.executor.submit(self.consume, host, ready, sample.shape, self.step))

    def fail(self, reason):
        log.warning("Disabling preview for this request: %s", reason)
        self.stats["error"] = str(reason) if isinstance(reason, str) else type(reason).__name__

    @torch.inference_mode()
    def consume(self, host, ready, shape, step):
        ready.synchronize()  # CUDA errors propagate via the future.
        try:
            if "error" not in self.stats:
                latents = self.unpack(host[:shape.numel()].view(shape))
                data = encode(self.pool.decoder, latents, self.fps, self.trim_interval)
                self.config.publish(step, data)
                self.stats["published"] += 1
        except Exception as exc:  # noqa: BLE001 - user sinks must not abort generation
            self.fail(exc)
        finally:
            self.pool.free.put((host, ready))

    def finish(self):
        for job in self.pending:
            job.result()


def latest_file(path: Path):
    """Publish complete files only, even if a reader opens one mid-update."""
    from tempfile import NamedTemporaryFile

    def publish(step, data):
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.close()
                Path(tmp.name).replace(path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    return publish
