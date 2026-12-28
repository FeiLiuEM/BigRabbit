"""Single-GPU local video API. Run one worker process per GPU."""

import argparse
import asyncio
import json
import secrets
import statistics
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bigrabbit.cli.video import (
    add_comparison_args,
    add_preview_args,
    configure_video,
    validate_preview_args,
    video_available,
)
from bigrabbit.gpu_select import single_gpu_arg
from bigrabbit.scheduler.video_jobs import Job, JobConflict, VideoJobs, VideoResult


class VideoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    output_format: Literal["mp4", "webm"] = "mp4"
    prompt: str = Field(min_length=1, max_length=4096)
    seed: int = Field(default=42, ge=-(2**63), lt=2**64)
    steps: int = Field(default=50, ge=2, le=1000)
    width: int | None = Field(default=None, gt=0, le=4096)
    height: int | None = Field(default=None, gt=0, le=4096)
    frames: int | None = Field(default=None, gt=0, le=1024)

    preview_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{16,64}$")
    preview_every: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def dimensions(self):
        if (self.width is None) != (self.height is None):
            raise ValueError("specify width and height together")
        if self.preview_id is None and "preview_every" in self.model_fields_set:
            raise ValueError("preview_every requires preview_id")
        return self


class JobInput(VideoInput):
    stop_after: int | None = Field(default=None, ge=1)
    priority: int = 0


class CandidateGroup(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    prompts: list[str] = Field(min_length=1, max_length=8)
    seeds: list[int] = Field(min_length=1, max_length=8)
    stop_after: int = Field(ge=1)
    steps: int = 50
    width: int | None = None
    height: int | None = None
    frames: int | None = None

    def expand(self):
        common = self.model_dump(exclude={"prompts", "seeds"})
        if len(self.prompts) * len(self.seeds) > 8:
            raise HTTPException(422, "At most eight candidates")
        try:
            return [JobInput(prompt=prompt, seed=seed, preview_id=secrets.token_hex(16), **common)
                    for prompt in self.prompts for seed in self.seeds]
        except ValueError as exc:
            raise HTTPException(422, "Invalid candidate prompt, seed or dimensions") from exc


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    keep: list[str] = Field(max_length=8)


class Priority(BaseModel):
    priority: int = Field(strict=True)


def _render(session, params, control):
    if control is not None:
        params["control"] = control
    with TemporaryDirectory() as folder:
        container = params.pop("output_format")
        output = Path(folder) / f"video.{container}"
        metrics = session.generate(output, **params)
        if control and (control.cancel.is_set() or control.checkpoint is not None):
            return None
        durations = metrics.pop("forward_ms")
        if durations:
            metrics["median_forward_ms"] = statistics.median(durations)
            if len(durations) > 1:
                metrics["steady_forward_ms"] = statistics.median(durations[1:])
        if "fallback" in metrics:
            metrics["fallback"] = True
        return VideoResult(output.read_bytes(), container, json.dumps(metrics, separators=(",", ":")))


def _response(result: VideoResult):
    return Response(result.data, media_type=f"video/{result.format}",
                    headers={"X-BigRabbit-Metrics": result.metrics_json})


class _Latest:
    payload = None
    closed = False

    def publish(self, step, data):
        if not self.closed:
            self.payload = (step, data)

    def close(self):
        self.closed = True
        self.payload = None


def create_app(factory, max_pending=2, *, preview_decoder=None, preview_buffer_mib=16):
    previews = {}

    @asynccontextmanager
    async def lifespan(app):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            session = await loop.run_in_executor(pool, factory)
            app.state.session = session
            app.state.jobs = VideoJobs(pool, lambda params, control: _render(session, params, control), max_pending)
            try:
                yield
            finally:
                await app.state.jobs.close()
                previews.clear()
                await loop.run_in_executor(pool, session.shutdown)

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(JobConflict)
    async def conflict(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/health")
    async def health():
        return {"pending": app.state.jobs.pending}

    @app.get("/v1/videos/{token}/preview", response_class=Response)
    async def preview(token: str):
        latest = previews.get(token)
        headers = {"Cache-Control": "no-store"}
        if latest is None:
            return Response(status_code=404, headers=headers)
        payload = latest.payload
        if payload is None:
            return Response(status_code=202, headers=headers)
        step, data = payload
        headers["X-Preview-Step"] = str(step)
        return Response(data, media_type="video/mp4", headers=headers)

    def expire_preview(token, latest):
        if previews.get(token) is latest:
            del previews[token]

    async def retain_preview(job, token, latest):
        await job.done.wait()
        if latest.closed:
            return
        if job.status == "completed":
            asyncio.get_running_loop().call_later(30, expire_preview, token, latest)
        else:
            expire_preview(token, latest)

    def submit(items, *, public=True, group=None):
        pending_previews = {}

        def prepare(body):
            params = body.model_dump(exclude={"preview_id", "preview_every", "priority", "stop_after"})
            target = getattr(body, "stop_after", None)
            token = body.preview_id
            candidate = None
            if group:
                candidate = dict(group=group, prompt=body.prompt, seed=str(body.seed),
                                 review_step=target, preview_id=token)
            if token:
                if not preview_decoder:
                    raise HTTPException(422, "Preview decoder not configured")
                if token in previews:
                    raise HTTPException(409, "Preview ID already in use")
                from bigrabbit.video.preview import Preview

                latest = _Latest()
                params["preview"] = Preview(preview_decoder, latest.publish, body.preview_every, preview_buffer_mib,
                                            review_step=target if group else None)
            job = Job.prepare(app.state.session.implementation, params, priority=getattr(body, "priority", 0),
                              public=public, stop_after=target, candidate=candidate)
            if token:
                pending_previews[token] = job, latest
            return job

        try:
            batch = [prepare(item) for item in items]
            if len(previews) + len(pending_previews) > 2 * max_pending:
                raise HTTPException(429, "Preview capacity reached")
            app.state.jobs.submit(batch)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        for token, (job, latest) in pending_previews.items():
            previews[token] = latest
            asyncio.create_task(retain_preview(job, token, latest))
        return batch

    def lookup(job_id):
        job = app.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown video job")
        return job

    def describe(job):
        info = job.info()
        if job.candidate and job.status == "paused":
            latest = previews.get(job.candidate["preview_id"])
            info["review_ready"] = bool(latest and latest.payload and
                                        latest.payload[0] == job.candidate["review_step"])
        return info

    @app.get("/video", response_class=FileResponse)
    async def studio():
        return FileResponse(Path(__file__).with_name("video.html"))

    @app.post("/v1/video-groups", status_code=202)
    async def candidates(body: CandidateGroup):
        group = secrets.token_hex(16)
        admitted = submit(body.expand(), group=group)
        return {"id": group, "jobs": [job.info() for job in admitted]}

    @app.post("/v1/video-groups/{group}/select")
    async def select(group: str, body: Selection):
        try:
            members = app.state.jobs.select(group, set(body.keep))
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        return [job.info() for job in members]

    @app.post("/v1/video-jobs", status_code=202)
    async def enqueue(body: JobInput):
        return submit([body])[0].info()

    @app.get("/v1/video-jobs")
    async def listing():
        return [describe(job) for job in app.state.jobs]

    @app.get("/v1/video-jobs/{job_id}")
    async def status(job_id: str):
        return describe(lookup(job_id))

    @app.get("/v1/video-jobs/{job_id}/content")
    async def content(job_id: str):
        job = lookup(job_id)
        if job.status != "completed":
            raise HTTPException(409, "Video is not complete")
        return _response(job.output)

    @app.patch("/v1/video-jobs/{job_id}")
    async def prioritize(job_id: str, body: Priority):
        job = lookup(job_id)
        app.state.jobs.prioritize(job, body.priority)
        return job.info()

    @app.post("/v1/video-jobs/{job_id}/{action}")
    async def change_state(job_id: str, action: Literal["pause", "resume"]):
        job = lookup(job_id)
        jobs = app.state.jobs
        try:
            (jobs.pause if action == "pause" else jobs.resume)(job)
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        return job.info()

    @app.delete("/v1/video-jobs/{job_id}")
    async def cancel(job_id: str):
        job = lookup(job_id)
        app.state.jobs.cancel(job)
        return job.info()

    @app.post("/v1/videos", response_class=Response)
    async def generate(body: VideoInput, request: Request):
        job = submit([body], public=False)[0]

        async def cancel_if_queued():
            while (await request.receive())["type"] != "http.disconnect":
                pass
            if body.preview_id and (latest := previews.pop(body.preview_id, None)):
                latest.close()
            if job.status == "queued":
                app.state.jobs.cancel(job)

        watcher = asyncio.create_task(cancel_if_queued())
        try:
            await job.done.wait()
            if job.status == "cancelled":
                return Response(status_code=499)
            if job.status == "failed":
                raise HTTPException(500, "Video generation failed")
            return _response(job.output)
        finally:
            if job.status == "queued":
                app.state.jobs.cancel(job)
            watcher.cancel()

    return app


def main(argv):
    import uvicorn

    p = argparse.ArgumentParser(prog="br serve --video", description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--gpu", type=single_gpu_arg)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--execution", choices=("streamed-eager", "streamed-cyclic", "streamed-disk", "streamed-graph"),
                   default="streamed-cyclic")
    p.add_argument("--graph-cache-size", type=int, default=1)
    p.add_argument("--max-pending", type=int, default=2, help="running plus queued requests")
    add_comparison_args(p)
    add_preview_args(p)
    ns = p.parse_args(argv)
    validate_preview_args(p, ns)
    if min(ns.max_pending, ns.graph_cache_size) < 1:
        p.error("queue and cache sizes must be positive")
    if not video_available(p.prog):
        return 1
    try:
        options = configure_video(ns)
    except ValueError as exc:
        p.error(str(exc))
    from bigrabbit.scheduler.video import VideoSession

    app = create_app(lambda: VideoSession(ns.model.absolute(), ns.execution, ns.graph_cache_size, **options),
                     ns.max_pending, preview_decoder=ns.preview_decoder, preview_buffer_mib=ns.preview_buffer_mib)
    uvicorn.run(app, host=ns.host, port=ns.port)
    return 0
