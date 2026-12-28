from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from bigrabbit.server.video import create_app


JOBS = "/v1/video-jobs"


def _client(tmp_path, on_run=None):
    decoder = tmp_path / "decoder"
    decoder.touch()

    def generate(output, *, control=None, **params):
        if on_run:
            on_run(control)
        output.write_bytes(b"movie")
        return {"forward_ms": []}

    implementation = SimpleNamespace(
        defaults=(640, 384, 17, 24),
        sigma_offset=1,
        validate_shape=lambda w, h, f: None,
        checkpoint_bound=lambda w, h, f, prompt: (128 << 20) + 1 if prompt == "long" else 1,
    )
    service = SimpleNamespace(implementation=implementation, generate=generate, shutdown=lambda: None)
    return TestClient(create_app(lambda: service, preview_decoder=decoder))


def _submit(client, prompt):
    response = client.post(JOBS, json={"prompt": prompt, "steps": 4})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def test_rejected_group_preserves_completed_history(tmp_path):
    with _client(tmp_path) as client:
        ids = []
        for i in range(32):
            job = _submit(client, str(i))
            ids.append(job)
            deadline = monotonic() + 5
            while True:
                response = client.get(f"{JOBS}/{job}")
                assert response.status_code == 200, response.text
                status = response.json()["status"]
                if status == "completed":
                    break
                assert status in ("queued", "running") and monotonic() < deadline, response.text
                sleep(0.01)

        rejected = client.post(
            "/v1/video-groups",
            json={"prompts": ["x", "long"], "seeds": [41], "steps": 4, "stop_after": 1},
        )
        assert rejected.status_code == 422, rejected.text
        history = client.get(JOBS)
        assert history.status_code == 200, history.text
        assert {j["id"]: j["status"] for j in history.json()} == dict.fromkeys(ids, "completed")
        oldest = client.get(f"{JOBS}/{ids[0]}/content")
        assert oldest.status_code == 200
        assert oldest.content == b"movie"


@pytest.mark.parametrize("submitted", [0, 1])
def test_running_job_cannot_resume(tmp_path, submitted):
    started, finish = Event(), Event()

    def hold_render(control):
        control.submitted = submitted
        started.set()
        assert finish.wait(10)

    with _client(tmp_path, hold_render) as client:
        try:
            job = _submit(client, "x")
            assert started.wait(5)
            current = client.get(f"{JOBS}/{job}").json()
            assert current["status"] == "running"
            assert current["submitted_updates"] == submitted
            response = client.post(f"{JOBS}/{job}/resume")
            assert response.status_code == 409, response.text
        finally:
            finish.set()
