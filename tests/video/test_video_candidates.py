from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from bigrabbit.server.video import create_app

pytest.importorskip("accelerate")

GROUPS = "/v1/video-groups"
JOBS = "/v1/video-jobs"


class Session:
    defaults = (128, 128, 9, 16)

    def __init__(self):
        self.implementation = self
        self.calls = []

    def validate_shape(self, *args):
        pass

    def generate(self, path, prompt, seed, steps, preview, control, **kwargs):
        start = control.submitted
        end = control.stop_after or steps
        self.calls.append((prompt, seed, start, end))
        control.submitted = end
        if control.stop_after:
            assert preview.review_step == end
            preview.publish(end, f"{prompt}-{seed}".encode())
            control.checkpoint = SimpleNamespace(step=end, size=100)
        else:
            assert control.checkpoint.step == start
            control.checkpoint = None
            path.write_bytes(prompt.encode())
        return {"forward_ms": []}

    def shutdown(self):
        pass


def test_review_and_select(tmp_path):
    decoder = tmp_path / "decoder"
    decoder.touch()
    app = create_app(Session, max_pending=4, preview_decoder=decoder)
    body = dict(prompts=["a", "b"], seeds=[1, 2], steps=49, stop_after=10)
    with TestClient(app) as client:
        assert "Compare takes" in client.get("/video").text
        assert client.post(GROUPS, json={**body, "seeds": [1, 2, 3]}).status_code == 429
        assert client.get(JOBS).json() == []
        result = client.post(GROUPS, json=body)
        assert result.status_code == 202
        group = result.json()["id"]
        for _ in range(200):
            jobs = client.get(JOBS).json()
            if all(j["paused_at"] == 10 for j in jobs):
                break
        assert len(jobs) == 4
        assert all(job["review_ready"] for job in jobs)
        for job, expected in zip(jobs, [b"a-1", b"a-2", b"b-1", b"b-2"]):
            response = client.get("/v1/videos/" + job["candidate"]["preview_id"] + "/preview")
            assert response.headers["X-Preview-Step"] == "10"
            assert response.content == expected
        select = f"{GROUPS}/{group}/select"
        assert client.post(select, json={"keep": ["unknown"]}).status_code == 422
        winner = jobs[2]["id"]
        assert client.post(select, json={"keep": [winner]}).status_code == 200
        assert client.post(select, json={"keep": []}).status_code == 409
        for _ in range(200):
            if client.get(JOBS + "/" + winner).json()["status"] == "completed":
                break
        assert client.get(JOBS + "/" + winner + "/content").content == b"b"
        assert sum(j["status"] == "cancelled" for j in client.get(JOBS).json()) == 3
        assert sum(end - start for _, _, start, end in app.state.session.calls) == 79


def test_review_requires_decoder():
    with TestClient(create_app(Session)) as client:
        response = client.post(GROUPS, json=dict(prompts=["a", "b"], seeds=[1, 2], stop_after=2))
        assert response.status_code == 422
        assert response.json()["detail"] == "Preview decoder not configured"
        assert client.get(JOBS).json() == []
