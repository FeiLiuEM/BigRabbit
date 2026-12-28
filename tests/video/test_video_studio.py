"""Exercise the studio against the real API with a CPU-only renderer."""

from io import BytesIO
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from bigrabbit.server.video import create_app

av = pytest.importorskip("av")
playwright = pytest.importorskip("playwright.sync_api")
pytest.importorskip("accelerate")


def _clip():
    # Chromium can play VP9 in MP4 without proprietary codecs.
    data = BytesIO()
    with av.open(data, "w", format="mp4") as container:
        stream = container.add_stream("libvpx-vp9", rate=8)
        stream.width = stream.height = 32
        frame = av.VideoFrame(32, 32, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes([128]) * plane.buffer_size)
        for _ in range(8):
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return data.getvalue()


def test_preview_survives_second_pause_and_reload(tmp_path):
    clip = _clip()

    def generate(path, *, control, preview, seed, **params):
        if control.stop_after:
            if seed == 1:
                preview.publish(2, clip)
            control.submitted = 2
        elif control.submitted == 2:
            assert control.pause.wait(20)
            control.submitted = 4
        else:
            control.checkpoint = None
            path.write_bytes(clip)
            return {"forward_ms": []}
        control.checkpoint = SimpleNamespace(step=control.submitted, size=1)
        return {}

    model = SimpleNamespace(defaults=(128, 128, 9, 16), validate_shape=lambda *args: None)
    session = SimpleNamespace(implementation=model, generate=generate, shutdown=lambda: None)
    decoder = tmp_path / "decoder"
    decoder.touch()
    app = create_app(lambda: session, preview_decoder=decoder)
    downloads = []

    def serve(route):
        request = route.request
        response = client.request(request.method, request.url)
        if request.url.endswith("/content"):
            downloads.append(response.status_code)
        route.fulfill(status=response.status_code, content_type=response.headers["content-type"], body=response.content)

    with TestClient(app) as client, playwright.sync_playwright() as pw:
        body = dict(prompts=["take"], seeds=[1, 2], stop_after=2, steps=6)
        response = client.post("/v1/video-groups", json=body)
        assert response.status_code == 202, response.text
        take, failed = response.json()["jobs"]
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.route("**/*", serve)
        page.goto("http://testserver/video")
        card = page.locator(f'article[id="{take["id"]}"]')
        error = page.locator(f'article[id="{failed["id"]}"]')
        error.get_by_text("Preview generation failed", exact=False).wait_for()
        assert error.get_by_role("button", name="Resume").is_enabled()
        error.get_by_role("button", name="Discard").click()
        error.get_by_text("cancelled", exact=False).wait_for()

        def check_preview():
            video = card.locator("video")
            assert video.get_attribute("src") == f'/v1/videos/{take["candidate"]["preview_id"]}/preview'
            video.evaluate("v => v.play()")
            assert video.evaluate("v => v.videoWidth") == 32
            assert not downloads

        check_preview()
        card.get_by_role("button", name="Resume").click()
        card.get_by_role("button", name="Pause").click()
        card.get_by_text("Preview from update 2").wait_for()
        check_preview()
        page.reload()
        card.get_by_text("Preview from update 2").wait_for()
        check_preview()
        card.get_by_role("button", name="Resume").click()
        card.get_by_role("link", name="Download", exact=True).wait_for()
        video = card.locator("video")
        assert video.get_attribute("src") == f'/v1/video-jobs/{take["id"]}/content'
        video.evaluate("v => v.play()")
        assert downloads and set(downloads) == {200}
        browser.close()
