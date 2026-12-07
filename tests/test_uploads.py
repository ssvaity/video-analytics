import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.dashboard import create_app
from app.uploads import Uploader, load_uploads, safe_filename


def _tiny_video(path, w=64, h=48, frames=10):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for i in range(frames):
        out.write(np.full((h, w, 3), i * 20, np.uint8))
    out.release()
    return path.read_bytes()


@pytest.fixture
def setup(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "existing.mp4").write_bytes(b"x")
    seen = []

    def fake_process(src, cam, job):  # stands in for tracking + report + MP4
        seen.append((src.name, cam))
        job.stage = "tracking"
        report = tmp_path / f"{job.video_id}.json"
        report.write_text(json.dumps({"video_id": job.video_id, "alerts": []}))
        return {"camera": cam, "report": report, "mp4": src, "width": 64, "height": 48}

    catalog: dict = {}
    uploader = Uploader(catalog, videos, tmp_path / "uploads.json", fake_process)
    return TestClient(create_app(catalog, uploader)), tmp_path, seen


def _wait(client, job_id):
    for _ in range(200):
        job = next(j for j in client.get("/api/jobs").json() if j["id"] == job_id)
        if job["stage"] in ("done", "error"):
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_safe_filename():
    assert safe_filename("My Clip (1).MP4", set()) == "My_Clip_1.mp4"
    assert safe_filename("../../etc/x.mov", set()) == "x.mov"  # no path tricks
    assert safe_filename("a.mp4", {"a", "a_2"}) == "a_3.mp4"  # stems are video ids: keep unique
    with pytest.raises(ValueError):
        safe_filename("notes.txt", set())


def test_upload_is_processed_and_listed(setup, tmp_path):
    client, root, seen = setup
    body = _tiny_video(tmp_path / "src.mp4")
    r = client.post("/api/upload", params={"filename": "existing.mp4"}, content=body)
    assert r.status_code == 200
    job = _wait(client, r.json()["id"])
    assert job["stage"] == "done" and job["video_id"] == "existing_2"  # didn't overwrite
    assert client.get("/api/videos").json() == ["existing_2"]
    # new camera gets one whole-frame zone so counts and boxes work right away
    name, cam = seen[0]
    assert name == "existing_2.mp4" and cam.zones[0].polygon == [(0, 0), (64, 0), (64, 48), (0, 48)]
    # remembered across restarts
    assert load_uploads(root / "uploads.json").cameras[0].videos == ["existing_2.mp4"]


def test_rejects_bad_files(setup):
    client, root, _ = setup
    assert client.post("/api/upload", params={"filename": "a.txt"}, content=b"hi").status_code == 400
    assert client.post("/api/upload", params={"filename": "b.mp4"}, content=b"not a video").status_code == 400
    assert client.post("/api/upload", params={"filename": "c.mp4"}, content=b"").status_code == 400
    assert sorted(p.name for p in (root / "videos").iterdir()) == ["existing.mp4"]  # nothing left behind


def test_uploads_off_by_default(tmp_path):
    client = TestClient(create_app({}))
    assert client.post("/api/upload", params={"filename": "a.mp4"}, content=b"x").status_code == 404
    assert client.get("/api/jobs").json() == []
