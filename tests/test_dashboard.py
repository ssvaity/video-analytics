import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.dashboard import create_app
from tests.test_chunking import CAMERA, _track


@pytest.fixture
def client(tmp_path):
    report = tmp_path / "v.json"
    report.write_text(json.dumps({"video_id": "v", "alerts": []}))
    mp4 = tmp_path / "v.mp4"
    mp4.write_bytes(bytes(range(256)) * 8)  # 2 KB stand-in; only byte serving is tested
    tracks = tmp_path / "v.parquet"
    pd.concat([_track(1, range(0, 3), 50), _track(2, range(5, 8), 55), _track(3, range(0, 3), 300)]).to_parquet(tracks)
    catalog = {"v": {"camera": CAMERA, "report": report, "mp4": mp4, "width": 200, "height": 200,
                     "tracks": tracks, "fps": 10.0}}
    return TestClient(create_app(catalog))


def test_page_and_catalog(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/videos").json() == ["v"]
    assert client.get("/api/report/v").json()["video_id"] == "v"


def test_zones_for_overlay(client):
    z = client.get("/api/zones/v").json()
    assert (z["width"], z["height"]) == (200, 200)
    assert [x["zone_id"] for x in z["zones"]] == ["left", "right"]


def test_person_boxes_per_frame(client):
    b = client.get("/api/boxes/v").json()
    assert b["fps"] == 10.0
    assert b["frames"]["0"] == [[1, 40, 100, 60, 150, 0], [3, 290, 100, 310, 150, -1]]  # in left zone / outside
    assert b["frames"]["5"][0][0] == 1  # track 2 is stitched to person 1, so the label stays the same


def test_video_supports_seeking(client):
    r = client.get("/media/v.mp4", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100  # partial content -> player can seek


def test_unknown_video_404(client):
    assert client.get("/api/report/nope").status_code == 404
    assert client.get("/media/nope.mp4").status_code == 404
    assert client.get("/api/boxes/nope").status_code == 404
