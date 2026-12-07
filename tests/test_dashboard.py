import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.dashboard import create_app
from app.schemas import ZonesFile
from app.zones import dump_zones, load_zones
from tests.test_chunking import CAMERA, _track


@pytest.fixture
def client(tmp_path):
    report = tmp_path / "v.json"
    report.write_text(json.dumps({"video_id": "v", "alerts": []}))
    mp4 = tmp_path / "v.mp4"
    mp4.write_bytes(bytes(range(256)) * 8)  # 2 KB stand-in; only byte serving is tested
    tracks = tmp_path / "v.parquet"
    pd.concat([_track(1, range(0, 3), 50), _track(2, range(5, 8), 55), _track(3, range(0, 3), 300)]).to_parquet(tracks)
    zones_file = tmp_path / "zones.json"
    zones_file.write_text(dump_zones(ZonesFile(cameras=[CAMERA])))
    catalog = {"v": {"camera": CAMERA, "report": report, "mp4": mp4, "width": 200, "height": 200,
                     "tracks": tracks, "fps": 10.0, "n_frames": 10, "zones_file": zones_file}}
    return TestClient(create_app(catalog))


def test_page_and_catalog(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/videos").json() == ["v"]
    assert client.get("/api/report/v").json()["video_id"] == "v"


def test_zones_for_overlay(client):
    z = client.get("/api/zones/v").json()
    assert (z["width"], z["height"]) == (200, 200)
    assert [x["zone_id"] for x in z["zones"]] == ["left", "right"]
    assert z["zones"][0]["dwell_alert_sec"] == 3 and z["shared_with"] == ["v"]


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


def test_save_zones_rewrites_config_and_report(client, tmp_path):
    body = {"zones": [
        {"zone_id": "left", "name": "Left side", "polygon": [[0, 0], [100.4, 0], [100, 200], [0, 200]],
         "dwell_alert_sec": 5},
        {"name": "Till 2", "kind": "queue", "polygon": [[100, 0], [200, 0], [200, 200]], "max_queue_size": 3},
    ]}
    r = client.put("/api/zones/v", json=body)
    assert r.status_code == 200, r.text
    cam = load_zones(tmp_path / "zones.json").cameras[0]
    assert [(z.zone_id, z.name) for z in cam.zones] == [("left", "Left side"), ("till_2", "Till 2")]
    assert cam.zones[0].polygon[1] == (100, 0)  # rounded to whole pixels
    assert cam.zones[1].thresholds.max_queue_size == 3
    report = client.get("/api/report/v").json()  # rebuilt with the new zones
    assert [z["name"] for z in report["zones"]] == ["Left side", "Till 2"]
    assert client.get("/api/boxes/v").json()["frames"]["0"][0][5] == 0  # box colours follow


def test_save_zones_rejects_bad_shapes(client, tmp_path):
    before = (tmp_path / "zones.json").read_text()
    bowtie = {"zones": [{"name": "X", "polygon": [[0, 0], [100, 100], [100, 0], [0, 100]]}]}
    assert client.put("/api/zones/v", json=bowtie).status_code == 400  # self-intersecting
    assert client.put("/api/zones/v", json={"zones": []}).status_code == 422
    nine = {"zones": [{"name": f"z{i}", "polygon": [[0, 0], [1, 0], [0, 1]]} for i in range(9)]}
    assert client.put("/api/zones/v", json=nine).status_code == 422  # more zones than colours
    assert (tmp_path / "zones.json").read_text() == before
