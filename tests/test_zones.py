import json

import numpy as np
import pytest

from app.schemas import CameraConfig
from app.zones import ZoneIndex, foot_point, load_zones

# Two side-by-side 100x100 lanes plus an overlapping "area" across both.
CAMERA = {
    "camera_id": "cam01",
    "zones": [
        {"zone_id": "lane_1", "name": "Lane 1", "kind": "lane",
         "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]},
        {"zone_id": "lane_2", "name": "Lane 2", "kind": "lane",
         "polygon": [[100, 0], [200, 0], [200, 100], [100, 100]]},
        {"zone_id": "middle", "name": "Middle", "polygon": [[50, 0], [150, 0], [150, 100], [50, 100]]},
    ],
}


@pytest.fixture
def index():
    return ZoneIndex(CameraConfig.model_validate(CAMERA))


def test_foot_point_is_bottom_centre():
    assert foot_point((10, 20, 30, 80)) == (20, 80)


def test_zones_at(index):
    assert index.zones_at(25, 50) == ["lane_1"]
    assert sorted(index.zones_at(75, 50)) == ["lane_1", "middle"]  # overlap
    assert index.zones_at(500, 500) == []


def test_edge_counts_as_inside(index):
    assert "lane_1" in index.zones_at(0, 50)


def test_uses_foot_not_centre(index):
    # Box centre (25, 75) would be in lane_1; foot (25, 150) is below every zone.
    assert index.zones_for_bbox((0, 0, 50, 150)) == []
    # Box top is above the zones, but its foot (175, 90) is in lane_2.
    assert index.zones_for_bbox((150, -200, 200, 90)) == ["lane_2"]


def test_masks_vectorised(index):
    xs = np.array([25, 75, 175, 500])
    ys = np.array([50, 50, 50, 500])
    m = index.masks(xs, ys)
    assert m["lane_1"].tolist() == [True, True, False, False]
    assert m["lane_2"].tolist() == [False, False, True, False]
    assert m["middle"].tolist() == [False, True, False, False]


def test_self_intersecting_polygon_rejected():
    bowtie = {"camera_id": "cam01", "zones": [
        {"zone_id": "bad", "name": "Bad", "polygon": [[0, 0], [100, 100], [100, 0], [0, 100]]}]}
    with pytest.raises(ValueError, match="invalid"):
        ZoneIndex(CameraConfig.model_validate(bowtie))


def test_load_zones(tmp_path):
    p = tmp_path / "zones.json"
    p.write_text(json.dumps({"cameras": [CAMERA]}))
    zf = load_zones(p)
    assert zf.camera("cam01").zones[0].zone_id == "lane_1"
