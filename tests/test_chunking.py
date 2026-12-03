import numpy as np
import pandas as pd

from app.chunking import build_chunks, debounce, stitch_tracks
from app.schemas import CameraConfig

FPS = 10.0

# Two side-by-side zones, 100 px wide each, full height.
CAMERA = CameraConfig.model_validate({
    "camera_id": "cam",
    "zones": [
        {"zone_id": "left", "name": "Left", "polygon": [[0, 0], [100, 0], [100, 200], [0, 200]],
         "thresholds": {"dwell_alert_sec": 3}},
        {"zone_id": "right", "name": "Right", "polygon": [[100, 0], [200, 0], [200, 200], [100, 200]]},
    ],
})


def _track(track_id, frames, xs, y=150, h=50):
    """Rows for one track; xs is a foot x per frame (scalar = standing still)."""
    xs = np.broadcast_to(xs, (len(frames),))
    return pd.DataFrame({
        "track_id": track_id, "frame": list(frames),
        "x1": xs - 10, "x2": xs + 10, "y1": y - h, "y2": y,
        "foot_x": xs, "foot_y": y,
    })


def test_stitch_joins_close_fragments_only():
    a = _track(1, range(0, 10), 50)  # ends at frame 9, x=50
    b = _track(2, range(15, 25), 55)  # starts 0.6 s later, 5 px away -> same person
    c = _track(3, range(15, 25), 180)  # starts same time but 130 px away -> different
    p = stitch_tracks(pd.concat([a, b, c]), FPS, max_gap_sec=2.0, dist_scale=1.0)
    assert p[1] == p[2]
    assert p[3] != p[1]


def test_stitch_respects_max_gap():
    a = _track(1, range(0, 10), 50)
    b = _track(2, range(40, 50), 50)  # 3 s later
    p = stitch_tracks(pd.concat([a, b]), FPS, max_gap_sec=2.0)
    assert p[1] != p[2]


def test_debounce_removes_short_flicker():
    flags = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1], dtype=bool)
    assert debounce(flags, 3).all()


def test_person_crossing_zones():
    # Walks left -> right over 4 s: x from 20 to 180, crossing x=100 at 2 s.
    frames = range(0, 40)
    tracks = _track(1, frames, np.linspace(20, 180, 40))
    chunks = build_chunks(tracks, CAMERA, "v", FPS, n_frames=60, window_sec=6)
    by = {c.zone_id: c for c in chunks}
    left, right = by["left"].metrics, by["right"].metrics
    assert left.unique_visitors == right.unique_visitors == 1
    assert left.entries == 0  # present from frame 0 -> not an entry
    assert left.exits == 1 and right.entries == 1
    assert right.exits == 1  # track ends before the video does
    assert left.peak_count == 1
    assert "dwell_alert" not in by["left"].event_flags  # ~2 s < 3 s threshold


def test_dwell_alert_and_windows():
    # Stands in "left" from 1 s to 5 s (4 s > 3 s threshold); 10 s video, 5 s windows.
    tracks = _track(1, range(10, 50), 50)
    chunks = build_chunks(tracks, CAMERA, "v", FPS, n_frames=100, window_sec=5)
    left = [c for c in chunks if c.zone_id == "left"]
    assert [c.timestamp_label for c in left] == ["00:00–00:05", "00:05–00:10"]
    first = left[0]
    assert first.metrics.entries == 1
    assert first.metrics.max_dwell_sec == 4.0
    assert first.event_flags == ["dwell_alert"]
    assert "Dwell alert" in first.summary_text
    # second window: person gone
    assert left[1].metrics.peak_count == 0
    assert "empty" in left[1].summary_text


def test_gap_in_track_is_filled():
    # Detected frames 0-9 and 15-24 under the same id: frames 10-14 count as present,
    # so one continuous stay of 25 frames in a 30-frame window, not two visits.
    tracks = _track(1, list(range(0, 10)) + list(range(15, 25)), 50)
    chunks = build_chunks(tracks, CAMERA, "v", FPS, n_frames=30, window_sec=3)
    left = next(c for c in chunks if c.zone_id == "left").metrics
    assert left.avg_count == round(25 / 30, 2)
    assert left.entries == 0 and left.exits == 1  # one visit, not two
    assert left.max_dwell_sec == 2.5
