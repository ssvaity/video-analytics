import pandas as pd

from app.report import build_report, sparkline, to_markdown
from app.schemas import CameraConfig
from tests.test_chunking import CAMERA, FPS, _track

# One queue zone (congestion when more than 1 person) next to a plain area.
QUEUE_CAM = CameraConfig.model_validate({
    "camera_id": "cam",
    "zones": [
        {"zone_id": "queue", "name": "Queue", "kind": "queue",
         "polygon": [[0, 0], [100, 0], [100, 200], [0, 200]], "thresholds": {"max_queue_size": 1}},
        {"zone_id": "rest", "name": "Rest", "polygon": [[100, 0], [200, 0], [200, 200], [100, 200]]},
    ],
})


def test_long_stay_is_one_visit_and_one_alert():
    # Stands in "left" 1 s -> 9 s: spans three 3 s windows but is a single visit.
    r = build_report(_track(1, range(10, 90), 50), CAMERA, "v", FPS, n_frames=100, window_sec=3)
    left = next(z for z in r.zones if z.zone_id == "left")
    assert left.visits == 1 and left.entries == 1
    assert left.longest_stay_sec == 8.0 and left.longest_stay_start_sec == 1.0
    assert left.peak_count == 1 and left.peak_at_sec == 1.0
    assert len(left.activity) == 4  # 10 s / 3 s windows -> 3 full + 1 partial
    assert left.per_sec == [0, 1, 1, 1, 1, 1, 1, 1, 1, 0]  # present 1 s -> 9 s
    assert [(a.kind, a.start_sec, a.end_sec) for a in r.alerts] == [("dwell_alert", 1.0, 9.0)]
    assert r.people == 1


def test_short_stay_no_alert():
    r = build_report(_track(1, range(0, 20), 50), CAMERA, "v", FPS, n_frames=100)  # 2 s < 3 s limit
    assert r.alerts == []
    assert "No alerts." in to_markdown(r)


def test_queue_congestion_span():
    # Person A in the queue 0-6 s, person B joins 2-4 s: more than 1 waiting for exactly 2 s.
    tracks = pd.concat([_track(1, range(0, 60), 30), _track(2, range(20, 40), 70)])
    r = build_report(tracks, QUEUE_CAM, "v", FPS, n_frames=80)
    (a,) = r.alerts
    assert (a.kind, a.start_sec, a.end_sec) == ("queue_congestion", 2.0, 4.0)
    assert "up to 2" in a.detail
    q = next(z for z in r.zones if z.zone_id == "queue")
    assert q.peak_count == 2 and q.peak_at_sec == 2.0


def test_busiest_moments_ranked_with_ties_earliest_first():
    # One person in "left" the whole 9 s; a second joins for 3-6 s.
    tracks = pd.concat([_track(1, range(0, 90), 50), _track(2, range(30, 60), 150)])
    r = build_report(tracks, CAMERA, "v", FPS, n_frames=90, window_sec=3)
    assert r.busiest[0].start_sec == 3.0 and r.busiest[0].total_avg == 2.0
    assert [m.start_sec for m in r.busiest[1:]] == [0.0, 6.0]  # tie -> earlier first


def test_sparkline():
    assert sparkline([0, 1, 2, 4], top=4) == " ▃▅█"
    assert sparkline([0, 0], top=0) == "  "
