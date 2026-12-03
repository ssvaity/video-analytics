import pytest
from pydantic import ValidationError

from app.schemas import Chunk, WindowMetrics, ZonesFile, fmt_range, fmt_ts


def _chunk(**kw):
    base = dict(
        video_id="clip01",
        camera_id="cam01",
        zone_id="checkout_1",
        start_sec=135,
        end_sec=150,
        metrics=WindowMetrics(avg_count=4.8, peak_count=6),
        summary_text="x",
    )
    return Chunk(**{**base, **kw})


def test_fmt_ts():
    assert fmt_ts(0) == "00:00"
    assert fmt_ts(135.9) == "02:15"
    assert fmt_ts(4500) == "75:00"  # minutes keep counting past an hour
    assert fmt_range(135, 150) == "02:15–02:30"
    assert fmt_range(45, 45.96) == "00:45–00:46"  # partial last window rounds up


def test_chunk_derived_fields():
    c = _chunk()
    assert c.chunk_id == "clip01__checkout_1__00135_00150"
    assert c.timestamp_label == "02:15–02:30"
    dumped = c.model_dump()
    assert dumped["chunk_id"] == c.chunk_id  # written out to chunks.json


def test_chunk_roundtrip_ignores_derived_fields():
    c = _chunk(event_flags=["queue_congestion"])
    assert Chunk.model_validate(c.model_dump()) == c


def test_chunk_rejects_bad_window_and_flag():
    with pytest.raises(ValidationError):
        _chunk(end_sec=135)
    with pytest.raises(ValidationError):
        _chunk(event_flags=["made_up_flag"])


def test_zones_file_validation():
    zone = {"zone_id": "a", "name": "A", "polygon": [[0, 0], [1, 0], [1, 1]]}
    ZonesFile.model_validate({"cameras": [{"camera_id": "cam01", "zones": [zone]}]})

    with pytest.raises(ValidationError, match="duplicate zone_id"):
        ZonesFile.model_validate({"cameras": [{"camera_id": "cam01", "zones": [zone, zone]}]})
    with pytest.raises(ValidationError, match="at least 3"):
        bad = {**zone, "polygon": [[0, 0], [1, 1]]}
        ZonesFile.model_validate({"cameras": [{"camera_id": "cam01", "zones": [bad]}]})
    with pytest.raises(ValidationError):  # ids must be lowercase/underscore
        ZonesFile.model_validate({"cameras": [{"camera_id": "Cam 01", "zones": [zone]}]})
