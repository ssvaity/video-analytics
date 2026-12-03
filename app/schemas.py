"""Data shapes shared across the pipeline.

Two groups:
  1. Zone config   - what `zones.json` must look like (cameras, polygons, thresholds).
  2. Chunk         - one 15 s window of telemetry for one zone; the unit every
                     chart, alert and report is built from.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator


# --------------------------------------------------------------------------- #
# Time formatting
# --------------------------------------------------------------------------- #

def fmt_ts(sec: float) -> str:
    """Seconds -> "MM:SS". Minutes keep counting past 59 (75:00 = 1h15m)."""
    total = int(sec)
    return f"{total // 60:02d}:{total % 60:02d}"


def fmt_range(start_sec: float, end_sec: float) -> str:
    """The citation label, e.g. "02:15–02:30" (en dash, as in [MM:SS–MM:SS]).

    The end rounds up, so a final partial window 45.0-45.96 s reads 00:45–00:46
    rather than the zero-length 00:45–00:45.
    """
    return f"{fmt_ts(start_sec)}–{fmt_ts(math.ceil(end_sec - 1e-6))}"


# --------------------------------------------------------------------------- #
# 1. Zone config (zones.json)
# --------------------------------------------------------------------------- #

ZoneKind = Literal["queue", "aisle", "lane", "area"]


class Thresholds(BaseModel):
    """Rules that turn metrics into event flags. Unset = rule not applied."""

    max_queue_size: int | None = Field(default=None, ge=1)
    dwell_alert_sec: float | None = Field(default=None, gt=0)


class ZoneConfig(BaseModel):
    zone_id: str = Field(pattern=r"^[a-z0-9_]+$")  # used in chunk_ids and filters
    name: str  # human label used in summaries, e.g. "Checkout Queue 1"
    kind: ZoneKind = "area"
    polygon: list[tuple[float, float]]  # pixel (x, y) vertices, in order
    thresholds: Thresholds = Thresholds()

    @field_validator("polygon")
    @classmethod
    def _at_least_triangle(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(v) < 3:
            raise ValueError("polygon needs at least 3 vertices")
        return v


class CameraConfig(BaseModel):
    camera_id: str = Field(pattern=r"^[a-z0-9_]+$")
    videos: list[str] = []  # filenames under data.nosync/videos/ shot by this camera
    classes: list[str] = ["person"]  # YOLO class names to track for this feed
    zones: list[ZoneConfig]

    @model_validator(mode="after")
    def _unique_zone_ids(self) -> CameraConfig:
        ids = [z.zone_id for z in self.zones]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate zone_id in camera {self.camera_id}")
        return self


class ZonesFile(BaseModel):
    cameras: list[CameraConfig]

    @model_validator(mode="after")
    def _unique_camera_ids(self) -> ZonesFile:
        ids = [c.camera_id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate camera_id")
        return self

    def camera(self, camera_id: str) -> CameraConfig:
        for c in self.cameras:
            if c.camera_id == camera_id:
                return c
        raise KeyError(camera_id)


# --------------------------------------------------------------------------- #
# 2. Chunk (one row of chunks.json)
# --------------------------------------------------------------------------- #

EventFlag = Literal[
    "queue_congestion",  # peak_count > thresholds.max_queue_size
    "dwell_alert",  # someone stayed longer than thresholds.dwell_alert_sec
    "abandonment_detected",  # left a queue zone without reaching the front
    "stopped_vehicle",  # vehicle stationary in a lane
]


class WindowMetrics(BaseModel):
    avg_count: float = Field(ge=0)  # mean objects in zone across frames
    peak_count: int = Field(ge=0)  # max objects in zone in any frame
    unique_visitors: int = Field(default=0, ge=0)  # distinct people seen in zone during window
    entries: int = Field(default=0, ge=0)  # tracks that entered during window
    exits: int = Field(default=0, ge=0)  # tracks that left during window
    avg_dwell_sec: float | None = Field(default=None, ge=0)  # None if nobody present
    max_dwell_sec: float | None = Field(default=None, ge=0)
    abandonments: int = Field(default=0, ge=0)


class Chunk(BaseModel):
    video_id: str  # video file stem; timestamps are relative to this video
    camera_id: str
    zone_id: str
    start_sec: float = Field(ge=0)
    end_sec: float
    metrics: WindowMetrics
    event_flags: list[EventFlag] = []
    summary_text: str
    keyframe_path: str | None = None

    @model_validator(mode="after")
    def _end_after_start(self) -> Chunk:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        return self

    # Derived fields: always consistent with start/end, written to chunks.json,
    # and ignored when reading back (Pydantic drops unknown keys by default).
    @computed_field
    @property
    def chunk_id(self) -> str:
        return f"{self.video_id}__{self.zone_id}__{int(self.start_sec):05d}_{int(self.end_sec):05d}"

    @computed_field
    @property
    def timestamp_label(self) -> str:
        return fmt_range(self.start_sec, self.end_sec)
