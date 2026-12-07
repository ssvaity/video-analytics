"""Zone geometry: load zones.json and map detections to zones.

A detection is in a zone if its foot point - bottom-centre of the bounding box,
((x1 + x2) / 2, y2) - lies inside (or on the edge of) the zone polygon. The
foot point is where the object meets the ground, so it stays in the right
zone under perspective, unlike the box centre.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

from app.schemas import CameraConfig, ZonesFile


def load_zones(path: str | Path) -> ZonesFile:
    """Read and validate zones.json. Raises on bad shape or invalid polygons."""
    data = json.loads(Path(path).read_text())
    zf = ZonesFile.model_validate(data)
    for cam in zf.cameras:
        ZoneIndex(cam)  # builds polygons; raises on self-intersecting ones
    return zf


def foot_point(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """(x1, y1, x2, y2) -> bottom-centre (x, y)."""
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2, y2)


class ZoneIndex:
    """Polygons for one camera, ready for fast point-in-zone queries."""

    def __init__(self, camera: CameraConfig):
        self.camera_id = camera.camera_id
        self.polygons: dict[str, Polygon] = {}
        for z in camera.zones:
            poly = Polygon(z.polygon)
            if not poly.is_valid:
                raise ValueError(
                    f"{camera.camera_id}/{z.zone_id}: polygon is invalid "
                    f"({shapely.is_valid_reason(poly)}) - check vertex order"
                )
            shapely.prepare(poly)  # speeds up repeated point tests
            self.polygons[z.zone_id] = poly

    def zones_at(self, x: float, y: float) -> list[str]:
        """Zone ids containing one point. Zones may overlap, so 0..n results."""
        return [zid for zid, p in self.polygons.items() if shapely.intersects_xy(p, x, y)]

    def zones_for_bbox(self, bbox: tuple[float, float, float, float]) -> list[str]:
        return self.zones_at(*foot_point(bbox))

    def masks(self, xs: np.ndarray, ys: np.ndarray) -> dict[str, np.ndarray]:
        """Vectorised: for arrays of foot points, a boolean array per zone.

        This is what chunking uses on a whole tracks table at once instead of
        looping row by row.
        """
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        return {zid: shapely.intersects_xy(p, xs, ys) for zid, p in self.polygons.items()}


# --------------------------------------------------------------------------- #
# Editing (dashboard zone tool)
# --------------------------------------------------------------------------- #

def new_zone_id(name: str, taken: set[str]) -> str:
    """Stable, schema-valid id from a display name: "Checkout 2" -> "checkout_2"."""
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "zone"
    cand, n = base, 2
    while cand in taken:
        cand, n = f"{base}_{n}", n + 1
    return cand


def dump_zones(zf: ZonesFile) -> str:
    """zones.json text in the hand-written layout: one line per vertex list, no nulls."""
    def tidy(v):  # 70.0 -> 70, as written by hand
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, dict):
            return {k: tidy(x) for k, x in v.items()}
        if isinstance(v, list):
            return [tidy(x) for x in v]
        return v

    text = json.dumps(tidy(zf.model_dump(mode="json", exclude_none=True)), indent=2)
    pair = r"\[\s*(-?[\d.]+),\s*(-?[\d.]+)\s*\]"
    text = re.sub(pair, r"[\1, \2]", text)  # [x, y] on one line
    text = re.sub(r"\[\s*((?:\[[^\[\]]*\],?\s*)+)\]",  # list of pairs on one line
                  lambda m: "[" + re.sub(r"\],\s*", "], ", m.group(1).strip()) + "]", text)
    text = re.sub(r"\[\s*((?:\"[^\"]*\",?\s*)+)\]",  # short string lists ("classes") on one line
                  lambda m: "[" + re.sub(r",\s*", ", ", m.group(1).strip()) + "]"
                  if len(m.group(0)) < 120 else m.group(0), text)
    text = re.sub(r"\{\s*(\"[^\"]+\": [^{}\[\],\n]+)\s*\}", r"{\1}", text)  # {"dwell_alert_sec": 15}
    return text + "\n"


def replace_camera(path: Path, camera: CameraConfig) -> None:
    """Swap one camera's config inside a zones file, validating the result before writing."""
    zf = load_zones(path)
    if camera.camera_id not in {c.camera_id for c in zf.cameras}:
        raise ValueError(f"camera {camera.camera_id} is not in {path.name}")
    zf.cameras = [camera if c.camera_id == camera.camera_id else c for c in zf.cameras]
    ZoneIndex(camera)  # raises on self-intersecting polygons
    path.write_text(dump_zones(ZonesFile.model_validate(zf.model_dump())))
