"""Zone geometry: load zones.json and map detections to zones.

A detection is in a zone if its foot point - bottom-centre of the bounding box,
((x1 + x2) / 2, y2) - lies inside (or on the edge of) the zone polygon. The
foot point is where the object meets the ground, so it stays in the right
zone under perspective, unlike the box centre.
"""

from __future__ import annotations

import json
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
