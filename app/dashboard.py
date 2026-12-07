"""Dashboard server: one page with the video, zone overlay, occupancy chart and alerts.

On start it prepares what the page needs, once per video:
  - a browser-playable MP4 (H.264) converted from the source with ffmpeg
  - the report JSON (built from cached tracks if missing)
Person boxes for the overlay are read from the cached tracks on first request.

Usage:
    python -m app.dashboard            # http://127.0.0.1:8000
    python -m app.dashboard --port 8080
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.chunking import stitch_tracks, video_info
from app.report import REPORTS_DIR, build_report
from app.schemas import CameraConfig
from app.tracking import DEFAULT_ZONES, ROOT, VIDEOS_DIR, tracks_path, video_id_of
from app.zones import ZoneIndex, load_zones

WEB_DIR = ROOT / "data.nosync" / "web"  # browser-ready MP4s
STATIC = Path(__file__).parent / "static"


def to_mp4(src: Path, dst: Path) -> None:
    """MPEG-2 .mpg doesn't play in browsers: re-encode to H.264 with the index at the front
    (faststart) so the player can seek before the whole file has loaded."""
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found: install it (brew install ffmpeg)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-movflags", "+faststart", str(dst)], check=True)


def frame_size(path: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


def boxes(tracks: pd.DataFrame, camera: CameraConfig, fps: float) -> dict:
    """Per-frame person boxes for the live overlay.

    Each box is [person, x1, y1, x2, y2, zone] where person is the stitched id
    (the same people the report counts) and zone is the index of the zone the
    foot point is in, or -1 when outside every zone.
    """
    person_of = stitch_tracks(tracks, fps)
    masks = ZoneIndex(camera).masks(tracks["foot_x"].to_numpy(), tracks["foot_y"].to_numpy())
    zone = np.full(len(tracks), -1)
    for i, z in reversed(list(enumerate(camera.zones))):  # first matching zone wins
        zone[masks[z.zone_id]] = i
    frames: dict[int, list] = {}
    for r, zi in zip(tracks.itertuples(index=False), zone):
        frames.setdefault(int(r.frame), []).append(
            [person_of[r.track_id], round(r.x1), round(r.y1), round(r.x2), round(r.y2), int(zi)])
    return {"fps": fps, "frames": frames}


def prepare(zones_path: Path = DEFAULT_ZONES) -> dict[str, dict]:
    """Make sure every tracked video has an MP4 and a report. Returns the catalog."""
    catalog: dict[str, dict] = {}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    for cam in load_zones(zones_path).cameras:
        for video in cam.videos:
            vid, src = video_id_of(video), VIDEOS_DIR / video
            if not tracks_path(video).exists():
                print(f"skip {video}: no tracks (run python -m app.tracking)")
                continue
            report = REPORTS_DIR / f"{vid}.json"
            if not report.exists():
                print(f"{video}: building report")
                fps, n = video_info(src)
                report.write_text(build_report(pd.read_parquet(tracks_path(video)), cam, vid, fps, n)
                                  .model_dump_json(indent=1))
            mp4 = WEB_DIR / f"{vid}.mp4"
            if not mp4.exists():
                print(f"{video}: converting to MP4")
                to_mp4(src, mp4)
            w, h = frame_size(src)
            catalog[vid] = {"camera": cam, "report": report, "mp4": mp4, "width": w, "height": h,
                            "tracks": tracks_path(video), "fps": video_info(src)[0]}
    return catalog


def create_app(catalog: dict[str, dict]) -> FastAPI:
    app = FastAPI(title="Video Analytics Dashboard")

    def entry(vid: str) -> dict:
        if vid not in catalog:  # also keeps arbitrary paths out of the file routes
            raise HTTPException(404, f"unknown video {vid!r}")
        return catalog[vid]

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/videos")
    def videos() -> list[str]:
        return sorted(catalog)

    @app.get("/api/report/{vid}")
    def report(vid: str) -> FileResponse:
        return FileResponse(entry(vid)["report"], media_type="application/json")

    @app.get("/api/zones/{vid}")
    def zones(vid: str) -> dict:
        e = entry(vid)
        cam: CameraConfig = e["camera"]
        return {"width": e["width"], "height": e["height"],
                "zones": [{"zone_id": z.zone_id, "name": z.name, "polygon": z.polygon} for z in cam.zones]}

    @lru_cache(maxsize=8)
    def boxes_for(vid: str) -> dict:
        e = entry(vid)
        return boxes(pd.read_parquet(e["tracks"]), e["camera"], e["fps"])

    @app.get("/api/boxes/{vid}")
    def person_boxes(vid: str) -> dict:
        entry(vid)  # 404 before touching the cache
        return boxes_for(vid)

    @app.get("/media/{vid}.mp4")
    def media(vid: str) -> FileResponse:
        return FileResponse(entry(vid)["mp4"], media_type="video/mp4")  # supports Range -> seeking

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", type=Path, default=DEFAULT_ZONES)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    import uvicorn

    catalog = prepare(args.zones)
    print(f"{len(catalog)} videos ready -> http://{args.host}:{args.port}")
    uvicorn.run(create_app(catalog), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
