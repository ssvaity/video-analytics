"""Dashboard server: one page with the video, zone overlay, occupancy chart and alerts.

On start it prepares what the page needs, once per video:
  - a browser-playable MP4 (H.264) converted from the source with ffmpeg
  - the report JSON (built from cached tracks if missing)
Person boxes for the overlay are read from the cached tracks on first request.

Videos can also be added from the page ("Add video"): see app/uploads.py.

Usage:
    python -m app.dashboard            # http://127.0.0.1:8000
    python -m app.dashboard --port 8080
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.chunking import stitch_tracks, video_info
from app.report import REPORTS_DIR, build_report
from app.schemas import CameraConfig, ZoneKind
from app.tracking import DEFAULT_ZONES, ROOT, VIDEOS_DIR, track_video, tracks_path, video_id_of
from app.uploads import MAX_BYTES, Job, Uploader, load_uploads, probe
from app.zones import ZoneIndex, load_zones, new_zone_id, replace_camera

WEB_DIR = ROOT / "data.nosync" / "web"  # browser-ready MP4s
UPLOADS_FILE = ROOT / "data.nosync" / "uploads.json"  # cameras added from the page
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


def prepare_video(cam: CameraConfig, video: str, zones_file: Path, job: Job | None = None) -> dict:
    """Report + browser MP4 for one tracked video; returns its catalog entry."""
    src = VIDEOS_DIR / video
    vid = video_id_of(video)
    fps, n = video_info(src)
    report = REPORTS_DIR / f"{vid}.json"
    if not report.exists():
        if job:
            job.stage = "report"
        print(f"{video}: building report")
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report.write_text(build_report(pd.read_parquet(tracks_path(video)), cam, vid, fps, n)
                          .model_dump_json(indent=1))
    mp4 = WEB_DIR / f"{vid}.mp4"
    if not mp4.exists():
        if job:
            job.stage = "converting"
        print(f"{video}: converting to MP4")
        to_mp4(src, mp4)
    w, h = frame_size(src)
    return {"camera": cam, "report": report, "mp4": mp4, "width": w, "height": h,
            "tracks": tracks_path(video), "fps": fps, "n_frames": n, "zones_file": zones_file}


def process_upload(src: Path, cam: CameraConfig, job: Job) -> dict:
    """Full pipeline for an uploaded video: track -> report -> MP4."""
    job.stage = "tracking"
    total = max(probe(src)[3], 1)
    df = track_video(src, cam, on_frame=lambda i: setattr(job, "progress", min(i / total, 1.0)))
    tracks_path(src.name).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(tracks_path(src.name), index=False)
    return prepare_video(cam, src.name, UPLOADS_FILE, job)


def prepare(zones_path: Path = DEFAULT_ZONES, uploads_path: Path = UPLOADS_FILE) -> dict[str, dict]:
    """Make sure every tracked video has an MP4 and a report. Returns the catalog."""
    catalog: dict[str, dict] = {}
    sources = [(zones_path, load_zones(zones_path))]
    if uploads_path.exists():
        sources.append((uploads_path, load_uploads(uploads_path)))
    for path, zf in sources:
        for cam in zf.cameras:
            for video in cam.videos:
                if not tracks_path(video).exists():
                    print(f"skip {video}: no tracks (run python -m app.tracking)")
                    continue
                catalog[video_id_of(video)] = prepare_video(cam, video, path)
    return catalog


class ZoneEdit(BaseModel):
    zone_id: str | None = None  # None = new zone, id made from the name
    name: str = Field(min_length=1, max_length=60)
    kind: ZoneKind = "area"
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=100)
    dwell_alert_sec: float | None = Field(default=None, gt=0)
    max_queue_size: int | None = Field(default=None, ge=1)


class ZonesEdit(BaseModel):
    zones: list[ZoneEdit] = Field(min_length=1, max_length=8)  # 8 = colours in the palette


def create_app(catalog: dict[str, dict], uploader: Uploader | None = None) -> FastAPI:
    """`uploader` turns on POST /api/upload and GET /api/jobs (off in read-only use)."""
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
                "zones": [{"zone_id": z.zone_id, "name": z.name, "kind": z.kind, "polygon": z.polygon,
                           "dwell_alert_sec": z.thresholds.dwell_alert_sec,
                           "max_queue_size": z.thresholds.max_queue_size} for z in cam.zones],
                "shared_with": sorted(v for v, x in catalog.items() if x["camera"].camera_id == cam.camera_id)}

    @lru_cache(maxsize=8)
    def boxes_for(vid: str) -> dict:
        e = entry(vid)
        return boxes(pd.read_parquet(e["tracks"]), e["camera"], e["fps"])

    @app.get("/api/boxes/{vid}")
    def person_boxes(vid: str) -> dict:
        entry(vid)  # 404 before touching the cache
        return boxes_for(vid)

    @app.put("/api/zones/{vid}")
    def save_zones(vid: str, body: ZonesEdit) -> dict:
        """Replace the zones of this video's camera (all its videos), then rebuild their reports.

        Zones belong to the camera, not the video: the CAVIAR clips share one
        camera, so editing zones on one of them changes all five.
        """
        e = entry(vid)
        cam: CameraConfig = e["camera"]
        if not e.get("zones_file"):
            raise HTTPException(400, "this video's zones can't be edited")
        taken = {z.zone_id for z in body.zones if z.zone_id}
        zones = []
        for z in body.zones:
            zid = z.zone_id or new_zone_id(z.name, taken)
            taken.add(zid)
            zones.append({"zone_id": zid, "name": z.name.strip(), "kind": z.kind,
                          "polygon": [(round(x), round(y)) for x, y in z.polygon],
                          "thresholds": {"dwell_alert_sec": z.dwell_alert_sec, "max_queue_size": z.max_queue_size}})
        try:
            new_cam = cam.model_copy(update={"zones": CameraConfig.model_validate(
                {**cam.model_dump(), "zones": zones}).zones})
            replace_camera(e["zones_file"], new_cam)
        except ValueError as err:  # pydantic ValidationError and invalid polygons are ValueErrors
            raise HTTPException(400, str(err))
        for other in [v for v, x in catalog.items() if x["camera"].camera_id == cam.camera_id]:
            x = catalog[other]
            x["camera"] = new_cam
            x["report"].write_text(build_report(pd.read_parquet(x["tracks"]), new_cam, other, x["fps"], x["n_frames"])
                                   .model_dump_json(indent=1))
        boxes_for.cache_clear()  # box colours depend on zones
        return {"zones": [z.model_dump() for z in new_cam.zones]}

    @app.get("/media/{vid}.mp4")
    def media(vid: str) -> FileResponse:
        return FileResponse(entry(vid)["mp4"], media_type="video/mp4")  # supports Range -> seeking

    @app.post("/api/upload")
    async def upload(request: Request, filename: str) -> dict:
        """Raw request body = the video file (streamed to disk, no multipart parsing)."""
        if uploader is None:
            raise HTTPException(404, "uploads are disabled")
        try:
            path = uploader.reserve(filename)
        except ValueError as e:
            raise HTTPException(400, str(e))
        try:
            size = 0
            with path.open("wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, f"file is larger than {MAX_BYTES // 1024**3} GB")
                    f.write(chunk)
            if size == 0:
                raise HTTPException(400, "empty file")
            return asdict(uploader.submit(path))
        except ValueError as e:
            raise HTTPException(400, f"{filename}: {e}")
        except BaseException:
            path.unlink(missing_ok=True)  # don't leave half-written files behind
            raise

    @app.get("/api/jobs")
    def jobs() -> list[dict]:
        return uploader.status() if uploader else []

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", type=Path, default=DEFAULT_ZONES)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    import uvicorn

    catalog = prepare(args.zones)
    uploader = Uploader(catalog, VIDEOS_DIR, UPLOADS_FILE, process_upload)
    print(f"{len(catalog)} videos ready -> http://{args.host}:{args.port}")
    uvicorn.run(create_app(catalog, uploader), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
