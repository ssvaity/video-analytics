"""Videos added from the dashboard: save, queue, process, remember.

An upload goes through the same pipeline as the bundled clips (track -> report ->
browser MP4), one job at a time on a background thread so the GPU is never shared.

A new camera view has no hand-drawn zones yet, so each upload gets its own camera
with one zone covering the whole frame. That is enough for counts, the chart and
the person boxes; real zones can be added to data.nosync/uploads.json later
(then delete the video's report JSON so it is rebuilt).

Uploaded cameras live in data.nosync/uploads.json (same format as config/zones.json)
so they survive restarts without touching the hand-written, versioned config.
"""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from queue import Queue
from typing import Callable

import cv2

from app.schemas import CameraConfig, ZonesFile

ALLOWED_EXT = {".mp4", ".mov", ".m4v", ".mpg", ".mpeg", ".avi", ".mkv", ".webm"}
MAX_BYTES = 2 * 1024**3  # 2 GB


@dataclass
class Job:
    id: str
    video: str  # filename under the videos dir
    stage: str = "queued"  # queued | tracking | report | converting | done | error
    progress: float = 0.0  # 0-1 within the current stage (tracking only)
    error: str | None = None
    video_id: str = field(init=False)

    def __post_init__(self) -> None:
        self.video_id = Path(self.video).stem


def safe_filename(name: str, taken: set[str]) -> str:
    """Filesystem- and URL-safe name with a unique stem (stems are video ids)."""
    p = Path(name)
    ext = p.suffix.lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"unsupported file type {ext or '(none)'}; use one of {', '.join(sorted(ALLOWED_EXT))}")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem).strip("_-")[:60] or "video"
    cand, n = stem, 2
    while cand.lower() in taken:
        cand, n = f"{stem}_{n}", n + 1
    return cand + ext


def probe(path: Path) -> tuple[int, int, float, int]:
    """(width, height, fps, approx frames); raises if OpenCV cannot decode it."""
    cap = cv2.VideoCapture(str(path))
    try:
        ok, _ = cap.read()
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not ok or not w or not h or not fps:
        raise ValueError("not a readable video")
    return w, h, fps, n


def whole_frame_camera(video: str, width: int, height: int) -> CameraConfig:
    cam_id = "upload_" + re.sub(r"[^a-z0-9_]+", "_", Path(video).stem.lower()).strip("_")
    return CameraConfig(camera_id=cam_id, videos=[video], zones=[{
        "zone_id": "whole_frame", "name": "Whole frame",
        "polygon": [(0, 0), (width, 0), (width, height), (0, height)],
    }])


def load_uploads(path: Path) -> ZonesFile:
    return ZonesFile.model_validate_json(path.read_text()) if path.exists() else ZonesFile(cameras=[])


class Uploader:
    """Saves uploads and runs `process(video_path, camera, job) -> catalog entry` on one worker."""

    def __init__(self, catalog: dict[str, dict], videos_dir: Path, uploads_file: Path,
                 process: Callable[[Path, CameraConfig, Job], dict]):
        self.catalog, self.videos_dir, self.uploads_file, self.process = catalog, videos_dir, uploads_file, process
        self.jobs: dict[str, Job] = {}
        self._queue: Queue[tuple[Job, CameraConfig]] = Queue()
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    def reserve(self, filename: str) -> Path:
        """Pick the final path for an upload (validates the extension)."""
        with self._lock:
            taken = {p.stem.lower() for p in self.videos_dir.iterdir()} | {v.lower() for v in self.catalog}
            taken |= {j.video_id.lower() for j in self.jobs.values()}
            name = safe_filename(filename, taken)
            path = self.videos_dir / name
            path.touch()  # claim the name before the body arrives
            return path

    def submit(self, path: Path) -> Job:
        """Validate the saved file and queue it. Deletes the file if it isn't a video."""
        try:
            w, h, _, _ = probe(path)
        except ValueError:
            path.unlink(missing_ok=True)
            raise
        job = Job(id=uuid.uuid4().hex[:12], video=path.name)
        with self._lock:
            self.jobs[job.id] = job
        self._queue.put((job, whole_frame_camera(path.name, w, h)))
        return job

    def status(self) -> list[dict]:
        return [asdict(j) for j in self.jobs.values()]

    def _remember(self, cam: CameraConfig) -> None:
        with self._lock:
            uf = load_uploads(self.uploads_file)
            uf.cameras = [c for c in uf.cameras if c.camera_id != cam.camera_id] + [cam]
            self.uploads_file.parent.mkdir(parents=True, exist_ok=True)
            self.uploads_file.write_text(uf.model_dump_json(indent=2))

    def _worker(self) -> None:
        while True:
            job, cam = self._queue.get()
            try:
                entry = self.process(self.videos_dir / job.video, cam, job)
                self._remember(cam)
                self.catalog[job.video_id] = entry
                job.stage, job.progress = "done", 1.0
            except Exception as e:  # report any failure to the page instead of killing the worker
                job.stage, job.error = "error", f"{type(e).__name__}: {e}"
