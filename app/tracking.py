"""Stage A, step 1: detect + track objects in each video -> tracks parquet.

Runs YOLO26 with BoT-SORT (config/tracker.yaml) so each person/vehicle keeps a persistent track_id
across frames. Output is one row per (frame, track):

    video_id, camera_id, frame, t_sec, track_id, cls, conf,
    x1, y1, x2, y2, foot_x, foot_y

Zones are deliberately NOT applied here: tracks are the expensive part (GPU
inference), zones are cheap geometry. Keeping them separate means editing
zones.json only re-runs chunking, never YOLO.

Usage:
    python -m app.tracking                      # all cameras/videos in config/zones.json
    python -m app.tracking --video ThreePastShop1cor.mpg --force
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import cv2
import pandas as pd

from app.schemas import CameraConfig
from app.zones import load_zones

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_DIR = ROOT / "data.nosync" / "videos"
TRACKS_DIR = ROOT / "data.nosync" / "tracks"
DEFAULT_ZONES = ROOT / "config" / "zones.json"
MODELS_DIR = ROOT / "data.nosync" / "models"
DEFAULT_MODEL = str(MODELS_DIR / "yolo26s.pt")  # auto-downloaded on first use
DEFAULT_TRACKER = str(ROOT / "config" / "tracker.yaml")  # tuned BoT-SORT, see file

COLUMNS = ["video_id", "camera_id", "frame", "t_sec", "track_id", "cls", "conf",
           "x1", "y1", "x2", "y2", "foot_x", "foot_y"]


def video_id_of(video: str | Path) -> str:
    return Path(video).stem


def tracks_path(video: str | Path) -> Path:
    return TRACKS_DIR / f"{video_id_of(video)}.parquet"


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def track_video(
    video_path: Path,
    camera: CameraConfig,
    model_name: str = DEFAULT_MODEL,
    conf: float = 0.10,  # low so the tracker's second stage gets weak boxes
    imgsz: int = 640,
    device: str | None = None,
    tracker: str = DEFAULT_TRACKER,
    on_frame: Callable[[int], None] | None = None,  # called with each frame index (progress)
) -> pd.DataFrame:
    """Run detection + ByteTrack over one video and return the tracks table."""
    from ultralytics import YOLO  # heavy import, only when actually tracking

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps:
        raise ValueError(f"cannot read fps from {video_path}")

    model = YOLO(model_name)
    name_to_id = {n: i for i, n in model.names.items()}
    missing = [c for c in camera.classes if c not in name_to_id]
    if missing:
        raise ValueError(f"classes not in model: {missing}")
    class_ids = [name_to_id[c] for c in camera.classes]

    rows: list[tuple] = []
    vid = video_id_of(video_path)
    results = model.track(
        source=str(video_path),
        stream=True,  # yields frame by frame instead of holding all in memory
        persist=True,  # keep tracker state between frames
        tracker=str(tracker),  # BoT-SORT/ByteTrack settings
        classes=class_ids,
        conf=conf,
        imgsz=imgsz,
        device=device or pick_device(),
        verbose=False,
    )
    for frame_idx, r in enumerate(results):
        if on_frame:
            on_frame(frame_idx)
        b = r.boxes
        if b is None or b.id is None:  # no confirmed tracks this frame
            continue
        xyxy = b.xyxy.cpu().numpy()
        ids = b.id.int().cpu().numpy()
        clss = b.cls.int().cpu().numpy()
        confs = b.conf.cpu().numpy()
        t = frame_idx / fps
        for (x1, y1, x2, y2), tid, c, p in zip(xyxy, ids, clss, confs):
            rows.append((vid, camera.camera_id, frame_idx, t, int(tid), model.names[int(c)],
                         float(p), float(x1), float(y1), float(x2), float(y2),
                         float((x1 + x2) / 2), float(y2)))

    df = pd.DataFrame(rows, columns=COLUMNS)
    df.attrs["fps"] = fps
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", type=Path, default=DEFAULT_ZONES)
    ap.add_argument("--video", help="only this video filename")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tracker", default=DEFAULT_TRACKER, help="tracker yaml")
    ap.add_argument("--force", action="store_true", help="re-run even if tracks exist")
    args = ap.parse_args()

    zf = load_zones(args.zones)
    TRACKS_DIR.mkdir(parents=True, exist_ok=True)
    for cam in zf.cameras:
        for video in cam.videos:
            if args.video and video != args.video:
                continue
            out = tracks_path(video)
            if out.exists() and not args.force:
                print(f"skip {video} (cached at {out.name})")
                continue
            t0 = time.perf_counter()
            df = track_video(VIDEOS_DIR / video, cam, args.model, args.conf, args.imgsz, tracker=args.tracker)
            df.to_parquet(out, index=False)
            n_frames = df["frame"].max() + 1 if len(df) else 0
            print(f"{video}: {len(df)} rows, {df['track_id'].nunique()} tracks, "
                  f"{n_frames} frames in {time.perf_counter() - t0:.1f}s -> {out.name}")


if __name__ == "__main__":
    main()
