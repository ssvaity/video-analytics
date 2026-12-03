"""Stage A, step 2: tracks -> per-zone time windows (chunks) with metrics + summaries.

Pipeline for one video:
  1. stitch_tracks   join track fragments that are really one person
  2. densify         fill missed frames between a person's first and last sighting
  3. zone masks      foot point in polygon, per frame, per zone
  4. debounce        drop sub-0.4 s flicker at zone edges
  5. visits          continuous stays of one person in one zone
  6. windows         fixed-length slices -> WindowMetrics, flags, template summary

Usage:
    python -m app.chunking                   # all videos with cached tracks
    python -m app.chunking --window 15
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from app.schemas import CameraConfig, Chunk, EventFlag, WindowMetrics, ZoneConfig, fmt_range
from app.tracking import DEFAULT_ZONES, ROOT, VIDEOS_DIR, tracks_path, video_id_of
from app.zones import ZoneIndex, load_zones

CHUNKS_DIR = ROOT / "data.nosync" / "chunks"


# --------------------------------------------------------------------------- #
# 1. Track stitching
# --------------------------------------------------------------------------- #

def stitch_tracks(
    tracks: pd.DataFrame,
    fps: float,
    max_gap_sec: float = 2.0,
    dist_scale: float = 1.0,
) -> dict[int, int]:
    """Map track_id -> person_id, linking a track that ends to one that starts soon after nearby.

    "Nearby" scales with box height (perspective: far people are small, so a
    fixed pixel radius would be too loose far away and too tight up close).
    Each track links to at most one successor and one predecessor; candidates
    are taken greedily, shortest gap first.
    """
    if tracks.empty:
        return {}
    g = tracks.sort_values("frame").groupby("track_id")
    first, last = g.head(1).set_index("track_id"), g.tail(1).set_index("track_id")
    height = (tracks["y2"] - tracks["y1"]).groupby(tracks["track_id"]).median()

    cands = []
    for a in last.index:
        for b in first.index:
            gap = first.at[b, "frame"] - last.at[a, "frame"]
            if gap <= 0 or gap / fps > max_gap_sec:
                continue
            d = np.hypot(first.at[b, "foot_x"] - last.at[a, "foot_x"], first.at[b, "foot_y"] - last.at[a, "foot_y"])
            if d <= dist_scale * max(height[a], height[b]):
                cands.append((gap, d, a, b))

    succ: dict[int, int] = {}
    pred: dict[int, int] = {}
    for _, _, a, b in sorted(cands):
        if a not in succ and b not in pred:
            succ[a], pred[b] = b, a

    person: dict[int, int] = {}
    for tid in first.index:
        if tid in pred:
            continue  # not a chain head
        cur = tid
        while True:
            person[int(cur)] = int(tid)
            if cur not in succ:
                break
            cur = succ[cur]
    return person


# --------------------------------------------------------------------------- #
# 2-5. Per-person zone occupancy and visits
# --------------------------------------------------------------------------- #

def densify(tracks: pd.DataFrame, person_of: dict[int, int]) -> pd.DataFrame:
    """One row per (person, frame) from first to last sighting; feet interpolated."""
    df = tracks.assign(person_id=tracks["track_id"].map(person_of))
    df = df.groupby(["person_id", "frame"], as_index=False)[["foot_x", "foot_y"]].mean()
    out = []
    for pid, p in df.groupby("person_id"):
        p = p.set_index("frame")[["foot_x", "foot_y"]]
        p = p.reindex(range(p.index.min(), p.index.max() + 1)).interpolate()
        out.append(p.assign(person_id=pid).reset_index())
    if not out:
        return pd.DataFrame(columns=["frame", "foot_x", "foot_y", "person_id"])
    return pd.concat(out, ignore_index=True)


def debounce(flags: np.ndarray, width: int) -> np.ndarray:
    """Centered rolling majority vote; removes in/out flicker shorter than ~width/2."""
    if width <= 1 or len(flags) < width:
        return flags
    s = pd.Series(flags.astype(float)).rolling(width, center=True, min_periods=1).mean()
    return (s >= 0.5).to_numpy()


@dataclass
class Visit:
    person_id: int
    start: int  # first frame in zone
    end: int  # last frame in zone (inclusive)
    is_entry: bool  # came in (not already there when the video started)
    is_exit: bool  # left (not still there when the video ended)


def zone_visits(dense: pd.DataFrame, poly_mask: np.ndarray, last_frame: int, debounce_frames: int) -> list[Visit]:
    visits: list[Visit] = []
    d = dense.assign(inside=poly_mask)
    for pid, p in d.groupby("person_id"):
        frames = p["frame"].to_numpy()
        inside = debounce(p["inside"].to_numpy(), debounce_frames)
        if not inside.any():
            continue
        # run boundaries of consecutive True values
        edges = np.diff(np.concatenate([[0], inside.astype(int), [0]]))
        for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0] - 1):
            start, end = int(frames[s]), int(frames[e])
            visits.append(Visit(int(pid), start, end, is_entry=start > 0, is_exit=end < last_frame))
    return visits


def video_visits(
    tracks: pd.DataFrame,
    camera: CameraConfig,
    fps: float,
    n_frames: int,
    debounce_sec: float = 0.4,
    stitch_gap_sec: float = 2.0,
    stitch_dist_scale: float = 1.0,
) -> dict[str, list[Visit]]:
    """Steps 1-5 for one video: every zone's list of visits."""
    person_of = stitch_tracks(tracks, fps, stitch_gap_sec, stitch_dist_scale)
    dense = densify(tracks, person_of)
    masks = ZoneIndex(camera).masks(dense["foot_x"].to_numpy(), dense["foot_y"].to_numpy())
    deb = max(1, int(round(debounce_sec * fps)) | 1)  # odd width
    return {z.zone_id: zone_visits(dense, masks[z.zone_id], n_frames - 1, deb) for z in camera.zones}


def occupancy(visits: list[Visit], n_frames: int) -> np.ndarray:
    """People in the zone at each frame."""
    occ = np.zeros(n_frames, dtype=int)
    for v in visits:
        occ[v.start: v.end + 1] += 1
    return occ


# --------------------------------------------------------------------------- #
# 6. Windows
# --------------------------------------------------------------------------- #

def _fmt_sec(s: float) -> str:
    return f"{s:.0f}s" if s >= 10 else f"{s:.1f}s"


def summarize(zone: ZoneConfig, start: float, end: float, m: WindowMetrics, flags: list[EventFlag]) -> str:
    """Deterministic template: every number comes straight from the metrics."""
    head = f"[{fmt_range(start, end)}] {zone.name}:"
    if m.peak_count == 0 and m.entries == 0 and m.exits == 0:
        return f"{head} empty, no one present."
    parts = [f"average {m.avg_count:.1f} people (peak {m.peak_count})",
             f"{m.unique_visitors} different {'person' if m.unique_visitors == 1 else 'people'} seen",
             f"{m.entries} entered, {m.exits} left"]
    if m.max_dwell_sec is not None:
        parts.append(f"longest stay {_fmt_sec(m.max_dwell_sec)}")
    text = f"{head} " + "; ".join(parts) + "."
    if "dwell_alert" in flags:
        text += f" Dwell alert: someone stayed over {zone.thresholds.dwell_alert_sec:.0f}s."
    if "queue_congestion" in flags:
        text += f" Queue congestion: more than {zone.thresholds.max_queue_size} waiting."
    return text


def build_chunks(
    tracks: pd.DataFrame,
    camera: CameraConfig,
    video_id: str,
    fps: float,
    n_frames: int,
    window_sec: float = 15.0,
    debounce_sec: float = 0.4,
    stitch_gap_sec: float = 2.0,
    stitch_dist_scale: float = 1.0,
) -> list[Chunk]:
    all_visits = video_visits(tracks, camera, fps, n_frames, debounce_sec, stitch_gap_sec, stitch_dist_scale)

    win = int(round(window_sec * fps))
    chunks: list[Chunk] = []
    for zone in camera.zones:
        visits = all_visits[zone.zone_id]
        occ = occupancy(visits, n_frames)

        for w0 in range(0, n_frames, win):
            w1 = min(w0 + win, n_frames) - 1  # inclusive last frame of window
            seg = occ[w0: w1 + 1]
            here = [v for v in visits if v.start <= w1 and v.end >= w0]
            dwell = [(min(v.end, w1) - v.start + 1) / fps for v in here]
            m = WindowMetrics(
                avg_count=round(float(seg.mean()), 2),
                peak_count=int(seg.max()),
                unique_visitors=len({v.person_id for v in here}),
                entries=sum(1 for v in visits if v.is_entry and w0 <= v.start <= w1),
                exits=sum(1 for v in visits if v.is_exit and w0 <= v.end <= w1),
                avg_dwell_sec=round(float(np.mean(dwell)), 1) if dwell else None,
                max_dwell_sec=round(float(np.max(dwell)), 1) if dwell else None,
            )
            flags: list[EventFlag] = []
            t = zone.thresholds
            if zone.kind == "queue" and t.max_queue_size is not None and m.peak_count > t.max_queue_size:
                flags.append("queue_congestion")
            if t.dwell_alert_sec is not None and m.max_dwell_sec is not None and m.max_dwell_sec >= t.dwell_alert_sec:
                flags.append("dwell_alert")
            start, end = w0 / fps, (w1 + 1) / fps
            chunks.append(Chunk(
                video_id=video_id, camera_id=camera.camera_id, zone_id=zone.zone_id,
                start_sec=round(start, 2), end_sec=round(end, 2), metrics=m, event_flags=flags,
                summary_text=summarize(zone, start, end, m, flags),
            ))
    chunks.sort(key=lambda c: (c.start_sec, c.zone_id))
    return chunks


def video_info(path: Path) -> tuple[float, int]:
    """(fps, frame count). Counts frames by grabbing them: the container's
    CAP_PROP_FRAME_COUNT is wrong for MPEG-2 files like CAVIAR's .mpg."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return fps, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", type=Path, default=DEFAULT_ZONES)
    ap.add_argument("--window", type=float, default=15.0, help="window length in seconds")
    args = ap.parse_args()

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    for cam in load_zones(args.zones).cameras:
        for video in cam.videos:
            tp = tracks_path(video)
            if not tp.exists():
                print(f"skip {video}: no tracks (run python -m app.tracking)")
                continue
            fps, n = video_info(VIDEOS_DIR / video)
            vid = video_id_of(video)
            chunks = build_chunks(pd.read_parquet(tp), cam, vid, fps, n, window_sec=args.window)
            out = CHUNKS_DIR / f"{vid}.json"
            out.write_text(json.dumps([c.model_dump() for c in chunks], indent=1, ensure_ascii=False))
            flagged = sum(1 for c in chunks if c.event_flags)
            print(f"{video}: {len(chunks)} chunks ({flagged} flagged) -> {out.name}")


if __name__ == "__main__":
    main()
