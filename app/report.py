"""Per-video report: zone totals, activity over time, busiest moments, alerts.

Totals come from visits (one continuous stay of one person in one zone), not by
adding up windows: someone standing 40 s in a zone appears in three 15 s windows
but is one visit. Windows are used for the activity strip and busiest moments.

Writes data.nosync/reports/{video_id}.md (to read) and .json (for a dashboard).

Usage:
    python -m app.report                        # every video with cached tracks
    python -m app.report --video ShopAssistant2cor --print
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from app.chunking import Visit, build_chunks, occupancy, video_info, video_visits
from app.schemas import CameraConfig, Chunk, ZoneConfig, fmt_range, fmt_ts
from app.tracking import DEFAULT_ZONES, ROOT, VIDEOS_DIR, tracks_path, video_id_of
from app.zones import load_zones

REPORTS_DIR = ROOT / "data.nosync" / "reports"
TOP_MOMENTS = 3


# --------------------------------------------------------------------------- #
# Report shape
# --------------------------------------------------------------------------- #

class ZoneSummary(BaseModel):
    zone_id: str
    name: str
    visits: int  # continuous stays; one person leaving and returning = 2
    entries: int  # visits that started after the video began
    avg_count: float  # time-averaged people in zone over the whole video
    peak_count: int
    peak_at_sec: float | None  # first moment the peak was reached
    avg_stay_sec: float | None
    longest_stay_sec: float | None
    longest_stay_start_sec: float | None
    alerts: int
    activity: list[float]  # avg_count per window, in time order
    per_sec: list[float]  # avg people in each 1 s slice, for charts that follow the video


class Alert(BaseModel):
    zone_id: str
    zone_name: str
    kind: str  # "dwell_alert" | "queue_congestion"
    start_sec: float
    end_sec: float
    detail: str

    @property
    def label(self) -> str:
        return fmt_range(self.start_sec, self.end_sec)


class Moment(BaseModel):
    start_sec: float
    end_sec: float
    total_avg: float  # avg people across all zones in this window
    by_zone: dict[str, float]  # zone name -> avg_count


class Report(BaseModel):
    video_id: str
    camera_id: str
    duration_sec: float
    window_sec: float
    people: int  # distinct tracked people seen in any zone
    zones: list[ZoneSummary]
    busiest: list[Moment]
    alerts: list[Alert]


# --------------------------------------------------------------------------- #
# Building it
# --------------------------------------------------------------------------- #

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) frame of each run of True values."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0] - 1))


def _zone_alerts(zone: ZoneConfig, visits: list[Visit], occ: np.ndarray, fps: float) -> list[Alert]:
    out: list[Alert] = []
    t = zone.thresholds
    if t.dwell_alert_sec is not None:
        for v in visits:
            stay = (v.end - v.start + 1) / fps
            if stay >= t.dwell_alert_sec:
                still = "" if v.is_exit else " (still there when the video ends)"
                out.append(Alert(
                    zone_id=zone.zone_id, zone_name=zone.name, kind="dwell_alert",
                    start_sec=v.start / fps, end_sec=(v.end + 1) / fps,
                    detail=f"someone stayed {stay:.0f}s (limit {t.dwell_alert_sec:.0f}s){still}",
                ))
    if zone.kind == "queue" and t.max_queue_size is not None:
        for s, e in _runs(occ > t.max_queue_size):
            peak = int(occ[s: e + 1].max())
            out.append(Alert(
                zone_id=zone.zone_id, zone_name=zone.name, kind="queue_congestion",
                start_sec=s / fps, end_sec=(e + 1) / fps,
                detail=f"queue of up to {peak} (limit {t.max_queue_size})",
            ))
    return out


def per_second(occ: np.ndarray, fps: float) -> list[float]:
    n_sec = int(np.ceil(len(occ) / fps))
    return [round(float(occ[int(i * fps): int((i + 1) * fps)].mean()), 2) for i in range(n_sec)]


def _zone_summary(zone: ZoneConfig, visits: list[Visit], occ: np.ndarray, fps: float,
                  windows: list[Chunk], n_alerts: int) -> ZoneSummary:
    stays = [(v.end - v.start + 1) / fps for v in visits]
    longest = int(np.argmax(stays)) if stays else None
    peak = int(occ.max()) if len(occ) else 0
    return ZoneSummary(
        zone_id=zone.zone_id, name=zone.name,
        visits=len(visits),
        entries=sum(v.is_entry for v in visits),
        avg_count=round(float(occ.mean()), 2) if len(occ) else 0.0,
        peak_count=peak,
        peak_at_sec=round(int(np.argmax(occ)) / fps, 2) if peak else None,
        avg_stay_sec=round(float(np.mean(stays)), 1) if stays else None,
        longest_stay_sec=round(stays[longest], 1) if stays else None,
        longest_stay_start_sec=round(visits[longest].start / fps, 2) if stays else None,
        alerts=n_alerts,
        activity=[w.metrics.avg_count for w in windows],
        per_sec=per_second(occ, fps),
    )


def _busiest(chunks: list[Chunk], names: dict[str, str], k: int = TOP_MOMENTS) -> list[Moment]:
    by_time: dict[float, list[Chunk]] = {}
    for c in chunks:
        by_time.setdefault(c.start_sec, []).append(c)
    moments = [
        Moment(start_sec=t, end_sec=cs[0].end_sec,
               total_avg=round(sum(c.metrics.avg_count for c in cs), 2),
               by_zone={names[c.zone_id]: c.metrics.avg_count  # busiest zone first
                        for c in sorted(cs, key=lambda c: -c.metrics.avg_count) if c.metrics.avg_count > 0})
        for t, cs in by_time.items()
    ]
    moments = [m for m in moments if m.total_avg > 0]
    moments.sort(key=lambda m: (-m.total_avg, m.start_sec))  # ties -> earlier first
    return moments[:k]


def build_report(tracks: pd.DataFrame, camera: CameraConfig, video_id: str, fps: float,
                 n_frames: int, window_sec: float = 15.0) -> Report:
    visits = video_visits(tracks, camera, fps, n_frames)
    chunks = build_chunks(tracks, camera, video_id, fps, n_frames, window_sec=window_sec)
    names = {z.zone_id: z.name for z in camera.zones}

    zones, alerts = [], []
    for zone in camera.zones:
        vs = visits[zone.zone_id]
        occ = occupancy(vs, n_frames)
        za = _zone_alerts(zone, vs, occ, fps)
        windows = [c for c in chunks if c.zone_id == zone.zone_id]  # already in time order
        zones.append(_zone_summary(zone, vs, occ, fps, windows, len(za)))
        alerts += za
    alerts.sort(key=lambda a: (a.start_sec, a.zone_id))

    return Report(
        video_id=video_id, camera_id=camera.camera_id,
        duration_sec=round(n_frames / fps, 2), window_sec=window_sec,
        people=len({v.person_id for vs in visits.values() for v in vs}),
        zones=zones, busiest=_busiest(chunks, names), alerts=alerts,
    )


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #

BARS = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], top: float) -> str:
    """One character per window; blank for an empty window, scaled to `top`."""
    if top <= 0:
        return " " * len(values)
    return "".join(" " if v <= 0 else BARS[min(len(BARS) - 1, int(v / top * (len(BARS) - 1) + 0.5))]
                   for v in values)


def _sec(s: float | None) -> str:
    return "–" if s is None else f"{s:.0f}s"


def to_markdown(r: Report) -> str:
    out = [
        f"# Report: {r.video_id}",
        "",
        f"Camera `{r.camera_id}` · {fmt_ts(r.duration_sec)} of footage · "
        f"{r.window_sec:.0f} s windows · {r.people} people tracked",
        "",
        "## Zones",
        "",
        "| Zone | Visits | Avg people | Peak | Avg stay | Longest stay | Alerts |",
        "|---|---:|---:|---|---:|---|---:|",
    ]
    for z in r.zones:
        peak = f"{z.peak_count} at {fmt_ts(z.peak_at_sec)}" if z.peak_at_sec is not None else "0"
        longest = (f"{_sec(z.longest_stay_sec)} from {fmt_ts(z.longest_stay_start_sec)}"
                   if z.longest_stay_sec is not None else "–")
        out.append(f"| {z.name} | {z.visits} | {z.avg_count:.1f} | {peak} | "
                   f"{_sec(z.avg_stay_sec)} | {longest} | {z.alerts} |")

    top = max((v for z in r.zones for v in z.activity), default=0.0)
    width = max(len(z.name) for z in r.zones)
    out += ["", f"## Activity (avg people per {r.window_sec:.0f} s window, █ = {top:.1f})", "", "```"]
    out += [f"{z.name:<{width}}  |{sparkline(z.activity, top)}|" for z in r.zones]
    out += ["```", "", "## Busiest moments", ""]
    if r.busiest:
        for i, m in enumerate(r.busiest, 1):
            parts = ", ".join(f"{n} {v:.1f}" for n, v in m.by_zone.items())
            out.append(f"{i}. [{fmt_range(m.start_sec, m.end_sec)}] {m.total_avg:.1f} people on average ({parts})")
    else:
        out.append("No one was seen.")

    out += ["", "## Alerts", ""]
    if r.alerts:
        out += ["| When | Zone | What |", "|---|---|---|"]
        out += [f"| [{a.label}] | {a.zone_name} | {a.detail} |" for a in r.alerts]
    else:
        out.append("No alerts.")

    out += ["", "_Counts come from automatic tracking. When people overlap or are hidden, "
                "one person can be counted more than once._", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", type=Path, default=DEFAULT_ZONES)
    ap.add_argument("--video", help="video id (file stem); default: all")
    ap.add_argument("--window", type=float, default=15.0)
    ap.add_argument("--print", action="store_true", help="also print the Markdown")
    args = ap.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    for cam in load_zones(args.zones).cameras:
        for video in cam.videos:
            vid = video_id_of(video)
            if args.video and vid != args.video:
                continue
            tp = tracks_path(video)
            if not tp.exists():
                print(f"skip {video}: no tracks (run python -m app.tracking)")
                continue
            fps, n = video_info(VIDEOS_DIR / video)
            report = build_report(pd.read_parquet(tp), cam, vid, fps, n, args.window)
            md = to_markdown(report)
            (REPORTS_DIR / f"{vid}.md").write_text(md)
            (REPORTS_DIR / f"{vid}.json").write_text(report.model_dump_json(indent=1))
            print(f"{video}: {len(report.alerts)} alerts -> {REPORTS_DIR.relative_to(ROOT)}/{vid}.md")
            if args.print:
                print("\n" + md)


if __name__ == "__main__":
    main()
