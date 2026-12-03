# Video Analytics

Turns fixed-camera CCTV footage into per-zone telemetry: how many people are in
each area, how long they stay, who comes and goes, and when thresholds are
crossed. The output feeds dashboards, alerts and reports, and every number links
back to a timestamp in the video.

**Pipeline:** detect/track → zone telemetry → 15 s windows → dashboard / alerts / reports.

## Pipeline

```
Video -> YOLO26 + BoT-SORT (persistent track_ids)                    -> tracks.parquet
      -> stitch broken tracks, fill short gaps, debounce zone flicker
      -> foot point ((x1+x2)/2, y2) in zones.json polygons (Shapely)
      -> fixed 15 s windows per zone: occupancy, unique visitors,
         entries/exits, dwell, threshold flags, template summary      -> chunks.json
```

Tracking runs once per video and is cached, so zone edits and metric changes
only re-run the cheap chunking step.

### Per-window metrics

| Metric | Meaning |
|---|---|
| `avg_count` / `peak_count` | mean and max people in the zone |
| `unique_visitors` | distinct people seen in the zone during the window |
| `entries` / `exits` | people who entered or left the zone |
| `avg_dwell_sec` / `max_dwell_sec` | how long people stayed |
| `event_flags` | `dwell_alert`, `queue_congestion`, ... from per-zone thresholds |

## Reports

`python -m app.report` writes one report per video to `data.nosync/reports/`, as
Markdown to read and JSON for the dashboard:

- **Zones:** visits, average and peak people (with when), average and longest stay, alerts.
- **Activity:** a sparkline of average people per 15 s window for each zone.
- **Busiest moments:** the top 3 windows by people across all zones.
- **Alerts:** one row per event with exact start, end and duration, e.g.
  `[00:21–00:39] Shop Entrance: someone stayed 17s (limit 15s)`.

Totals come from visits (one continuous stay of one person in one zone), not
from adding up windows, so a 40 s stay counts once rather than in three windows.

## Dashboard

`python -m app.dashboard` serves a one-page dashboard at http://127.0.0.1:8000:

- the video with the zone polygons drawn over it, and a live people count per zone
- zone cards: visits, average and peak people, longest stay, alerts
- a per-second chart of people in each zone, with the 15 s windows as a grid,
  a playhead that follows the video, and a lane of alert bars underneath
- the alert list (the alert happening now is highlighted) and busiest moments

Clicking any timestamp, chart point, alert or busiest moment seeks the video
there. On first start it converts each video to a browser-playable MP4 with
ffmpeg (`brew install ffmpeg`) into `data.nosync/web/`. The page is plain HTML
and JavaScript with no build step.

## Planned outputs

- **Live alerts:** raise dwell and congestion alerts as a stream is processed.
- **Heatmap and zone-to-zone flow** from the stitched tracks.

## Layout

```
app/
  zones.py      # zones.json loading, polygon checks
  tracking.py   # YOLO26 + BoT-SORT -> tracks.parquet
  chunking.py   # stitching, visits, 15 s window metrics, flags, summaries -> chunks.json
  report.py     # per-video report: zone totals, activity, busiest moments, alerts
  dashboard.py  # FastAPI server: report JSON, zone polygons, MP4s
  static/index.html  # dashboard page (plain HTML/JS, inline SVG chart)
  caviar.py     # CAVIAR ground-truth loader + tracking accuracy scores
  schemas.py    # Pydantic models (zone config, Chunk)
config/
  zones.json    # cameras, videos, zone polygons, thresholds
  tracker.yaml  # BoT-SORT settings tuned on CAVIAR
tests/
data.nosync/    # footage, models, tracks, chunks (gitignored, kept out of iCloud)
```

## Usage

```bash
python -m app.tracking      # detect + track every video in zones.json
python -m app.chunking      # build 15 s windows -> data.nosync/chunks/
python -m app.report        # per-video reports -> data.nosync/reports/
python -m app.dashboard     # dashboard at http://127.0.0.1:8000
pytest
```

## Data

Developed on the CAVIAR Lisbon shopping-centre corridor clips (fixed high-angle
CCTV, 384×288, 25 fps, with ground truth). Footage: EC Funded CAVIAR project
(IST 2001 37540), https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/.
