"""CAVIAR ground truth: load the hand-labelled XML and score tracks against it.

Each XML <frame> lists <object id=..> with a <box xc yc w h> (centre + size)
and labels like <situation>shop enter</situation>. We turn that into the same
x1/y1/x2/y2 layout as our tracks table so the two can be compared directly.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

GT_COLUMNS = ["frame", "gt_id", "x1", "y1", "x2", "y2", "situation", "context"]


def load_gt(path: str | Path) -> pd.DataFrame:
    rows = []
    for fr in ET.parse(path).getroot().iter("frame"):
        n = int(fr.get("number"))
        for o in fr.iter("object"):
            b = o.find("box")
            xc, yc, w, h = (float(b.get(k)) for k in ("xc", "yc", "w", "h"))
            sit = o.find(".//situation")
            ctx = o.find(".//context")
            rows.append((n, int(o.get("id")), xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2,
                         sit.text.strip() if sit is not None else "",
                         ctx.text.strip() if ctx is not None else ""))
    return pd.DataFrame(rows, columns=GT_COLUMNS)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


@dataclass
class TrackScore:
    gt_people: int
    track_ids: int
    recall: float  # share of GT boxes matched by a track box
    precision: float  # share of track boxes matching a GT box
    ids_per_person: float  # mean distinct track ids per GT person (1.0 = no fragmentation)
    id_switches: int  # times a GT person's matched track id changed

    def __str__(self) -> str:
        return (f"recall {self.recall:.1%}  precision {self.precision:.1%}  "
                f"ids/person {self.ids_per_person:.2f}  switches {self.id_switches}  "
                f"({self.track_ids} ids for {self.gt_people} people)")


def score_tracks(tracks: pd.DataFrame, gt: pd.DataFrame, iou_thresh: float = 0.4) -> TrackScore:
    """Per frame, match track boxes to GT boxes (Hungarian on IoU) and tally."""
    tp = fn = fp = 0
    ids_seen: dict[int, set[int]] = {}
    last_id: dict[int, int] = {}
    switches = 0
    tr_by_frame = dict(tuple(tracks.groupby("frame")))
    gt_by_frame = dict(tuple(gt.groupby("frame")))
    for f in sorted(set(tr_by_frame) | set(gt_by_frame)):
        g = gt_by_frame.get(f)
        d = tr_by_frame.get(f)
        ng = 0 if g is None else len(g)
        nd = 0 if d is None else len(d)
        if not ng or not nd:
            fn += ng
            fp += nd
            continue
        m = _iou(g[["x1", "y1", "x2", "y2"]].to_numpy(), d[["x1", "y1", "x2", "y2"]].to_numpy())
        r, c = linear_sum_assignment(-m)
        ok = m[r, c] >= iou_thresh
        tp += int(ok.sum())
        fn += ng - int(ok.sum())
        fp += nd - int(ok.sum())
        for gi, di in zip(r[ok], c[ok]):
            pid = int(g["gt_id"].iloc[gi])
            tid = int(d["track_id"].iloc[di])
            ids_seen.setdefault(pid, set()).add(tid)
            if pid in last_id and last_id[pid] != tid:
                switches += 1
            last_id[pid] = tid
    return TrackScore(
        gt_people=gt["gt_id"].nunique(),
        track_ids=tracks["track_id"].nunique(),
        recall=tp / max(tp + fn, 1),
        precision=tp / max(tp + fp, 1),
        ids_per_person=float(np.mean([len(v) for v in ids_seen.values()])) if ids_seen else 0.0,
        id_switches=switches,
    )
