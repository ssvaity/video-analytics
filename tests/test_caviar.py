import pandas as pd

from app.caviar import load_gt, score_tracks

XML = """<?xml version="1.0"?>
<dataset name="t">
  <frame number="0"><objectlist>
    <object id="7"><box xc="50" yc="50" w="20" h="40"/>
      <hypothesislist><hypothesis><context>walking</context><situation>moving</situation></hypothesis></hypothesislist>
    </object>
  </objectlist></frame>
  <frame number="1"><objectlist/></frame>
</dataset>"""


def _tracks(rows):
    return pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2"])


def _gt(rows):
    return pd.DataFrame(rows, columns=["frame", "gt_id", "x1", "y1", "x2", "y2"])


def test_load_gt_converts_centre_to_corners(tmp_path):
    p = tmp_path / "gt.xml"
    p.write_text(XML)
    gt = load_gt(p)
    assert len(gt) == 1
    row = gt.iloc[0]
    assert (row.frame, row.gt_id, row.x1, row.y1, row.x2, row.y2) == (0, 7, 40, 30, 60, 70)
    assert row.situation == "moving"


def test_perfect_tracking():
    gt = _gt([(f, 1, 0, 0, 10, 20) for f in range(5)])
    tr = _tracks([(f, 99, 0, 0, 10, 20) for f in range(5)])
    s = score_tracks(tr, gt)
    assert (s.recall, s.precision, s.ids_per_person, s.id_switches) == (1.0, 1.0, 1.0, 0)


def test_id_switch_and_miss_and_false_box():
    gt = _gt([(f, 1, 0, 0, 10, 20) for f in range(4)])
    tr = _tracks([
        (0, 5, 0, 0, 10, 20),
        (1, 5, 0, 0, 10, 20),
        (2, 6, 0, 0, 10, 20),  # same person, new id -> one switch
        # frame 3: person missed
        (3, 8, 100, 100, 110, 120),  # box where nobody is -> false positive
    ])
    s = score_tracks(tr, gt)
    assert s.id_switches == 1
    assert s.ids_per_person == 2.0
    assert s.recall == 3 / 4
    assert s.precision == 3 / 4
