"""The tracking area: live tracking sees only detections inside it."""

from __future__ import annotations

import numpy as np

from yoto.live.sinks import AreaFilter, FrameResult
from yoto.live.view import ViewSink
from yoto.live.zone import Zone, Zones

AREA = Zone.from_dict({"shape": "rect", "points": [[0, 0], [100, 100]]})


class Inner:
    def __init__(self):
        self.got = []
        self.closed = 0
        self.marker = "inner"

    def handle(self, result):
        self.got.append(result)

    def close(self):
        self.closed += 1


def det(x, y):
    return {"center_x": x, "center_y": y, "tag_id": 1}


def box(x, y):
    return {"box_x1": x - 5, "box_y1": y - 5, "box_x2": x + 5, "box_y2": y + 5}


def test_area_filter_drops_outside_rows_and_keeps_logits_aligned():
    inner = Inner()
    f = AreaFilter(inner, lambda: AREA)
    logits = np.array([[1.0], [2.0], [3.0]])
    r = FrameResult(
        0,
        0.0,
        [det(50, 50), det(150, 50)],
        [box(10, 10), box(200, 200), box(90, 90)],
        logits,
    )
    f.handle(r)
    out = inner.got[0]
    assert out.detection_rows == [det(50, 50)]
    assert out.yolo_rows == [box(10, 10), box(90, 90)]
    assert out.clf_logits.tolist() == [[1.0], [3.0]]
    # the original result, which the pickle sink receives, is untouched
    assert len(r.detection_rows) == 2 and len(r.yolo_rows) == 3


def test_no_area_passes_everything_and_forwards_attributes():
    inner = Inner()
    f = AreaFilter(inner, lambda: None)
    r = FrameResult(0, 0.0, [det(500, 500)], [box(500, 500)])
    f.handle(r)
    assert inner.got[0] is r
    assert f.marker == "inner"
    f.close()
    assert inner.closed == 1


class FakeAlert:
    track_zone = AREA
    zones = Zones.from_list(
        [
            {"shape": "rect", "points": [[10, 10], [20, 20]]},
            {"shape": "ellipse", "points": [[40, 40], [60, 60]]},
        ]
    )


def test_view_draws_area_and_every_zone():
    view = ViewSink()
    view.alert = FakeAlert()
    img = np.zeros((120, 120, 3), np.uint8)
    view._draw_zone(img, 1)
    assert tuple(img[0, 50]) == (160, 160, 160)  # area edge, grey
    assert img[10, 15].any() and img[50, 40].any()  # both alert zones


def test_view_highlights_one_zone():
    view = ViewSink()
    view.alert = FakeAlert()
    plain = np.zeros((120, 120, 3), np.uint8)
    view._draw_zone(plain, 1)
    view.highlight_zone = 0
    lit = np.zeros((120, 120, 3), np.uint8)
    view._draw_zone(lit, 1)
    assert lit[8:23, 8:23].astype(bool).sum() > plain[8:23, 8:23].astype(bool).sum()


def test_mismatched_logits_are_dropped_not_misaligned():
    inner = Inner()
    f = AreaFilter(inner, lambda: AREA)
    r = FrameResult(0, 0.0, [], [box(10, 10), box(200, 200)], np.zeros((3, 1)))
    f.handle(r)
    assert inner.got[0].clf_logits is None
