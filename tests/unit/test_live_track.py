"""The live track estimator: what it reports when decoding falters."""

from __future__ import annotations

import logging

import numpy as np

from yoto.constants import COL_CENTER_X, COL_CENTER_Y
from yoto.live.sinks import FrameResult
from yoto.live.track import TRACK_DEFAULTS, TrackEstimator


import pytest


@pytest.fixture(autouse=True)
def _colony_floor_of_one(monkeypatch):
    """Most tests here start a tag with a few decodes; the colony floor
    (LIVE_COLONY_MIN_DECODES) gets its own tests, which set it back."""
    import yoto.live.track as tr

    monkeypatch.setattr(tr, "LIVE_COLONY_MIN_DECODES", 1)


def _cfg(**over):
    return TRACK_DEFAULTS._replace(**over)


def _frame(number, timestamp, decoded=(), yolo=()):
    """Build a FrameResult from (tag_id, x, y) and (x, y) tuples."""
    detection_rows = [
        {"frame": number, "tag_id": tag, COL_CENTER_X: x, COL_CENTER_Y: y}
        for tag, x, y in decoded
    ]
    yolo_rows = [
        {
            "frame": number,
            "box_x1": x - 10.0,
            "box_y1": y - 10.0,
            "box_x2": x + 10.0,
            "box_y2": y + 10.0,
            COL_CENTER_X: x,
            COL_CENTER_Y: y,
            "confidence": 0.9,
            "decoded": decoded_flag,
            "tag_id": -1,
        }
        for x, y, decoded_flag in yolo
    ]
    return FrameResult(number, timestamp, detection_rows, yolo_rows)


def test_a_decoded_tag_is_reported_as_decoded_with_no_age():
    est = TrackEstimator(lambda: _cfg(fill=False))
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))

    got = est.positions(100.0)
    assert set(got) == {"7"}
    assert got["7"].source == "decoded"
    assert got["7"].age_s == 0.0
    assert (got["7"].x, got["7"].y) == (50.0, 60.0)


def test_a_stationary_tag_that_stops_decoding_does_not_drift():
    # Three decodes at the same place: the velocity fit must come out at
    # zero, so the prediction sits exactly where the tag was.
    est = TrackEstimator(lambda: _cfg(fill=False))
    for i in range(3):
        est.handle(_frame(i, 100.0 + i * 0.2, decoded=[(7, 50.0, 60.0)]))
    est.handle(_frame(3, 100.6, decoded=[]))

    got = est.positions(100.6)
    assert got["7"].source == "predicted"
    assert abs(got["7"].x - 50.0) < 1e-6
    assert abs(got["7"].y - 60.0) < 1e-6
    assert abs(got["7"].age_s - 0.2) < 1e-6


def test_a_moving_tag_is_extrapolated_along_its_recent_velocity():
    # 10 px per 0.2 s = 50 px/s in x. One frame later it should be at 80.
    est = TrackEstimator(lambda: _cfg(fill=False))
    for i, x in enumerate((50.0, 60.0, 70.0)):
        est.handle(_frame(i, 100.0 + i * 0.2, decoded=[(7, x, 60.0)]))
    est.handle(_frame(3, 100.6, decoded=[]))

    got = est.positions(100.6)
    assert got["7"].source == "predicted"
    # The motion fill's velocity (alpha-beta, from 0) is 7.5 px/frame
    # after three decodes 10 px apart: forward, not past the last step.
    assert 75.0 < got["7"].x <= 80.0
    assert abs(got["7"].y - 60.0) < 1e-3


def test_fewer_than_two_decodes_means_no_velocity_and_no_extrapolation():
    est = TrackEstimator(lambda: _cfg(fill=False))
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))
    est.handle(_frame(1, 100.2, decoded=[]))

    got = est.positions(100.2)
    assert got["7"].source == "predicted"
    assert (got["7"].x, got["7"].y) == (50.0, 60.0)


def test_the_speed_clamp_bounds_a_bad_decode():
    # A misdecode 5000 px away sets an absurd velocity; the clamp must
    # keep the prediction within max_speed * elapsed of the anchor.
    est = TrackEstimator(lambda: _cfg(fill=False, max_speed=100.0))
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))
    est.handle(_frame(1, 100.2, decoded=[(7, 5050.0, 60.0)]))
    est.handle(_frame(2, 100.4, decoded=[]))

    got = est.positions(100.4)
    # Anchor is the last decode (5050, 60); 0.2 s at 100 px/s is 20 px.
    assert got["7"].source == "predicted"
    assert abs(got["7"].x - 5050.0) <= 20.0 + 1e-6


def test_a_tag_leaves_the_mapping_at_the_horizon():
    est = TrackEstimator(lambda: _cfg(fill=False, horizon_s=0.5))
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))
    est.handle(_frame(1, 100.4, decoded=[]))
    assert "7" in est.positions(100.4)

    est.handle(_frame(2, 100.7, decoded=[]))
    assert est.positions(100.7) == {}


def test_a_tag_that_reappears_after_a_long_absence_resumes_cleanly():
    # It must not carry a velocity across the absence: the first decode
    # back is reported as decoded, at its own position, and the motion
    # fill (like clean's) starts a fresh velocity after MOTION_MATURITY
    # frames unseen.
    est = TrackEstimator(lambda: _cfg(fill=False, horizon_s=0.5))
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))
    est.handle(_frame(1, 100.1, decoded=[]))
    est.handle(_frame(30, 103.0, decoded=[]))
    assert est.positions(103.0) == {}

    est.handle(_frame(31, 103.1, decoded=[(7, 900.0, 900.0)]))
    got = est.positions(103.1)
    assert got["7"].source == "decoded"
    assert (got["7"].x, got["7"].y) == (900.0, 900.0)

    est.handle(_frame(32, 103.2, decoded=[]))
    after = est.positions(103.2)
    assert abs(after["7"].x - 900.0) < 1e-6, "velocity leaked across the gap"


def test_a_healthy_track_is_never_degraded():
    # Decoded on every frame: the estimate must equal the decode exactly.
    est = TrackEstimator(lambda: _cfg(fill=False))
    for i in range(10):
        x = 50.0 + i * 7.0
        est.handle(_frame(i, 100.0 + i * 0.2, decoded=[(7, x, 60.0)]))
        got = est.positions(100.0 + i * 0.2)
        assert got["7"].source == "decoded"
        assert (got["7"].x, got["7"].y) == (x, 60.0)


def test_a_failing_frame_never_raises():
    est = TrackEstimator(lambda: _cfg(fill=False))
    broken = FrameResult(0, 100.0, [{"tag_id": None}], [])
    est.handle(broken)  # must not raise
    assert est.positions(100.0) == {}


def test_a_frame_that_actually_raises_is_caught_and_counted():
    # Unlike the case above, ``tag_id: None`` skips before the try body
    # can fail, so the ``except`` in ``handle`` has never actually run.
    # A non-numeric timestamp reaches ``float(result.timestamp)`` and
    # raises for real.
    est = TrackEstimator(lambda: _cfg(fill=False))
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))

    broken = FrameResult(1, "not-a-float", [], [])
    est.handle(broken)  # must not raise

    assert est.frame_errors == 1
    # The prior frame's state is untouched: the failing frame never got
    # far enough to clear ``_observed`` or age anything.
    assert est.positions(100.0)["7"].source == "decoded"


def _corners(x, y, side=20.0):
    """The eight flat corner columns for a square tag centred at (x, y)."""
    from yoto.constants import CORNER_COLS

    half = side / 2.0
    pts = [
        (x - half, y + half),
        (x + half, y + half),
        (x + half, y - half),
        (x - half, y - half),
    ]
    flat = [v for pt in pts for v in pt]
    return dict(zip(CORNER_COLS, flat))


def _decoded_frame(number, timestamp, tag, x, y, side=20.0):
    """A frame whose single decode carries corners, so a radius exists."""
    row = {
        "frame": number,
        "tag_id": tag,
        COL_CENTER_X: x,
        COL_CENTER_Y: y,
        **_corners(x, y, side),
    }
    return FrameResult(number, timestamp, [row], [])


def _seed(est, tag=7, x=50.0, y=60.0, side=20.0):
    """Three decodes, so there is a radius and a velocity. Returns (t, x)."""
    for i in range(3):
        est.handle(_decoded_frame(i, 100.0 + i * 0.2, tag, x, y, side))
    return 100.4


def test_an_undecoded_box_beside_a_tag_is_filled_not_predicted():
    est = TrackEstimator(lambda: _cfg())
    _seed(est)
    # An undecoded box 12 px away: inside 20 * 2.0 = 40 px.
    est.handle(_frame(3, 100.6, decoded=[], yolo=[(62.0, 60.0, False)]))

    got = est.positions(100.6)
    assert got["7"].source == "yolo"
    assert (got["7"].x, got["7"].y) == (62.0, 60.0)
    assert got["7"].age_s == 0.0


def test_a_decoded_box_is_never_a_fill_candidate():
    est = TrackEstimator(lambda: _cfg())
    _seed(est)
    est.handle(_frame(3, 100.6, decoded=[], yolo=[(62.0, 60.0, True)]))

    assert est.positions(100.6)["7"].source == "predicted"


def test_a_box_outside_the_radius_is_not_filled():
    est = TrackEstimator(lambda: _cfg())
    _seed(est)
    # 200 px away, the gate is 2 tag sides (40 px).
    est.handle(_frame(3, 100.6, decoded=[], yolo=[(250.0, 60.0, False)]))

    assert est.positions(100.6)["7"].source == "predicted"


def test_with_no_decoded_corners_yet_nothing_is_filled():
    # No corners means no measured tag size, so no radius to search in.
    est = TrackEstimator(lambda: _cfg())
    for i in range(3):
        est.handle(_frame(i, 100.0 + i * 0.2, decoded=[(7, 50.0, 60.0)]))
    est.handle(_frame(3, 100.6, decoded=[], yolo=[(51.0, 60.0, False)]))

    assert est.median_tag_side_px is None
    assert est.positions(100.6)["7"].source == "predicted"


def test_one_box_contested_by_two_tags_goes_to_the_nearer_one():
    est = TrackEstimator(lambda: _cfg())
    for i in range(3):
        t = 100.0 + i * 0.2
        rows = [
            {
                "frame": i,
                "tag_id": 7,
                COL_CENTER_X: 100.0,
                COL_CENTER_Y: 60.0,
                **_corners(100.0, 60.0),
            },
            {
                "frame": i,
                "tag_id": 8,
                COL_CENTER_X: 130.0,
                COL_CENTER_Y: 60.0,
                **_corners(130.0, 60.0),
            },
        ]
        est.handle(FrameResult(i, t, rows, []))

    # One box at 105: 5 px from tag 7, 25 px from tag 8. Both are inside
    # the 40 px radius, so this is a genuine contest.
    est.handle(_frame(3, 100.6, decoded=[], yolo=[(105.0, 60.0, False)]))

    got = est.positions(100.6)
    assert got["7"].source == "yolo"
    assert (got["7"].x, got["7"].y) == (105.0, 60.0)
    assert got["8"].source == "predicted", "a box may be claimed once"


def test_a_decode_mid_chain_then_fills_go_on():
    est = TrackEstimator(lambda: _cfg())
    _seed(est)
    est.handle(_frame(3, 100.6, yolo=[(60.0, 60.0, False)]))
    est.handle(_frame(4, 100.8, yolo=[(70.0, 60.0, False)]))
    assert est.positions(100.8)["7"].source == "yolo"

    # A real decode arrives at the chain's head.
    est.handle(_decoded_frame(5, 101.0, 7, 70.0, 60.0))
    assert est.positions(101.0)["7"].source == "decoded"

    kinds = []
    for step in range(3):
        x = 75.0 + step * 2.0
        est.handle(_frame(6 + step, 101.2 + step * 0.2, yolo=[(x, 60.0, False)]))
        kinds.append(est.positions(101.2 + step * 0.2)["7"].source)
    assert kinds == ["yolo", "yolo", "yolo"]


def test_a_filled_tag_stays_in_the_mapping_past_the_horizon():
    est = TrackEstimator(lambda: _cfg(horizon_s=0.3))
    _seed(est)
    for step in range(4):
        x = 55.0 + step * 2.0
        est.handle(_frame(3 + step, 100.6 + step * 0.2, yolo=[(x, 60.0, False)]))

    # 0.8 s past the last decode, well beyond the 0.3 s horizon.
    got = est.positions(101.2)
    assert got["7"].source == "yolo"


def test_fill_can_be_turned_off_entirely():
    est = TrackEstimator(lambda: _cfg(fill=False))
    _seed(est)
    est.handle(_frame(3, 100.6, yolo=[(52.0, 60.0, False)]))

    assert est.positions(100.6)["7"].source == "predicted"


def test_a_box_near_a_long_gone_tag_does_not_resurrect_it():
    # A chain may only START on a tag that is still live.  A tag whose
    # chain ended (or never started) and whose horizon expired long ago
    # must not be revived by an undecoded box landing near where it was
    # last seen — that box almost certainly belongs to a different ant.
    est = TrackEstimator(lambda: _cfg(horizon_s=0.5))
    _seed(est)  # decodes at (50.0, 60.0), last one at t=100.4

    # Well past the horizon: the tag has already left the mapping.
    est.handle(_frame(3, 1000.0, decoded=[], yolo=[]))
    assert est.positions(1000.0) == {}

    # An undecoded box appears close to tag 7's last known position.
    est.handle(_frame(4, 1000.0, yolo=[(70.0, 60.0, False)]))
    assert est.positions(1000.0) == {}

    # And it must not chain on across subsequent frames either.
    est.handle(_frame(5, 1000.2, yolo=[(72.0, 60.0, False)]))
    assert est.positions(1000.2) == {}


def test_positions_at_a_far_future_now_does_not_report_a_stale_decode():
    # ``self._observed`` is only fresh as of the frame it came from.  A
    # caller asking about a later moment (a stalled detection thread, a
    # loop polling its own clock) must not be told a tag decoded ages
    # ago is still fresh.
    est = TrackEstimator(lambda: _cfg(fill=False))
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))

    assert est.positions(100.0)["7"].source == "decoded"
    assert est.positions(1_000_000.0) == {}


def test_frame_clock_in_plausible_seconds_warns_nothing(caplog):
    est = TrackEstimator(lambda: _cfg(fill=False))
    with caplog.at_level(logging.WARNING, logger="yoto.live.track"):
        for i in range(25):
            est.handle(_frame(i, 100.0 + i * 0.2, decoded=[]))
    assert not any("timestamp" in r.message.lower() for r in caplog.records)


def test_frame_clock_in_implausible_units_warns_exactly_once(caplog):
    # A device timebase or nanosecond clock produces intervals far
    # outside a plausible per-frame gap in seconds.
    est = TrackEstimator(lambda: _cfg(fill=False))
    with caplog.at_level(logging.WARNING, logger="yoto.live.track"):
        for i in range(25):
            est.handle(_frame(i, 1_000_000_000.0 + i * 2_000_000.0, decoded=[]))
    warnings = [r for r in caplog.records if "timestamp" in r.message.lower()]
    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# One switch for the whole estimate
# ---------------------------------------------------------------------------


def test_no_interpolation_reports_only_this_frames_decodes():
    est = TrackEstimator(lambda: _cfg(no_interpolation=True))
    _seed(est)  # three decodes, so a velocity and a radius both exist

    # A box right beside the tag would normally be filled.
    est.handle(_frame(3, 100.6, yolo=[(55.0, 60.0, False)]))
    assert est.positions(100.6) == {}, "nothing is filled or extrapolated"

    # A real decode is still reported, and as decoded.
    est.handle(_decoded_frame(4, 100.8, 7, 70.0, 60.0))
    got = est.positions(100.8)
    assert got["7"].source == "decoded"
    assert (got["7"].x, got["7"].y) == (70.0, 60.0)
    assert got["7"].age_s == 0.0


def test_no_interpolation_does_not_let_a_decode_outlive_its_frame():
    # The point of the switch is that nothing is inferred, which includes
    # not carrying a stale decode forward into a later moment.
    est = TrackEstimator(lambda: _cfg(no_interpolation=True))
    est.handle(_decoded_frame(0, 100.0, 7, 50.0, 60.0))
    assert "7" in est.positions(100.0)
    assert est.positions(100.4) == {}


def test_no_interpolation_accumulates_no_chain_state():
    # Switching the estimate back on mid-run must not resume from anchors
    # laid down while it was off.
    state = {"off": True}
    est = TrackEstimator(lambda: _cfg(no_interpolation=state["off"]))
    _seed(est)
    for step in range(5):
        est.handle(_frame(3 + step, 100.6 + step * 0.2, yolo=[(55.0, 60.0, False)]))
    assert est._stepper is None, "motion state was built while switched off"
    state["off"] = False
    est.handle(_frame(8, 101.6, yolo=[(55.0, 60.0, False)]))
    assert est.positions(101.6) == {}, "resumed from anchors laid down while off"


def test_the_switch_beats_the_individual_knobs():
    # Set so that filling and extrapolation would both otherwise happen.
    est = TrackEstimator(lambda: _cfg(no_interpolation=True, fill=True, horizon_s=5.0))
    _seed(est)
    est.handle(_frame(3, 100.6, yolo=[(55.0, 60.0, False)]))
    assert est.positions(100.6) == {}


def test_without_the_switch_nothing_changes():
    # The default must leave the estimator exactly as it was.
    from yoto.live.track import TRACK_DEFAULTS

    assert TRACK_DEFAULTS.no_interpolation is False

    est = TrackEstimator(lambda: _cfg())
    _seed(est)
    est.handle(_frame(3, 100.6, yolo=[(55.0, 60.0, False)]))
    assert est.positions(100.6)["7"].source == "yolo"


def _two_tag_seed(est, xs=(100.0, 130.0)):
    for i in range(3):
        rows = [
            {
                "frame": i,
                "tag_id": tag,
                COL_CENTER_X: x,
                COL_CENTER_Y: 100.0,
                **_corners(x, 100.0),
            }
            for tag, x in zip((1, 2), xs)
        ]
        est.handle(FrameResult(i, 100.0 + i * 0.04, rows, []))
    return 100.0 + 2 * 0.04


def test_lone_fill_is_unambiguous_and_carries_box_conf():
    est = TrackEstimator(lambda: _cfg())
    for i in range(3):
        est.handle(_decoded_frame(i, i * 0.04, 1, 100.0, 100.0))
    frame = _frame(3, 0.12, yolo=[(102.0, 100.0, False)])
    frame.yolo_rows[0]["confidence"] = 0.8
    est.handle(frame)

    got = est.positions()["1"]
    assert got.source == "yolo"
    assert got.unambiguous is True
    assert got.box_conf == 0.8


def test_two_boxes_near_one_tag_is_ambiguous():
    est = TrackEstimator(lambda: _cfg())
    for i in range(3):
        est.handle(_decoded_frame(i, i * 0.04, 1, 100.0, 100.0))
    est.handle(_frame(3, 0.12, yolo=[(102.0, 100.0, False), (98.0, 100.0, False)]))

    got = est.positions()["1"]
    assert got.source == "yolo"
    assert got.unambiguous is False


def test_one_box_between_two_tags_is_ambiguous():
    est = TrackEstimator(lambda: _cfg())
    t = _two_tag_seed(est)
    est.handle(_frame(3, t + 0.04, yolo=[(115.0, 100.0, False)]))

    got = est.positions()
    filled = [p for p in got.values() if p.source == "yolo"]
    assert len(filled) == 1
    assert filled[0].unambiguous is False


def test_decoded_and_predicted_keep_default_facts():
    est = TrackEstimator(lambda: _cfg())
    for i in range(3):
        est.handle(_decoded_frame(i, i * 0.04, 1, 100.0, 100.0))
    assert est.positions()["1"].unambiguous is False
    assert est.positions()["1"].box_conf is None
    est.handle(_frame(3, 0.12))
    got = est.positions()["1"]
    assert got.source == "predicted"
    assert got.unambiguous is False and got.box_conf is None


# ---------------------------------------------------------------------------
# The shared motion fill
# ---------------------------------------------------------------------------


def _walk(est, frames, start=0, x0=50.0, dx=8.0, t0=100.0, dt=0.1):
    """Decode tag 7 walking +dx px/frame for *frames* frames."""
    for k in range(frames):
        i = start + k
        est.handle(_decoded_frame(i, t0 + i * dt, 7, x0 + dx * i, 60.0))


def test_fill_follows_moving_ant_past_ten_frames():
    est = TrackEstimator(lambda: _cfg(horizon_s=0.5))
    _walk(est, 20)
    kinds = []
    for i in range(20, 45):
        est.handle(_frame(i, 100.0 + i * 0.1, yolo=[(50.0 + 8.0 * i, 60.0, False)]))
        kinds.append(est.positions(100.0 + i * 0.1)["7"].source)
    assert kinds == ["yolo"] * 25


def test_still_ant_box_not_stolen():
    est = TrackEstimator(lambda: _cfg())
    # Tag 1 sits still at (100, 100) and keeps decoding; tag 2 was at
    # (125, 100) and is lost.  The only box is on tag 1's spot.
    for i in range(3):
        rows = [
            {
                "frame": i,
                "tag_id": t,
                COL_CENTER_X: x,
                COL_CENTER_Y: 100.0,
                **_corners(x, 100.0),
            }
            for t, x in ((1, 100.0), (2, 125.0))
        ]
        est.handle(FrameResult(i, i * 0.1, rows, []))
    row = {
        "frame": 3,
        "tag_id": 1,
        COL_CENTER_X: 100.0,
        COL_CENTER_Y: 100.0,
        **_corners(100.0, 100.0),
    }
    frame = _frame(3, 0.3, yolo=[(101.0, 100.0, False)])
    est.handle(FrameResult(3, 0.3, [row], frame.yolo_rows))
    assert est.positions(0.3)["2"].source == "predicted"


def test_dropped_frames_use_frame_gap():
    est = TrackEstimator(lambda: _cfg(fill=False, horizon_s=5.0))
    _walk(est, 10, dt=0.1)
    # Frames 10-14 dropped: frame 15 arrives 0.6 s after frame 9.
    est.handle(_frame(15, 100.0 + 1.5, decoded=[]))
    j = est._col["7"]
    assert est._stepper.last_seen[j] == 9
    assert abs(est._frame_dt() - 0.1) < 1e-9


def test_new_tag_mid_session():
    est = TrackEstimator(lambda: _cfg())
    _walk(est, 50)
    for i in range(50, 53):
        est.handle(_decoded_frame(i, 100.0 + i * 0.1, 9, 400.0, 400.0))
    est.handle(_frame(53, 105.3, yolo=[(402.0, 400.0, False)]))
    assert est.positions(105.3)["9"].source == "yolo"


def test_predicted_within_horizon_only():
    est = TrackEstimator(lambda: _cfg(fill=False, horizon_s=0.3))
    _walk(est, 5)
    est.handle(_frame(5, 100.5))
    assert est.positions(100.5)["7"].source == "predicted"
    est.handle(_frame(9, 100.9))
    assert "7" not in est.positions(100.9)


def test_forget_long_gone_tag_before_fill():
    est = TrackEstimator(lambda: _cfg())
    _walk(est, 5)
    j = est._col["7"]
    est.handle(_frame(6, 500.0, yolo=[(90.0, 60.0, False)]))
    assert "7" not in est.positions(500.0)
    assert np.isnan(est._stepper.px[j])


# ---------------------------------------------------------------------------
# Classifier reads and the classifier check on fills
# ---------------------------------------------------------------------------


def _clf_frame(number, t, boxes, decoded=()):
    """Undecoded boxes as (x, y, clf_id, clf_conf); decodes as (tag, x, y)."""
    rows = [
        {
            "frame": number,
            "tag_id": tag,
            COL_CENTER_X: x,
            COL_CENTER_Y: y,
            **_corners(x, y),
        }
        for tag, x, y in decoded
    ]
    frame = _frame(number, t, yolo=[(x, y, False) for x, y, _i, _c in boxes])
    for row, (_x, _y, cid, conf) in zip(frame.yolo_rows, boxes):
        row["clf_tag_id"] = cid
        row["clf_confidence"] = conf
    return FrameResult(number, t, rows, frame.yolo_rows)


def _seed_two_tags(est):
    """Tag 12 at (100, 100) and tag 18 at (400, 100), colony members."""
    from yoto.constants import LIVE_COLONY_MIN_DECODES

    # Frames -N..-1, so the tests' own frames 3, 4, ... still come after.
    for i in range(-LIVE_COLONY_MIN_DECODES, 0):
        est.handle(
            _clf_frame(i, i * 0.1, [], decoded=[(12, 100.0, 100.0), (18, 400.0, 100.0)])
        )


def test_classified_read_gives_position():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5))
    _seed_two_tags(est)
    est.handle(
        _clf_frame(3, 0.3, [(104.0, 100.0, 12, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    got = est.positions(0.3)["12"]
    assert got.source == "classified" and (got.x, got.y) == (104.0, 100.0)


def test_read_below_cutoff_is_not_a_read():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.95))
    _seed_two_tags(est)
    est.handle(
        _clf_frame(3, 0.3, [(104.0, 100.0, 12, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    assert est.positions(0.3)["12"].source == "yolo"


def test_read_needs_colony_id():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5))
    _seed_two_tags(est)
    est.handle(_clf_frame(3, 0.3, [(700.0, 700.0, 99, 0.99)]))
    assert "99" not in est.positions(0.3)


def test_two_boxes_same_id_no_read_but_both_veto():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5))
    _seed_two_tags(est)
    # Two boxes read as 18: neither is a read of 18.  The one beside tag
    # 12 still refuses a fill by 12.
    est.handle(_clf_frame(3, 0.3, [(104.0, 100.0, 18, 0.9), (600.0, 100.0, 18, 0.9)]))
    got = est.positions(0.3)
    assert got["18"].source == "predicted"
    assert got["12"].source == "predicted"


def test_crowded_box_no_read():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5))
    _seed_two_tags(est)
    # Another box 10 px away (side 20, ANCHOR_ALONE_SIDES 1.0 -> 20 px).
    est.handle(
        _clf_frame(
            3,
            0.3,
            [(104.0, 100.0, 12, 0.9), (114.0, 100.0, -1, 0.1)],
            decoded=[(18, 400.0, 100.0)],
        )
    )
    assert est.positions(0.3)["12"].source != "classified"


def test_read_out_of_reach_refused_then_accepted_after_horizon():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5, horizon_s=0.5))
    _seed_two_tags(est)
    # 2000 px from where 12 was 0.1 s ago: out of reach.
    est.handle(
        _clf_frame(3, 0.3, [(2100.0, 100.0, 12, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    assert est.positions(0.3)["12"].source != "classified"
    # Long after the horizon, the same read anywhere is accepted.
    est.handle(
        _clf_frame(50, 5.0, [(2100.0, 100.0, 12, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    assert est.positions(5.0)["12"].source == "classified"


def test_veto_blocks_fill():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5, clf_reads=False))
    _seed_two_tags(est)
    est.handle(
        _clf_frame(3, 0.3, [(104.0, 100.0, 18, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    assert est.positions(0.3)["12"].source == "predicted"
    est2 = TrackEstimator(
        lambda: _cfg(clf_min_conf=0.5, clf_reads=False, clf_veto=False)
    )
    _seed_two_tags(est2)
    est2.handle(
        _clf_frame(3, 0.3, [(104.0, 100.0, 18, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    assert est2.positions(0.3)["12"].source == "yolo"


def test_reads_off_and_rows_without_classifier():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5, clf_reads=False))
    _seed_two_tags(est)
    est.handle(
        _clf_frame(3, 0.3, [(104.0, 100.0, 12, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    assert est.positions(0.3)["12"].source == "yolo"
    plain = TrackEstimator(lambda: _cfg())
    _seed(plain)
    plain.handle(_frame(3, 100.6, yolo=[(62.0, 60.0, False)]))
    assert plain.positions(100.6)["7"].source == "yolo"


def test_family_mismatch_disables():
    ok = {"v": False}
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5), family_ok=lambda: ok["v"])
    _seed_two_tags(est)
    est.handle(
        _clf_frame(3, 0.3, [(104.0, 100.0, 18, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    # No veto: 12 is filled onto the box read as 18.
    assert est.positions(0.3)["12"].source == "yolo"
    ok["v"] = True
    est.handle(
        _clf_frame(4, 0.4, [(104.0, 100.0, 12, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    assert est.positions(0.4)["12"].source == "classified"


def test_classified_read_does_not_feed_tag_side():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5))
    _seed_two_tags(est)
    n = len(est._sides)
    est.handle(_clf_frame(3, 0.3, [(104.0, 100.0, 12, 0.9)]))
    assert len(est._sides) == n
    assert est.colony == {12, 18}


# ---------------------------------------------------------------------------
# Number of tags and admission of a tag AprilTag never decodes
# ---------------------------------------------------------------------------

_CB = np.array(
    [
        [1, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0, 1, 0, 1],
        [1, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 0, 0, 1, 1],
        [1, 1, 1, 1, 0, 0, 0, 0],
    ],
    np.float32,
)


def _adm_frame(number, t, boxes, decoded=()):
    """Undecoded boxes (x, y, read id) with legible logits for that id."""
    frame = _clf_frame(number, t, [(x, y, cid, 0.9) for x, y, cid in boxes], decoded)
    logits = []
    for row, (_x, _y, cid) in zip(frame.yolo_rows, boxes):
        row["clf_bit_margin"] = 5.0
        logits.append(np.append((_CB[cid] * 2 - 1) * 5.0, 5.0))
    logits = np.asarray(logits, np.float16).reshape(len(boxes), 9)
    return FrameResult(number, t, frame.detection_rows, frame.yolo_rows, logits)


def _colony(est, n_frames=None):
    from yoto.constants import LIVE_COLONY_MIN_DECODES

    for i in range(-(n_frames or LIVE_COLONY_MIN_DECODES), 0):
        est.handle(
            _clf_frame(i, i * 0.1, [], decoded=[(1, 100.0, 100.0), (2, 400.0, 100.0)])
        )


def _walk_reads(est, tag, start, n, x0=700.0, dt=0.1, also=()):
    for k in range(n):
        i = start + k
        est.handle(_adm_frame(i, i * dt, [(x0 + 2.0 * k, 300.0, tag), *also]))


def _est(**cfg):
    from yoto.constants import LIVE_CLF_ADMIT_MIN_READS

    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5, **cfg))
    est.set_codebook(_CB)
    return est, LIVE_CLF_ADMIT_MIN_READS


def test_admits_consistent_never_decoded_tag():
    est, need = _est(nb_tags=3)
    _colony(est)
    _walk_reads(est, 3, 3, need + 5)
    est.admit_now(est._now)
    assert 3 in est.colony
    assert [a["tag_id"] for a in est.admitted] == [3]
    est.handle(_adm_frame(500, 50.0, [(720.0, 300.0, 3)]))
    assert est.positions(50.0)["3"].source == "classified"


def test_no_admission_without_nb_tags():
    est, need = _est()
    _colony(est)
    _walk_reads(est, 3, 3, need + 5)
    est.admit_now(est._now)
    assert 3 not in est.colony and est.admitted == []


def test_no_admission_when_colony_full():
    est, need = _est(nb_tags=2)
    _colony(est)
    _walk_reads(est, 3, 3, need + 5)
    est.admit_now(est._now)
    assert est.admitted == []


def test_rejects_teleporting_reads():
    est, need = _est(nb_tags=3)
    _colony(est)
    for k in range(need + 5):
        x = 700.0 if k % 2 else 3000.0
        est.handle(_adm_frame(3 + k, (3 + k) * 0.1, [(x, 300.0, 3)]))
    est.admit_now(est._now)
    assert est.admitted == []


def test_rejects_doubled_reads():
    est, need = _est(nb_tags=3)
    _colony(est)
    _walk_reads(est, 3, 3, need + 5, also=[(1500.0, 900.0, 3)])
    est.admit_now(est._now)
    assert est.admitted == []


def test_admits_at_most_shortfall():
    est, need = _est(nb_tags=3)
    _colony(est)
    for k in range(need + 10):
        i = 3 + k
        boxes = [(700.0 + 2 * k, 300.0, 3)]
        if k < need + 2:
            boxes.append((1500.0 + 2 * k, 900.0, 4))
        est.handle(_adm_frame(i, i * 0.1, boxes))
    est.admit_now(est._now)
    assert [a["tag_id"] for a in est.admitted] == [3]


def test_remove_admitted():
    est, need = _est(nb_tags=3)
    _colony(est)
    _walk_reads(est, 3, 3, need + 5)
    est.admit_now(est._now)
    assert est.remove_admitted(3) is True
    assert 3 not in est.colony
    assert est.remove_admitted(3) is False
    est.admit_now(est._now + 1.0)
    assert 3 not in est.colony, "a removed id came straight back"


def test_tags_status_missing():
    from yoto.constants import LIVE_TAG_MISSING_S

    est, _need = _est(nb_tags=40)
    _colony(est)
    est.handle(_clf_frame(10, 1.0, [], decoded=[(1, 100.0, 100.0)]))
    status = est.tags_status(0.2 + LIVE_TAG_MISSING_S + 0.5)
    assert status["seen"] == 2 and status["nb_tags"] == 40
    assert status["missing"] == [2]
    assert status["admitted"] == []


def test_a_misdecode_is_not_a_colony_id():
    from yoto.constants import LIVE_COLONY_MIN_DECODES

    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5))
    est.colony_min_decodes = LIVE_COLONY_MIN_DECODES
    _seed_two_tags(est)
    est.handle(_clf_frame(20, 2.0, [], decoded=[(314, 900.0, 900.0)]))
    assert 314 not in est.colony
    est.handle(_clf_frame(21, 2.1, [(905.0, 900.0, 314, 0.9)]))
    assert "314" not in est.positions(2.1) or (
        est.positions(2.1)["314"].source != "classified"
    )
    assert LIVE_COLONY_MIN_DECODES >= 3


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


def test_a_misdecode_is_never_filled():
    est = TrackEstimator(lambda: _cfg())
    est.colony_min_decodes = 10
    _seed(est)  # tag 7: three decodes, below the floor
    kinds = []
    for i in range(3, 60):
        est.handle(_frame(i, 100.0 + i * 0.2, yolo=[(50.0 + 2 * i, 60.0, False)]))
        p = est.positions(100.0 + i * 0.2).get("7")
        kinds.append(p.source if p else None)
    assert "yolo" not in kinds


def test_motion_memory_does_not_depend_on_horizon():
    est = TrackEstimator(lambda: _cfg(horizon_s=0.0))
    for i in range(30):
        est.handle(_decoded_frame(i, 100.0 + i * 0.1, 7, 50.0 + 5.0 * i, 60.0))
    j = est._col["7"]
    assert abs(est._stepper.vx[j] - 5.0) < 0.5


def test_reach_check_applies_with_zero_horizon():
    est = TrackEstimator(lambda: _cfg(clf_min_conf=0.5, horizon_s=0.0))
    _seed_two_tags(est)
    est.handle(
        _clf_frame(3, 0.3, [(2100.0, 100.0, 12, 0.9)], decoded=[(18, 400.0, 100.0)])
    )
    assert "12" not in est.positions(0.3) or (
        est.positions(0.3)["12"].source != "classified"
    )


def test_refit_spreads_over_frames(monkeypatch):
    import yoto.live.track as tr

    calls = []
    real = tr.glue_offset
    monkeypatch.setattr(tr, "glue_offset", lambda *a: calls.append(1) or real(*a))
    monkeypatch.setattr(tr, "LIVE_HEADING_REFIT_S", 0.0)
    monkeypatch.setattr(tr, "HEADING_MIN_SAMPLES", 2)
    est = TrackEstimator(lambda: _cfg(fill=False))
    total = 0
    for i in range(80):
        rows = [
            {
                "frame": i,
                "tag_id": t,
                COL_CENTER_X: 100.0 * t + 3 * i,
                COL_CENTER_Y: 60.0,
                **_corners(100.0 * t + 3 * i, 60.0),
            }
            for t in range(1, 6)
        ]
        calls.clear()
        est.handle(FrameResult(i, i * 0.1, rows, []))
        assert len(calls) <= 1, "more than one glue-offset fit on one frame"
        total += len(calls)
    assert total >= 5, "every tag gets its turn"


def test_outsider_ring_keeps_only_legible_reads():
    est, _need = _est(nb_tags=3)
    _colony(est)
    f = _adm_frame(3, 0.3, [(700.0, 300.0, 3), (900.0, 300.0, 4)])
    f.yolo_rows[1]["clf_bit_margin"] = 0.1
    est.handle(f)
    assert [r[4] for r in est._outsider_reads] == [3]


def test_a_tag_below_the_floor_is_still_reported_when_decoded():
    est = TrackEstimator(lambda: _cfg())
    est.colony_min_decodes = 10
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))
    got = est.positions(100.0)
    assert got["7"].source == "decoded" and (got["7"].x, got["7"].y) == (50.0, 60.0)
