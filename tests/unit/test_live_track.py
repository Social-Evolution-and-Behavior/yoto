"""The live track estimator: what it reports when decoding falters."""

from __future__ import annotations

import logging

from yoto.constants import COL_CENTER_X, COL_CENTER_Y
from yoto.live.sinks import FrameResult
from yoto.live.track import TRACK_DEFAULTS, TrackEstimator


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
    assert abs(got["7"].x - 80.0) < 1e-3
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


def test_a_tag_that_reappears_after_the_horizon_resumes_cleanly():
    # It must not interpolate across the absence: the first decode back
    # is reported as decoded, at its own position, with no velocity
    # carried over from before the gap.
    est = TrackEstimator(lambda: _cfg(fill=False, horizon_s=0.5))
    est.handle(_frame(0, 100.0, decoded=[(7, 50.0, 60.0)]))
    est.handle(_frame(1, 101.0, decoded=[]))
    assert est.positions(101.0) == {}

    est.handle(_frame(2, 101.2, decoded=[(7, 900.0, 900.0)]))
    got = est.positions(101.2)
    assert got["7"].source == "decoded"
    assert (got["7"].x, got["7"].y) == (900.0, 900.0)

    est.handle(_frame(3, 101.4, decoded=[]))
    after = est.positions(101.4)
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
    est = TrackEstimator(lambda: _cfg(fill_multiplier=2.0))
    _seed(est)
    # 200 px away, radius is 40.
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


def test_a_fill_moves_the_fill_anchor_but_leaves_the_velocity_alone():
    # Seed a stationary tag, then fill it 30 px away.  If the fill had
    # entered the ring it would create a velocity and the next
    # prediction would keep running; it must not.
    est = TrackEstimator(lambda: _cfg())
    _seed(est)
    est.handle(_frame(3, 100.6, decoded=[], yolo=[(80.0, 60.0, False)]))
    assert est.positions(100.6)["7"].source == "yolo"

    est.handle(_frame(4, 100.8, decoded=[], yolo=[]))
    got = est.positions(100.8)
    assert got["7"].source == "predicted"
    assert abs(got["7"].x - 50.0) < 1e-6, "the fill leaked into the velocity"


def test_a_fill_chain_stops_at_fill_max_chain():
    est = TrackEstimator(lambda: _cfg(fill_max_chain=3, fill_max_drift=50.0))
    _seed(est)
    # Six frames of a box creeping 5 px at a time.  Only three may fill.
    sources = []
    for step in range(6):
        x = 55.0 + step * 5.0
        est.handle(_frame(3 + step, 100.6 + step * 0.2, yolo=[(x, 60.0, False)]))
        sources.append(est.positions(100.6 + step * 0.2).get("7"))

    kinds = [p.source if p else None for p in sources]
    assert kinds[:3] == ["yolo", "yolo", "yolo"]
    assert "yolo" not in kinds[3:], f"chain ran past its limit: {kinds}"


def test_a_chain_of_plausible_steps_stops_at_fill_max_drift():
    # Every step is 5 px — individually plausible — and the chain count
    # never reaches its limit.  Only the drift bound can catch this.
    est = TrackEstimator(lambda: _cfg(fill_max_chain=100, fill_max_drift=1.0))
    _seed(est)  # decoded anchor at (50, 60), tag side 20 -> drift cap 20 px
    kinds = []
    for step in range(8):
        x = 55.0 + step * 5.0
        est.handle(_frame(3 + step, 100.6 + step * 0.2, yolo=[(x, 60.0, False)]))
        pos = est.positions(100.6 + step * 0.2).get("7")
        kinds.append(pos.source if pos else None)

    assert kinds[0] == "yolo"
    assert "yolo" not in kinds[4:], f"drift bound never bit: {kinds}"


def test_a_decode_mid_chain_resets_everything():
    est = TrackEstimator(lambda: _cfg(fill_max_chain=3))
    _seed(est)
    est.handle(_frame(3, 100.6, yolo=[(60.0, 60.0, False)]))
    est.handle(_frame(4, 100.8, yolo=[(70.0, 60.0, False)]))
    assert est.positions(100.8)["7"].source == "yolo"

    # A real decode arrives at the chain's head.
    est.handle(_decoded_frame(5, 101.0, 7, 70.0, 60.0))
    assert est.positions(101.0)["7"].source == "decoded"

    # The chain count is back to zero, so a full new chain is available.
    kinds = []
    for step in range(3):
        x = 75.0 + step * 2.0
        est.handle(_frame(6 + step, 101.2 + step * 0.2, yolo=[(x, 60.0, False)]))
        kinds.append(est.positions(101.2 + step * 0.2)["7"].source)
    assert kinds == ["yolo", "yolo", "yolo"]


def test_a_filled_tag_stays_in_the_mapping_past_the_horizon():
    est = TrackEstimator(lambda: _cfg(horizon_s=0.3, fill_max_chain=10))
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
    est = TrackEstimator(lambda: _cfg(no_interpolation=state["off"], fill_max_chain=3))
    _seed(est)
    for step in range(5):
        est.handle(_frame(3 + step, 100.6 + step * 0.2, yolo=[(55.0, 60.0, False)]))
    for track in est._tracks.values():
        assert track.chain == 0, "a chain was built while switched off"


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
