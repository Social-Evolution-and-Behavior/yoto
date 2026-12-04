"""Unit tests for the default clean (yoto.cleaning_default, yoto.fill_motion)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from yoto.cleaning import _ensure_wide, coverage_line
from yoto.cleaning_default import (
    _clean_reads,
    _close_short_gaps,
    _drop_unsupported_anchors,
    _final_check,
    _lookalike_spots,
    clean_tracking_data_default,
)
from yoto.constants import (
    ANCHOR_PROTECT_READS,
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    COL_CLF_CONFIDENCE,
    COL_CLF_TAG_ID,
    COL_FRAME,
    COL_HEADING,
    COL_HEADING_SRC,
    CORNER_COLS,
    DEFAULT_MODE_INTERPOLATION_LIMIT,
    HEADING_SRC_READ,
    INTERP_SPEED_SIDES,
    SPOT_MIN_FRAME_FRAC,
)
from yoto.exceptions import EmptyTrackingError
from yoto.fill_motion import glue_offset, wrap_angle

SIDE = 10.0  # tag side in px for every synthetic tag below


def _quad(cx: float, cy: float, up: float) -> dict[str, float]:
    """Corners lb-rb-rt-lt of a SIDE x SIDE tag whose "up" points at *up* rad."""
    ux, uy = np.cos(up), np.sin(up)  # up
    rx, ry = -uy, ux  # right of up (image coords)
    h = SIDE / 2
    pts = {
        "c0": (cx - rx * h - ux * h, cy - ry * h - uy * h),
        "c1": (cx + rx * h - ux * h, cy + ry * h - uy * h),
        "c2": (cx + rx * h + ux * h, cy + ry * h + uy * h),
        "c3": (cx - rx * h + ux * h, cy - ry * h + uy * h),
    }
    return {f"{k}{a}": v[i] for k, v in pts.items() for i, a in enumerate("xy")}


def _raw(decodes: dict[int, dict[int, tuple[float, float]]], up: float = 0.0) -> Any:
    """Long-format raw detections: ``decodes[tag][frame] = (x, y)``."""
    rows = []
    for tag, frames in decodes.items():
        for f, (x, y) in frames.items():
            rows.append(
                {COL_FRAME: f, "tag_id": tag, COL_CENTER_X: x, COL_CENTER_Y: y}
                | _quad(x, y, up)
            )
    return pd.DataFrame(rows).set_index(COL_FRAME).sort_index()


def _boxes(rows: list[tuple[int, float, float, int, float]]) -> pd.DataFrame:
    """Undecoded YOLO boxes: ``(frame, x, y, clf_tag_id, clf_confidence)``."""
    df = pd.DataFrame(
        rows,
        columns=[
            COL_FRAME,
            COL_CENTER_X,
            COL_CENTER_Y,
            COL_CLF_TAG_ID,
            COL_CLF_CONFIDENCE,
        ],
    )
    return df.set_index(COL_FRAME)


def _xy(c: pd.DataFrame, tag: int, f: int) -> tuple[float, float]:
    return float(c[(tag, COL_CENTER_X)].loc[f]), float(c[(tag, COL_CENTER_Y)].loc[f])


class TestMotionFill:
    """The fill follows a fast ant and leaves a still one alone."""

    @staticmethod
    def _scene() -> tuple[pd.DataFrame, pd.DataFrame]:
        # Tag 1 runs right at 2.5 tag sides a frame -- farther per frame than
        # the classic 2-side circle around its last position reaches.  It is
        # decoded on 0-29 and 50-59, only boxed on 30-49.  Tag 2 sits still
        # 4 sides below the path and is decoded on every frame.
        speed = 2.5 * SIDE
        t1 = {f: (100.0 + speed * f, 500.0) for f in [*range(30), *range(50, 60)]}
        t2 = {f: (700.0, 540.0) for f in range(60)}
        boxes = [(f, 100.0 + speed * f, 500.0, -1, 0.0) for f in range(30, 50)]
        return _raw({1: t1, 2: t2}), _boxes(boxes)

    def test_fast_ant_is_tracked_through_the_gap(self) -> None:
        raw, boxes = self._scene()
        c, _, m = clean_tracking_data_default(raw, undecoded_df=boxes)
        for f in range(30, 50):
            assert c[(1, COL_ASS_TYPE)].loc[f] == ASS_TYPE_YOLO_INFERRED
            assert _xy(c, 1, f) == pytest.approx((100.0 + 25.0 * f, 500.0))
        assert m["motion_filled"] == 20

    def test_still_ant_keeps_its_position(self) -> None:
        raw, boxes = self._scene()
        c, _, _ = clean_tracking_data_default(raw, undecoded_df=boxes)
        assert (c[(2, COL_CENTER_X)] == 700.0).all()
        assert (c[(2, COL_ASS_TYPE)] == ASS_TYPE_ORIGINAL).all()

    def test_a_decode_does_not_reset_a_known_velocity(self) -> None:
        # Tag 1 runs right at 3 sides a frame, decoded on 0-29 and 50-59,
        # boxed on 30-49.  On frame 30 a junk box sits half a side ahead of
        # the last decode: a search that forgot the velocity at the decode
        # takes it; one that keeps it takes the ant's box.
        speed = 3 * SIDE
        t1 = {f: (100.0 + speed * f, 500.0) for f in [*range(30), *range(50, 60)]}
        boxes = [(f, 100.0 + speed * f, 500.0, -1, 0.0) for f in range(30, 50)]
        boxes.append((30, 100.0 + speed * 29 + 5.0, 503.0, -1, 0.0))
        t2 = {f: (100.0, 2000.0) for f in range(60)}  # far away, keeps frames
        raw = _raw({1: t1, 2: t2})
        c, _, _ = clean_tracking_data_default(raw, undecoded_df=_boxes(boxes))
        assert c[(1, COL_ASS_TYPE)].loc[30] == ASS_TYPE_YOLO_INFERRED
        assert _xy(c, 1, 30) == pytest.approx((100.0 + speed * 30, 500.0))

    def test_a_wobble_does_not_earn_trust_in_its_velocity(self) -> None:
        # Tag 1 wobbles one side left and right on the spot, decoded on 0-29
        # and 50-59, boxed on 30-49.  On frame 30 a junk box sits where the
        # last wobble step, if trusted, would carry the ant.
        t1 = {f: (100.0 + SIDE * (f % 2), 500.0) for f in [*range(30), *range(50, 60)]}
        boxes = [(f, 100.0 + SIDE * (f % 2), 500.0, -1, 0.0) for f in range(30, 50)]
        boxes.append((30, 106.0, 510.0, -1, 0.0))
        t2 = {f: (100.0, 2000.0) for f in range(60)}  # far away, keeps frames
        raw = _raw({1: t1, 2: t2})
        c, _, _ = clean_tracking_data_default(raw, undecoded_df=_boxes(boxes))
        assert c[(1, COL_ASS_TYPE)].loc[30] == ASS_TYPE_YOLO_INFERRED
        assert _xy(c, 1, 30) == pytest.approx((100.0, 500.0))

    def test_no_boxes_means_no_fill(self) -> None:
        raw, _ = self._scene()
        c, _, m = clean_tracking_data_default(raw, undecoded_df=None)
        assert m["motion_filled"] == 0
        assert c[(1, COL_CENTER_X)].loc[30:49].isna().all()


class TestReads:
    def test_isolated_misread_is_deleted(self) -> None:
        t1 = {f: (100.0, 100.0) for f in range(100)}
        t1[50] = (900.0, 900.0)  # one decode far away: a misread
        c, _, m = clean_tracking_data_default(_raw({1: t1}))
        assert m["misreads_deleted"] == 1
        # the hole is one frame, so it is interpolated back on the ant
        assert _xy(c, 1, 50) == pytest.approx((100.0, 100.0))

    def test_real_movement_is_kept(self) -> None:
        t1 = {f: (100.0 + 1.5 * SIDE * f, 100.0) for f in range(100)}
        _, _, m = clean_tracking_data_default(_raw({1: t1}))
        assert m["misreads_deleted"] == 0

    def test_fast_run_that_keeps_going_is_not_a_misread(self) -> None:
        # A run of 2 decodes too fast for a strict reach, but the decodes
        # before and after do not agree without it: a real sprint, kept.
        frames = [*range(0, 40), 45, 46, *range(52, 90)]
        x = {
            f: 100.0 + (0 if f < 45 else 15 * SIDE if f < 50 else 30 * SIDE)
            for f in frames
        }
        fd = _ensure_wide(_raw({1: {f: (x[f], 100.0) for f in frames}}))
        fd = fd.reindex(range(90))
        strict = np.full(200, 3 * SIDE)
        assert _clean_reads(fd, [1], SIDE, reach=strict) == 0

    def test_spike_out_and_back_is_a_misread(self) -> None:
        frames = range(90)
        pos = {f: (100.0, 100.0) for f in frames}
        pos[45] = pos[46] = (100.0 + 30 * SIDE, 100.0)
        fd = _ensure_wide(_raw({1: pos}))
        strict = np.full(200, 3 * SIDE)
        assert _clean_reads(fd, [1], SIDE, reach=strict) == 2

    def test_empty_input_raises(self) -> None:
        with pytest.raises(EmptyTrackingError):
            clean_tracking_data_default(pd.DataFrame())


class TestLookalikeSpots:
    N = 200

    def _scene(self, artefact_frames: int, decode_near: bool) -> Any:
        # tag 1 decoded walking far away; a fixed box at (900, 900).
        t1 = {f: (100.0 + f, 100.0) for f in range(self.N)}
        if decode_near:
            t1[50] = (902.0, 900.0)
        raw = _raw({1: t1})
        rows = [(f, 900.0, 900.0, -1, 0.0) for f in range(artefact_frames)]
        return raw, _boxes(rows)

    def test_fixed_never_decoded_box_is_flagged(self) -> None:
        raw, und = self._scene(self.N, decode_near=False)
        spot = _lookalike_spots(_ensure_wide(raw), und, SIDE, self.N)
        assert spot.all()

    def test_spot_with_a_decode_nearby_is_kept(self) -> None:
        raw, und = self._scene(self.N, decode_near=True)
        spot = _lookalike_spots(_ensure_wide(raw), und, SIDE, self.N)
        assert not spot.any()

    def test_box_seen_too_rarely_is_kept(self) -> None:
        n = int(SPOT_MIN_FRAME_FRAC * self.N) - 1
        raw, und = self._scene(n, decode_near=False)
        spot = _lookalike_spots(_ensure_wide(raw), und, SIDE, self.N)
        assert not spot.any()

    def test_lookalike_read_as_a_tag_never_gets_that_tag(self) -> None:
        # tag 1 decoded at both ends, unseen in between; the fixed box is
        # confidently read as tag 1 now and then (like a printed look-alike).
        # Tag 2, decoded throughout, keeps every frame in the index.  Without
        # this step tag 1 sits on the look-alike for the 80 hidden frames.
        t1 = {f: (100.0, 100.0) for f in [*range(60), *range(140, self.N)]}
        t2 = {f: (500.0, 100.0) for f in range(self.N)}
        rows = [(f, 900.0, 900.0, 1 if f % 3 == 0 else 5, 0.9) for f in range(self.N)]
        c, _, m = clean_tracking_data_default(
            _raw({1: t1, 2: t2}), undecoded_df=_boxes(rows), clf_confident=0.5
        )
        assert m["lookalike_boxes"] == self.N
        assert not (c[(1, COL_CENTER_X)] > 800).any()


class TestShortGaps:
    @staticmethod
    def _track(gap: int, jump: float) -> pd.DataFrame:
        """One tag: still at x=100, a *gap*-frame hole, then *jump* px away."""
        n = 40
        x = np.full(n, 100.0)
        x[20 + gap :] += jump
        x[20 : 20 + gap] = np.nan
        a = np.where(np.isnan(x), ASS_TYPE_NONE, ASS_TYPE_ORIGINAL)
        cols = {(1, COL_CENTER_X): x, (1, COL_CENTER_Y): np.full(n, 50.0)}
        cols[(1, COL_ASS_TYPE)] = a
        cols[(1, COL_CENTER_Y)][np.isnan(x)] = np.nan
        return pd.DataFrame(cols)

    def test_default_limit_is_ten_frames(self) -> None:
        assert DEFAULT_MODE_INTERPOLATION_LIMIT == 10

    def test_slow_gap_up_to_the_limit_is_closed(self) -> None:
        fd = self._track(gap=10, jump=SIDE)
        _close_short_gaps(fd, [1], 10, SIDE)
        assert fd[(1, COL_CENTER_X)].notna().all()

    def test_gap_longer_than_the_limit_stays_open(self) -> None:
        fd = self._track(gap=11, jump=SIDE)
        _close_short_gaps(fd, [1], 10, SIDE)
        assert fd[(1, COL_CENTER_X)].isna().sum() == 11

    def test_gap_too_fast_to_cross_stays_open(self) -> None:
        # 8-frame hole crossed in 9 steps: just over the speed bound
        jump = (INTERP_SPEED_SIDES + 0.1) * SIDE * 9
        fd = self._track(gap=8, jump=jump)
        _close_short_gaps(fd, [1], 10, SIDE)
        assert fd[(1, COL_CENTER_X)].isna().sum() == 8

    def test_gap_is_not_drawn_over_another_tag(self) -> None:
        fd = self._track(gap=8, jump=SIDE)
        n = len(fd)
        other = np.full(n, np.nan)
        other[24] = 100.0 + SIDE * 5 / 9  # where tag 1 would be interpolated
        fd[(2, COL_CENTER_X)] = other
        fd[(2, COL_CENTER_Y)] = np.where(np.isnan(other), np.nan, 50.0)
        fd[(2, COL_ASS_TYPE)] = np.where(np.isnan(other), ASS_TYPE_NONE, 3)
        _close_short_gaps(fd, [1, 2], 10, SIDE)
        assert fd[(1, COL_CENTER_X)].isna().sum() == 8

    def test_without_a_tag_side_only_the_length_counts(self) -> None:
        fd = self._track(gap=8, jump=1000.0)
        _close_short_gaps(fd, [1], 10, float("nan"))
        assert fd[(1, COL_CENTER_X)].notna().all()


class TestHeading:
    def test_heading_is_the_walking_direction_not_the_glue_angle(self) -> None:
        # The ant walks right (+x, angle 0) but its tag was glued with "up"
        # pointing down the image (+y, angle pi/2).
        t1 = {f: (100.0 + 3.0 * f, 300.0) for f in range(120)}
        c, _, m = clean_tracking_data_default(_raw({1: t1}, up=np.pi / 2))
        h = c[(1, COL_HEADING)].to_numpy(float)
        assert np.nanmax(np.abs(wrap_angle(h))) < 1e-6
        assert (c[(1, COL_HEADING_SRC)] == HEADING_SRC_READ).all()
        assert m["heading_ants"] == 1
        assert c.attrs["yoto_glue_offsets_deg"][1] == pytest.approx(-90.0, abs=0.1)

    def test_ant_that_never_walks_gets_no_heading(self) -> None:
        t1 = {f: (100.0, 300.0) for f in range(120)}
        c, _, m = clean_tracking_data_default(_raw({1: t1}))
        assert c[(1, COL_HEADING)].isna().all()
        assert m["heading_ants"] == 0

    def test_glue_offset_needs_enough_walking(self) -> None:
        x = np.arange(10, dtype=float) * 5.0
        y = np.zeros(10)
        assert glue_offset(x, y, np.zeros(10), np.ones(10, bool), SIDE) is None


class TestClassifier:
    """Confident reads start fills and forbid boxes (only with a threshold)."""

    @staticmethod
    def _gap_scene() -> tuple[pd.DataFrame, pd.DataFrame]:
        # Tag 1 is decoded on 0-19 only; frames 20-59 show nothing, then
        # 60-199 show a box the classifier reads as tag 1.
        t1 = {f: (100.0 + f, 300.0) for f in range(20)}
        t2 = {f: (900.0, 900.0) for f in range(200)}
        boxes = [(f, 100.0 + f, 300.0, 1, 0.99) for f in range(60, 200)]
        return _raw({1: t1, 2: t2}), _boxes(boxes)

    def test_without_classifier_the_long_gap_stays_empty(self) -> None:
        raw, boxes = self._gap_scene()
        c, _, _ = clean_tracking_data_default(raw, undecoded_df=boxes)
        assert c[(1, COL_CENTER_X)].loc[60:199].isna().all()

    def test_confident_reads_fill_the_long_gap(self) -> None:
        raw, boxes = self._gap_scene()
        c, _, m = clean_tracking_data_default(
            raw, undecoded_df=boxes, clf_confident=0.9
        )
        assert c[(1, COL_CENTER_X)].loc[60:199].notna().all()
        assert (c[(1, COL_ASS_TYPE)].loc[60:199] == ASS_TYPE_YOLO_INFERRED).all()
        assert m["anchors"] == 140
        assert c.attrs["yoto_clf_used"] is True

    def test_reads_below_the_threshold_are_ignored(self) -> None:
        raw, boxes = self._gap_scene()
        c, _, m = clean_tracking_data_default(
            raw, undecoded_df=boxes, clf_confident=0.999
        )
        assert m["anchors"] == 0
        assert c[(1, COL_CENTER_X)].loc[60:199].isna().all()

    def test_box_read_as_another_tag_is_not_given_to_this_one(self) -> None:
        t1 = {f: (100.0 + f, 300.0) for f in [*range(10), *range(20, 30)]}
        t2 = {f: (900.0, 900.0) for f in range(30)}
        boxes = _boxes([(f, 100.0 + f, 300.0, 2, 0.99) for f in range(10, 20)])
        raw = _raw({1: t1, 2: t2})
        plain, _, _ = clean_tracking_data_default(raw.copy(), undecoded_df=boxes)
        assert (plain[(1, COL_ASS_TYPE)].loc[10:19] == ASS_TYPE_YOLO_INFERRED).all()
        clf, _, _ = clean_tracking_data_default(
            raw.copy(), undecoded_df=boxes, clf_confident=0.9
        )
        assert (clf[(1, COL_ASS_TYPE)].loc[10:19] != ASS_TYPE_YOLO_INFERRED).all()

    def test_box_of_a_dropped_anchor_goes_back_to_the_fill(self) -> None:
        # One confident read of tag 1 in the middle of a boxed gap, too far in
        # time from any other read to be kept as an anchor.  Its box is still
        # tag 1's box: the fill must be offered it like any other.
        t1 = {f: (100.0 + f, 300.0) for f in [*range(20), *range(40, 60)]}
        t2 = {f: (900.0, 900.0) for f in range(60)}
        rows = [(f, 100.0 + f, 300.0, -1, 0.0) for f in range(20, 40) if f != 30]
        rows.append((30, 130.0, 300.0, 1, 0.99))
        c, _, m = clean_tracking_data_default(
            _raw({1: t1, 2: t2}), undecoded_df=_boxes(rows), clf_confident=0.9
        )
        assert m["anchors_dropped"] == 1
        assert c[(1, COL_ASS_TYPE)].loc[30] == ASS_TYPE_YOLO_INFERRED
        assert _xy(c, 1, 30) == pytest.approx((130.0, 300.0))


class TestOwnSpeed:
    """Speed checks judge a step against the ant's own speed around it."""

    @staticmethod
    def _sprint(hole: tuple[int, ...] = ()) -> pd.DataFrame:
        # Decoded standing at x=100 on 0-9, fills sprinting 4 tag sides a
        # frame on 10-29 (faster than the fixed 2 sides + slack), decoded
        # standing again on 30-39.  *hole*: fill frames with no position.
        f = np.arange(40)
        x = 100.0 + 4 * SIDE * np.clip(f - 9, 0, 21)
        a = np.where((f >= 10) & (f < 30), ASS_TYPE_YOLO_INFERRED, ASS_TYPE_ORIGINAL)
        x[list(hole)] = np.nan
        a[list(hole)] = ASS_TYPE_NONE
        cols = pd.MultiIndex.from_tuples(
            [(1, COL_CENTER_X), (1, COL_CENTER_Y), (1, COL_ASS_TYPE)]
        )
        y = np.where(np.isnan(x), np.nan, 100.0)
        fd = pd.DataFrame(np.column_stack([x, y, a]), columns=cols)
        fd[(1, COL_ASS_TYPE)] = fd[(1, COL_ASS_TYPE)].astype(int)
        return fd

    def test_a_sprint_followed_frame_by_frame_is_kept(self) -> None:
        fd = self._sprint()
        assert _final_check(fd, [1], SIDE, None) == 0

    def test_a_sprint_across_a_gap_is_kept(self) -> None:
        fd = self._sprint(hole=(18, 19, 20))
        assert _final_check(fd, [1], SIDE, None) == 0

    def test_a_teleport_inside_a_sprint_is_still_removed(self) -> None:
        fd = self._sprint()
        fd.loc[15, (1, COL_CENTER_Y)] = 100.0 + 40 * SIDE
        assert _final_check(fd, [1], SIDE, None) == 1
        assert np.isnan(fd[(1, COL_CENTER_X)].iloc[15])

    @staticmethod
    def _anchor_run(off: int | None = None) -> tuple[pd.DataFrame, Any]:
        # Anchors every 3 frames on an ant running 5 tag sides a frame: no
        # two are within the fixed bound of each other.  *off*: one anchor
        # 40 sides off the path (a misread).
        n = 40
        x = np.full(n, np.nan)
        an = np.arange(0, n, 3)
        x[an] = 100.0 + 5 * SIDE * an
        y = np.where(np.isnan(x), np.nan, 100.0)
        if off is not None:
            x[off] = 100.0 + 5 * SIDE * off
            y[off] = 100.0 + 40 * SIDE
            an = np.sort(np.append(an, off))
        a = np.where(np.isnan(x), ASS_TYPE_NONE, ASS_TYPE_ORIGINAL)
        cols = pd.MultiIndex.from_tuples(
            [(1, COL_CENTER_X), (1, COL_CENTER_Y), (1, COL_ASS_TYPE)]
        )
        fd = pd.DataFrame(np.column_stack([x, y, a]), columns=cols)
        fd[(1, COL_ASS_TYPE)] = fd[(1, COL_ASS_TYPE)].astype(int)
        anchors = np.zeros((n, 1), bool)
        anchors[an, 0] = True
        return fd, anchors

    def test_anchors_along_a_sprint_support_each_other(self) -> None:
        fd, anchors = self._anchor_run()
        assert _drop_unsupported_anchors(fd, [1], anchors, SIDE) == 0

    def test_an_anchor_off_the_sprint_is_still_dropped(self) -> None:
        fd, anchors = self._anchor_run(off=16)
        assert _drop_unsupported_anchors(fd, [1], anchors, SIDE) == 1
        assert not anchors[16, 0]

    def test_a_short_gap_in_a_sprint_is_interpolated(self) -> None:
        fd = self._sprint(hole=(18, 19, 20))
        _close_short_gaps(fd, [1], 10, SIDE)
        assert fd[(1, COL_CENTER_X)].notna().all()
        assert fd[(1, COL_CENTER_X)].iloc[19] == pytest.approx(100.0 + 40 * SIDE)


class TestFinalCheck:
    @staticmethod
    def _frame(n_fill: int) -> tuple[pd.DataFrame, list[int]]:
        # Reads on 100 at both ends, a fill-only stretch teleported to 600.
        n = 20 + n_fill + 20
        x = np.full(n, 100.0)
        x[20 : 20 + n_fill] = 600.0
        a = np.full(n, ASS_TYPE_ORIGINAL)
        a[20 : 20 + n_fill] = ASS_TYPE_YOLO_INFERRED
        cols = pd.MultiIndex.from_tuples(
            [(1, COL_CENTER_X), (1, COL_CENTER_Y), (1, COL_ASS_TYPE)]
        )
        fd = pd.DataFrame(np.column_stack([x, np.full(n, 100.0), a]), columns=cols)
        fd[(1, COL_ASS_TYPE)] = fd[(1, COL_ASS_TYPE)].astype(int)
        return fd, [1]

    def test_teleporting_fill_stretch_is_removed(self) -> None:
        fd, ids = self._frame(5)
        assert _final_check(fd, ids, SIDE, None) == 5
        assert fd[(1, COL_CENTER_X)].iloc[20:25].isna().all()
        assert (fd[(1, COL_ASS_TYPE)].iloc[20:25] == ASS_TYPE_NONE).all()

    @staticmethod
    def _wander(tail: int, head: int, off_left: bool) -> pd.DataFrame:
        """Decodes at 100 on both sides; between them *tail* fills after the
        left decodes and *head* fills before the right ones, the wandering
        part sitting 600 px away (left tail if *off_left*, else right head)."""
        n = 20 + tail + head + 20
        x = np.full(n, 100.0)
        a = np.full(n, ASS_TYPE_ORIGINAL)
        a[20 : 20 + tail + head] = ASS_TYPE_YOLO_INFERRED
        if off_left:
            x[20 : 20 + tail] = 600.0
        else:
            x[20 + tail : 20 + tail + head] = 600.0
        cols = pd.MultiIndex.from_tuples(
            [(1, COL_CENTER_X), (1, COL_CENTER_Y), (1, COL_ASS_TYPE)]
        )
        fd = pd.DataFrame(np.column_stack([x, np.full(n, 100.0), a]), columns=cols)
        fd[(1, COL_ASS_TYPE)] = fd[(1, COL_ASS_TYPE)].astype(int)
        return fd

    def test_fill_wandering_off_after_a_decode_is_trimmed(self) -> None:
        # 30 fills: the first 25 drift off (and are a longer piece than the
        # 20 decodes), the last 5 are back on the ant.
        fd = self._wander(tail=25, head=5, off_left=True)
        assert _final_check(fd, [1], SIDE, None) == 25
        assert fd[(1, COL_CENTER_X)].iloc[20:45].isna().all()
        assert fd[(1, COL_CENTER_X)].iloc[45:50].notna().all()

    def test_fill_wandering_off_before_a_decode_is_trimmed(self) -> None:
        fd = self._wander(tail=5, head=25, off_left=False)
        assert _final_check(fd, [1], SIDE, None) == 25
        assert fd[(1, COL_CENTER_X)].iloc[25:50].isna().all()

    def test_fill_drifting_off_gradually_is_trimmed(self) -> None:
        # The tail drifts 2 sides/frame (each step plausible) then the next
        # decode is back at 100: the whole drift goes, not the decodes.
        fd = self._wander(tail=25, head=0, off_left=True)
        fd.loc[20:44, (1, COL_CENTER_X)] = 100.0 + 2 * SIDE * np.arange(1, 26)
        assert _final_check(fd, [1], SIDE, None) == 25
        assert fd[(1, COL_CENTER_X)].iloc[:20].notna().all()
        assert fd[(1, COL_CENTER_X)].iloc[45:].notna().all()

    def test_anchor_stretch_continuing_another_tags_ant_is_removed(self) -> None:
        # Tag 1's anchors teleport onto an ant that tag 2 held until just
        # before: the classifier misread tag 2 as tag 1.
        n_fill = ANCHOR_PROTECT_READS + 2
        fd, ids = self._frame(n_fill)
        n = len(fd)
        other = np.full(n, np.nan)
        other[10:20] = 600.0
        fd[(2, COL_CENTER_X)] = other
        fd[(2, COL_CENTER_Y)] = np.where(np.isnan(other), np.nan, 100.0)
        fd[(2, COL_ASS_TYPE)] = np.where(np.isnan(other), ASS_TYPE_NONE, 1)
        anchors = np.zeros((n, 2), bool)
        anchors[20 : 20 + ANCHOR_PROTECT_READS, 0] = True
        assert _final_check(fd, [1, 2], SIDE, anchors) == n_fill
        assert fd[(2, COL_CENTER_X)].iloc[10:20].notna().all()

    def test_anchor_stretch_touching_another_ant_at_its_end_stays(self) -> None:
        # Tag 2 walks beside tag 1's anchored stretch the whole time (two
        # sides away) and steps onto its last spot just after it: two ants
        # meeting, not one ant read as two tags.
        n_fill = ANCHOR_PROTECT_READS + 2
        fd, ids = self._frame(n_fill)
        n = len(fd)
        end = 20 + n_fill
        fd[(2, COL_CENTER_X)] = np.full(n, 600.0)
        y2 = np.full(n, 100.0 + 2 * SIDE)
        y2[end : end + 2] = 100.0
        fd[(2, COL_CENTER_Y)] = y2
        fd[(2, COL_ASS_TYPE)] = np.full(n, 1)
        anchors = np.zeros((n, 2), bool)
        anchors[20 : 20 + ANCHOR_PROTECT_READS, 0] = True
        assert _final_check(fd, [1, 2], SIDE, anchors) == 0
        assert fd[(1, COL_CENTER_X)].iloc[20:end].notna().all()

    def test_trim_never_removes_anchors(self) -> None:
        # Same drift as above, but the drifting cells are confident reads of
        # the tag (an ant faster than the bound): nothing to trim.
        fd = self._wander(tail=25, head=0, off_left=True)
        fd.loc[20:44, (1, COL_CENTER_X)] = 100.0 + 2 * SIDE * np.arange(1, 26)
        anchors = np.zeros((len(fd), 1), bool)
        anchors[20:45:3, 0] = True
        assert _final_check(fd, [1], SIDE, anchors) == 0

    def test_stretch_backed_by_enough_anchors_stays(self) -> None:
        n_fill = ANCHOR_PROTECT_READS + 2
        fd, ids = self._frame(n_fill)
        anchors = np.zeros((len(fd), 1), bool)
        anchors[20 : 20 + ANCHOR_PROTECT_READS, 0] = True
        assert _final_check(fd, ids, SIDE, anchors) == 0


class TestOutput:
    def test_columns_attrs_and_metrics(self) -> None:
        t1 = {f: (100.0 + 3.0 * f, 300.0) for f in [*range(40), *range(43, 80)]}
        t2 = {f: (900.0, 900.0) for f in range(80)}  # keeps frames 40-42 indexed
        c, ids, m = clean_tracking_data_default(_raw({1: t1, 2: t2}), nb_tags=3)
        assert list(ids) == [1, 2]
        assert (1, COL_HEADING) in c.columns and (1, COL_HEADING_SRC) in c.columns
        not_read = c[(1, COL_ASS_TYPE)] != ASS_TYPE_ORIGINAL
        assert not_read.any()
        for k in CORNER_COLS:
            assert c.loc[not_read, (1, k)].isna().all()
        assert c.attrs["yoto_clean_mode"] == "default"
        assert c.attrs["yoto_nb_tags"] == 3
        assert m["n_missing_ids"] == 1
        assert "final:" in coverage_line(m)
