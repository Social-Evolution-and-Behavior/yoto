"""MotionStepper: the per-frame step shared by clean's motion fill and live."""

from __future__ import annotations

import numpy as np

from yoto.constants import ASS_TYPE_NONE, ASS_TYPE_ORIGINAL, ASS_TYPE_YOLO_INFERRED
from yoto.fill_motion import MotionStepper, _track_pass

SIDE = 20.0


def _case(seed: int = 0):  # type: ignore[no-untyped-def]
    """Three ants walking, decoded every 5th frame, a box on every frame."""
    rng = np.random.default_rng(seed)
    n, m = 60, 3
    start = np.array([[100.0, 100.0], [400.0, 100.0], [250.0, 400.0]])
    vel = np.array([[4.0, 1.0], [-3.0, 2.0], [0.5, -4.0]])
    true = start[None] + np.arange(n)[:, None, None] * vel[None]
    true = true + rng.normal(0, 0.5, true.shape)
    x = np.full((n, m), np.nan)
    y = np.full((n, m), np.nan)
    t = np.full((n, m), ASS_TYPE_NONE, np.int64)
    by_frame = {}
    k = 0
    for i in range(n):
        boxes, ids = [], []
        for j in range(m):
            if i % 5 == 0:
                x[i, j], y[i, j] = true[i, j]
                t[i, j] = ASS_TYPE_ORIGINAL
            else:
                boxes.append(true[i, j] + rng.normal(0, 0.3, 2))
                ids.append(k)
                k += 1
        if boxes:
            by_frame[i] = (np.asarray(boxes), np.asarray(ids, np.int64))
    tag_ids = np.array([11, 12, 13], np.int64)
    box_read = np.full(k, -1, np.int64)
    box_read[7] = 12  # one box confidently read as another tag
    return x, y, t, np.arange(n), by_frame, tag_ids, box_read


def _manual(x, y, t, frames, by_frame, tag_ids, box_read, forward):  # type: ignore
    n, m = x.shape
    X, Y, T = x.copy(), y.copy(), t.copy()
    B = np.full((n, m), -1, np.int64)
    st = MotionStepper(m, SIDE, forward=forward)
    order = range(n) if forward else range(n - 1, -1, -1)
    for i in order:
        boxes, ids = by_frame.get(frames[i], (np.zeros((0, 2)), np.zeros(0, np.int64)))
        dec = t[i] == ASS_TYPE_ORIGINAL
        r = st.step(
            i,
            np.where(dec, x[i], np.nan),
            np.where(dec, y[i], np.nan),
            boxes,
            ids,
            heading=None,
            box_read=box_read,
            tag_ids=tag_ids,
        )
        for j, b in zip(r.filled, r.box):
            X[i, j], Y[i, j] = boxes[b]
            T[i, j] = ASS_TYPE_YOLO_INFERRED
            B[i, j] = ids[b]
    return X, Y, T, B


def test_stepper_forward_equals_track_pass():
    x, y, t, frames, by_frame, tag_ids, box_read = _case()
    ref = _track_pass(x, y, t, frames, by_frame, SIDE, True, None, box_read, tag_ids)
    got = _manual(x, y, t, frames, by_frame, tag_ids, box_read, True)
    for a, b in zip(ref, got):
        assert np.array_equal(a, b, equal_nan=True)
    assert (ref[2] == ASS_TYPE_YOLO_INFERRED).sum() > 100


def test_stepper_backward_equals_track_pass():
    x, y, t, frames, by_frame, tag_ids, box_read = _case(1)
    ref = _track_pass(x, y, t, frames, by_frame, SIDE, False, None, box_read, tag_ids)
    got = _manual(x, y, t, frames, by_frame, tag_ids, box_read, False)
    for a, b in zip(ref, got):
        assert np.array_equal(a, b, equal_nan=True)


def _seed_two(st: MotionStepper, gap: float) -> None:
    st.step(
        0,
        np.array([100.0, 100.0 + gap]),
        np.array([100.0, 100.0]),
        np.zeros((0, 2)),
        np.zeros(0, np.int64),
    )


def test_stepper_unambiguous_lone_fill():
    st = MotionStepper(2, SIDE)
    _seed_two(st, 500.0)
    r = st.step(
        1,
        np.array([np.nan, 600.0]),
        np.array([np.nan, 100.0]),
        np.array([[101.0, 100.0]]),
        np.array([0]),
    )
    assert list(r.filled) == [0]
    assert list(r.unambiguous) == [True]


def test_stepper_ambiguous_when_two_tags_reach_one_box():
    st = MotionStepper(2, SIDE)
    st.step(
        0,
        np.array([100.0, np.nan]),
        np.array([100.0, np.nan]),
        np.zeros((0, 2)),
        np.zeros(0, np.int64),
    )
    st.add_tags(0)
    # Tag 1 decoded far, then both lost near one box: only tag 0 is near it,
    # but two boxes near tag 0 make its row ambiguous.
    r = st.step(
        1,
        np.array([np.nan, np.nan]),
        np.array([np.nan, np.nan]),
        np.array([[101.0, 100.0], [99.0, 101.0]]),
        np.array([0, 1]),
    )
    assert list(r.filled) == [0]
    assert list(r.unambiguous) == [False]


def test_add_tags_grows_state():
    st = MotionStepper(1, SIDE)
    st.add_tags(2)
    assert len(st.px) == 3 and np.isnan(st.px).all()
    r = st.step(
        0,
        np.array([np.nan, 5.0, np.nan]),
        np.array([np.nan, 5.0, np.nan]),
        np.zeros((0, 2)),
        np.zeros(0, np.int64),
    )
    assert st.px[1] == 5.0 and len(r.filled) == 0
