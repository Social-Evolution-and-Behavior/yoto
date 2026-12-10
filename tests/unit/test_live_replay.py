"""Replaying a recorded session through the estimator, to measure it."""

from __future__ import annotations

import pandas as pd
import pytest

from yoto.constants import COL_CENTER_X, COL_CENTER_Y, COL_FRAME
from yoto.live.track import TRACK_DEFAULTS


@pytest.fixture(autouse=True)
def _colony_floor_of_one(monkeypatch):
    """These recordings start a tag with a few decodes; the colony floor
    has its own tests in test_live_track.py."""
    import yoto.live.track as tr

    monkeypatch.setattr(tr, "LIVE_COLONY_MIN_DECODES", 1)


def _raw(rows):
    """Long-format raw pickle: (frame, tag_id, x, y) tuples."""
    return pd.DataFrame(
        [
            {COL_FRAME: f, "tag_id": t, COL_CENTER_X: x, COL_CENTER_Y: y}
            for f, t, x, y in rows
        ]
    ).set_index(COL_FRAME)


def _yolo(rows):
    """The _yolo sidecar: (frame, x, y, decoded) tuples."""
    if not rows:
        return pd.DataFrame(index=pd.Index([], name=COL_FRAME))
    return pd.DataFrame(
        [
            {
                COL_FRAME: f,
                "box_x1": x - 10.0,
                "box_y1": y - 10.0,
                "box_x2": x + 10.0,
                "box_y2": y + 10.0,
                COL_CENTER_X: x,
                COL_CENTER_Y: y,
                "confidence": 0.9,
                "decoded": d,
                "tag_id": -1,
            }
            for f, x, y, d in rows
        ]
    ).set_index(COL_FRAME)


def _frames(count, step=0.2):
    return pd.DataFrame(
        [{COL_FRAME: i, "timestamp": 1000.0 + i * step} for i in range(count)]
    ).set_index(COL_FRAME)


def test_a_gap_that_reopens_becomes_one_measured_prediction():
    from yoto.live.replay import replay

    # Tag 7 moves 10 px per frame, misses frame 3, and is decoded again
    # at frame 4 where it truly is.  The estimator's frame-4 answer is a
    # prediction, and frame 4's decode is the truth for it.
    raw = _raw(
        [
            (0, 7, 50.0, 60.0),
            (1, 7, 60.0, 60.0),
            (2, 7, 70.0, 60.0),
            (4, 7, 90.0, 60.0),
        ]
    )
    rows = replay(raw, _yolo([]), _frames(5), TRACK_DEFAULTS._replace(fill=False))

    measured = [r for r in rows if r.frame == 4 and r.tag_id == "7"]
    assert len(measured) == 1
    assert measured[0].source == "predicted"
    assert measured[0].true_x == 90.0
    # The motion fill's velocity is 7.5 px/frame after three decodes 10 px
    # apart (alpha-beta from rest), 2 frames since the frame-2 decode:
    # 70 + 15 = 85, so 5 px short of the truth.
    assert abs(measured[0].error_px - 5.0) < 1e-6


def test_a_fill_that_lands_on_the_wrong_ant_is_counted_as_error():
    from yoto.live.replay import replay

    # Tag 7 sits still at (50, 60) but an undecoded box 25 px away is the
    # only candidate at frame 3.  Frame 4 re-decodes tag 7 where it
    # really is, so the fill is provably wrong by 25 px.
    raw = _raw(
        [
            (0, 7, 50.0, 60.0),
            (1, 7, 50.0, 60.0),
            (2, 7, 50.0, 60.0),
            (4, 7, 50.0, 60.0),
        ]
    )
    for col, value in zip(
        ("c0x", "c0y", "c1x", "c1y", "c2x", "c2y", "c3x", "c3y"),
        (40.0, 70.0, 60.0, 70.0, 60.0, 50.0, 40.0, 50.0),
    ):
        raw[col] = value

    rows = replay(
        raw,
        _yolo([(3, 75.0, 60.0, False), (4, 75.0, 60.0, False)]),
        _frames(5),
        TRACK_DEFAULTS,
    )

    measured = [r for r in rows if r.frame == 4 and r.tag_id == "7"]
    assert len(measured) == 1
    assert measured[0].source == "yolo"
    assert abs(measured[0].error_px - 25.0) < 1.0


def test_a_tag_decoded_on_every_frame_produces_no_measurements():
    from yoto.live.replay import replay

    raw = _raw([(i, 7, 50.0 + i * 10.0, 60.0) for i in range(5)])
    rows = replay(raw, _yolo([]), _frames(5), TRACK_DEFAULTS)

    assert rows == [], "a healthy track has nothing to measure"


def test_the_summary_reports_each_source_separately():
    from yoto.live.replay import ReplayRow, summarise

    rows = [
        ReplayRow(4, "7", "predicted", 0.4, 90.0, 60.0, 92.0, 60.0, 2.0),
        ReplayRow(8, "7", "predicted", 0.4, 90.0, 60.0, 98.0, 60.0, 8.0),
        ReplayRow(9, "8", "yolo", 0.2, 10.0, 10.0, 11.0, 10.0, 1.0),
    ]
    text = summarise(rows)

    assert "predicted" in text
    assert "yolo" in text
    assert "2" in text, "the count per source is reported"


def test_the_summary_reports_millimetres_when_the_scale_is_known():
    from yoto.live.replay import ReplayRow, summarise

    rows = [ReplayRow(4, "7", "predicted", 0.4, 90.0, 60.0, 100.0, 60.0, 10.0)]
    text = summarise(rows, mm_per_px=0.5)

    assert "mm" in text


def test_the_summary_says_so_when_there_is_nothing_to_measure():
    from yoto.live.replay import summarise

    assert "nothing" in summarise([]).lower()


def _replay_args(pickle_path, **track_overrides):
    """A ``run_replay`` args namespace with every ``--track-*`` unset."""
    import argparse

    args = argparse.Namespace(
        pickle=str(pickle_path),
        mm_per_px=None,
        csv=None,
        track_horizon_s=None,
        track_max_speed=None,
        track_fill=None,
    )
    for key, value in track_overrides.items():
        setattr(args, key, value)
    return args


def _stationary_gap_session(tmp_path):
    """A stationary tag that misses frame 1, with an undecoded box beside it.

    The recording was made with ``track_fill`` off, so replaying it with
    its own provenance fills nothing; with ``--track-fill True`` the tag is
    filled onto the box.  That difference is what lets a test tell which
    config was actually used.
    """
    raw = _raw([(0, 7, 50.0, 60.0), (2, 7, 50.0, 60.0)])
    for col, value in zip(
        ("c0x", "c0y", "c1x", "c1y", "c2x", "c2y", "c3x", "c3y"),
        (40.0, 70.0, 60.0, 70.0, 60.0, 50.0, 40.0, 50.0),
    ):
        raw[col] = value
    raw.attrs["yoto_track_fill"] = False

    pickle_path = tmp_path / "session.pkl"
    raw.to_pickle(pickle_path)
    _yolo([(1, 52.0, 60.0, False)]).to_pickle(tmp_path / "session_yolo.pkl")
    _frames(3).to_pickle(tmp_path / "session_frames.pkl")
    return pickle_path


def test_replay_uses_the_recordings_provenance_when_no_flag_is_given(tmp_path, capsys):
    from yoto.live.replay import run_replay

    pickle_path = _stationary_gap_session(tmp_path)
    run_replay(_replay_args(pickle_path))

    out = capsys.readouterr().out
    assert "from the recording" in out
    # track_fill=False (from attrs): the box beside the tag was not used.
    assert not any(line.startswith("yolo") for line in out.splitlines())


def test_an_explicit_flag_still_wins_over_the_recordings_provenance(tmp_path, capsys):
    from yoto.live.replay import run_replay

    pickle_path = _stationary_gap_session(tmp_path)
    run_replay(_replay_args(pickle_path, track_fill=True))

    out = capsys.readouterr().out
    assert "from --track-* flags" in out
    assert any(line.startswith("yolo") for line in out.splitlines())
