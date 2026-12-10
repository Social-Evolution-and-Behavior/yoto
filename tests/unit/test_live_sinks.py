"""Tests for live detection sinks."""

from __future__ import annotations

import os

import pandas as pd

import pytest

from yoto.constants import CORNER_COLS, COL_CENTER_X, COL_CENTER_Y, COL_FRAME
from yoto.io import load_corners
from yoto.live.sinks import FrameResult, PickleSink


def _detection_row(frame: int, tag_id: int):
    row = {
        COL_FRAME: frame,
        "tag_id": tag_id,
        COL_CENTER_X: 10.0 + frame,
        COL_CENTER_Y: 20.0 + frame,
    }
    for i, col in enumerate(CORNER_COLS):
        row[col] = float(i)
    return row


def _yolo_row(frame: int):
    return {
        COL_FRAME: frame,
        "box_x1": 1.0,
        "box_y1": 2.0,
        "box_x2": 3.0,
        "box_y2": 4.0,
        COL_CENTER_X: 2.0,
        COL_CENTER_Y: 3.0,
        "confidence": 0.9,
        "decoded": True,
        "tag_id": 7,
    }


def _result(frame: int):
    return FrameResult(
        frame_number=frame,
        timestamp=float(frame),
        detection_rows=[_detection_row(frame, 42)],
        yolo_rows=[_yolo_row(frame)],
    )


def _make_sink(tmp_path, **kw):
    return PickleSink(
        parts_dir=str(tmp_path / "parts"),
        raw_dir=str(tmp_path / "raw"),
        stem="000000",
        source_desc="motif://host/serial",
        **kw,
    )


def test_flush_interval_zero_writes_one_part_per_frame(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.handle(_result(0))
    sink.handle(_result(1))
    parts = sorted(os.listdir(tmp_path / "parts"))
    assert "part000.pkl.zst" in parts
    assert "part000_yolo.pkl.zst" in parts
    assert "part001.pkl.zst" in parts
    sink.close()


def test_large_flush_interval_buffers_until_close(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=1e6)
    sink.handle(_result(0))
    sink.handle(_result(1))
    # Nothing flushed yet: the interval has not elapsed.
    assert not os.path.exists(tmp_path / "parts" / "part000.pkl.zst")
    sink.close()
    assert os.path.exists(tmp_path / "parts" / "part000.pkl.zst")


def test_close_concatenates_parts_into_the_final_pickle(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    for frame in range(3):
        sink.handle(_result(frame))
    sink.close()

    df = pd.read_pickle(sink.final_pkl)
    assert list(df.index) == [0, 1, 2]
    assert df.index.name == COL_FRAME
    assert list(df["tag_id"]) == [42, 42, 42]
    # Corners round-trip through the documented reader.
    assert load_corners(df, tag_id=42).shape == (3, 4, 2)


def test_final_pickle_schema_matches_offline_detect(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.handle(_result(0))
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert list(df.columns) == ["tag_id", COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS]
    for col in CORNER_COLS:
        assert df[col].dtype == "float32"


def test_final_pickle_carries_live_attrs(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0, attrs={"yoto_frames_dropped": 5})
    sink.handle(_result(0))
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert df.attrs["yoto_stage"] == "detect"
    assert df.attrs["yoto_pipeline"] == "live"
    assert df.attrs["yoto_live_source"] == "motif://host/serial"
    assert df.attrs["yoto_frames_dropped"] == 5


def test_yolo_sidecar_is_written_next_to_the_pickle(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.handle(_result(0))
    sink.close()
    sidecar = sink.final_pkl.replace(".pkl.zst", "_yolo.pkl.zst")
    assert os.path.exists(sidecar)
    side = pd.read_pickle(sidecar)
    assert side.attrs["yoto_kind"] == "yolo_boxes"
    assert list(side["confidence"]) == [0.9]


def test_empty_session_writes_a_readable_empty_pickle(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert df.empty
    assert list(df.columns) == ["tag_id", COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS]


def test_parts_are_replaced_atomically_leaving_no_temp_files(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.handle(_result(0))
    sink.close()
    leftovers = [n for n in os.listdir(tmp_path / "parts") if ".tmp" in n]
    assert leftovers == []


def test_yoto_video_prefers_the_recording_filename(tmp_path):
    # yoto_video must be a real path, not an abspath-mangled source URL.
    sink = _make_sink(
        tmp_path,
        flush_interval=0.0,
        attrs={"yoto_recording_filename": "/data/rec01/000000.mp4"},
    )
    sink.handle(_result(0))
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert df.attrs["yoto_video"] == "/data/rec01/000000.mp4"


def test_update_attrs_reaches_the_written_pickle(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.handle(_result(0))
    sink.update_attrs({"yoto_frames_processed": 99})
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert df.attrs["yoto_frames_processed"] == 99


def test_close_stamps_yoto_n_frames_from_the_highest_frame_seen(tmp_path):
    # Regression: without this, clean_tracking_data's _ensure_wide has no
    # attrs["yoto_n_frames"] to reindex onto, and silently compresses the
    # frame axis to only the frames a tag was actually detected on.
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.handle(_result(0))
    sink.handle(_result(5))
    sink.handle(_result(10))
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert df.attrs["yoto_n_frames"] == 11

    sidecar = sink.final_pkl.replace(".pkl.zst", "_yolo.pkl.zst")
    side = pd.read_pickle(sidecar)
    assert side.attrs["yoto_n_frames"] == 11


def test_close_stamps_zero_frames_when_nothing_was_ever_handled(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert df.attrs["yoto_n_frames"] == 0


def test_yoto_n_frames_survives_attrs_passed_into_the_constructor(tmp_path):
    # extra is built as {..., **self.attrs, "yoto_n_frames": n_frames} —
    # confirm a caller-supplied attrs dict can never shadow the computed
    # value even if it happens to carry the same key.
    sink = _make_sink(tmp_path, flush_interval=0.0, attrs={"yoto_n_frames": 999999})
    sink.handle(_result(0))
    sink.handle(_result(2))
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert df.attrs["yoto_n_frames"] == 3


def test_partial_flush_failure_does_not_duplicate_main_rows(tmp_path, monkeypatch):
    """If the _yolo part write fails after the main part write succeeds,
    the main rows must not be re-emitted (and duplicated) on the next
    flush — each buffer is cleared right after its own write."""
    sink = _make_sink(tmp_path, flush_interval=0.0)

    calls = {"n": 0}
    real_write = sink._write_atomic

    def _flaky_write(df, path):
        calls["n"] += 1
        if calls["n"] == 2:  # the first part's _yolo write
            raise OSError("disk full (simulated)")
        real_write(df, path)

    monkeypatch.setattr(sink, "_write_atomic", _flaky_write)

    with pytest.raises(OSError):
        sink.handle(_result(0))  # flush_interval=0.0 flushes immediately

    monkeypatch.setattr(sink, "_write_atomic", real_write)
    sink.handle(_result(1))
    sink.close()

    df = pd.read_pickle(sink.final_pkl)
    # Frame 0's row must appear exactly once, not duplicated by a re-flush.
    assert list(df.index) == [0, 1]


# -- frame-axis rebasing (Fix 1) --------------------------------------------


def test_rows_are_rebased_to_a_session_relative_frame_axis(tmp_path):
    # A camera already 40,000 frames into its lifetime must not make the
    # persisted pickle allocate a 40,000-row axis: the stored index starts
    # at 0 and yoto_frame_offset records what was subtracted.
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.handle(_result(40000))
    sink.handle(_result(40005))
    sink.handle(_result(40010))
    sink.close()

    df = pd.read_pickle(sink.final_pkl)
    assert list(df.index) == [0, 5, 10]
    assert df.attrs["yoto_frame_offset"] == 40000
    assert df.attrs["yoto_n_frames"] == 11  # 40010 - 40000 + 1

    sidecar = sink.final_pkl.replace(".pkl.zst", "_yolo.pkl.zst")
    side = pd.read_pickle(sidecar)
    assert list(side.index) == [0, 5, 10]
    assert side.attrs["yoto_frame_offset"] == 40000
    assert side.attrs["yoto_n_frames"] == 11


def test_frame_offset_recovers_the_original_absolute_frame_numbers(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    absolute_frames = [40000, 40005, 40010]
    for frame in absolute_frames:
        sink.handle(_result(frame))
    sink.close()

    df = pd.read_pickle(sink.final_pkl)
    offset = df.attrs["yoto_frame_offset"]
    assert [idx + offset for idx in df.index] == absolute_frames


def test_frame_offset_is_zero_for_an_empty_session(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0)
    sink.close()
    df = pd.read_pickle(sink.final_pkl)
    assert df.attrs["yoto_frame_offset"] == 0
    assert df.attrs["yoto_n_frames"] == 0


def test_rebasing_does_not_mutate_the_caller_frame_result(tmp_path):
    # Another sink receiving the same FrameResult must still see the
    # camera's absolute frame numbers.
    sink = _make_sink(tmp_path, flush_interval=0.0)
    result = _result(40000)
    original_frame_values = [row[COL_FRAME] for row in result.detection_rows]
    sink.handle(result)
    sink.close()
    assert [row[COL_FRAME] for row in result.detection_rows] == original_frame_values
    assert original_frame_values == [40000]


# -- disk-full guard (Fix 2) -------------------------------------------------


def test_failed_flush_advances_the_flush_clock(tmp_path, monkeypatch):
    # A failing flush must be retried on the normal interval, not on every
    # subsequent frame -- otherwise a full disk turns into a per-frame spin
    # on top of the pre-existing failure.
    sink = _make_sink(tmp_path, flush_interval=100.0)

    def _always_fails():
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(sink, "_flush", _always_fails)

    # Force the interval to elapse so a flush is attempted.
    sink.handle(_result(0))
    sink._last_flush -= 200.0
    before = sink._last_flush
    with pytest.raises(OSError):
        sink.handle(_result(1))
    assert sink._last_flush > before


def test_failing_flush_bounds_buffer_growth_and_reports_the_failure(
    tmp_path, caplog, monkeypatch
):
    sink = _make_sink(tmp_path, flush_interval=0.0, max_buffered_rows=50)

    def _always_fails(df, path):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(sink, "_write_atomic", _always_fails)

    caplog.set_level("WARNING")
    for frame in range(80):
        with pytest.raises(OSError):
            sink.handle(_result(frame))

    # The failure is reported on every call (never silently swallowed)...
    assert len(sink._detections) <= 50
    assert len(sink._yolo) <= 50
    # ...and the buffer bound itself is logged, not silently enforced.
    assert any("buffer exceeded" in rec.message for rec in caplog.records)


def test_the_frames_table_records_one_timestamp_per_processed_frame(tmp_path):
    import pandas as pd

    from yoto.live.sinks import FrameResult, PickleSink

    sink = PickleSink(
        parts_dir=str(tmp_path / "parts"),
        raw_dir=str(tmp_path / "raw"),
        stem="run",
        source_desc="test://cam",
        flush_interval=0.0,
    )
    # Camera frames 100, 101, 103 — one dropped — at known wall times.
    for number, stamp in ((100, 1000.0), (101, 1000.2), (103, 1000.6)):
        sink.handle(FrameResult(number, stamp, [], []))
    sink.close()

    frames = pd.read_pickle(sink.frames_pkl)
    # The frame axis is session-relative, like the main pickle's.
    assert list(frames.index) == [0, 1, 3]
    assert list(frames["timestamp"]) == [1000.0, 1000.2, 1000.6]


def test_the_frames_table_is_written_even_when_no_tag_was_ever_seen(tmp_path):
    import pandas as pd

    from yoto.live.sinks import FrameResult, PickleSink

    sink = PickleSink(
        parts_dir=str(tmp_path / "parts"),
        raw_dir=str(tmp_path / "raw"),
        stem="run",
        source_desc="test://cam",
    )
    sink.handle(FrameResult(0, 500.0, [], []))
    sink.close()

    frames = pd.read_pickle(sink.frames_pkl)
    assert len(frames) == 1
    assert frames.attrs["yoto_kind"] == "frame_times"


def test_an_empty_session_still_writes_an_empty_frames_table(tmp_path):
    import pandas as pd

    from yoto.live.sinks import PickleSink

    sink = PickleSink(
        parts_dir=str(tmp_path / "parts"),
        raw_dir=str(tmp_path / "raw"),
        stem="run",
        source_desc="test://cam",
    )
    sink.close()

    frames = pd.read_pickle(sink.frames_pkl)
    assert list(frames.columns) == ["timestamp"]
    assert len(frames) == 0


# -- classifier logits ---------------------------------------------------------


class _Clf:
    path = "/models/fake_tag_classifier.pt"
    family = "tag36h11"
    n_ids = 587
    n_logits = 37


def _clf_result(frame: int, n_boxes: int):
    import numpy as np

    rows = []
    for k in range(n_boxes):
        r = _yolo_row(frame)
        r["decoded"] = k == 0
        r["tag_id"] = 7 if k == 0 else None
        r["clf_tag_id"] = 7
        r["clf_confidence"] = 0.9
        r["clf_tag_prob"] = 0.99
        r["clf_bit_margin"] = 3.0
        r["clf_tag_logit"] = 5.0
        rows.append(r)
    logits = np.full((n_boxes, 37), frame + 0.5, np.float16)
    return FrameResult(frame, float(frame), [], rows, clf_logits=logits)


def _check_logits(sink):
    import numpy as np

    from yoto.io import strip_pickle_ext
    from yoto.tag_decode import load_verification_logits

    yolo = pd.read_pickle(sink.final_pkl[: -len(".pkl.zst")] + "_yolo.pkl.zst")
    z = np.load(strip_pickle_ext(sink.final_pkl) + "_clf_logits.npz")
    assert z["logits"].shape == (len(yolo), 37)
    assert list(z["frame"]) == list(yolo.index)
    assert str(z["model"]) == _Clf.path and str(z["family"]) == "tag36h11"
    assert int(z["n_ids"]) == 587
    # Row k carries its own frame's logits.
    assert list(z["logits"][:, 0].astype(float)) == [f + 10.5 for f in yolo.index]
    assert "clf_confidence" in yolo.columns
    mask = ~yolo["decoded"].astype(bool).to_numpy()
    logits, codebook = load_verification_logits(sink.final_pkl, yolo, mask)
    assert logits is not None and codebook is not None
    assert logits.shape[0] == int(mask.sum())


def test_pickle_sink_writes_clf_logits_aligned(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=1e9, clf=_Clf())
    for f, n in ((10, 2), (11, 0), (12, 3)):
        sink.handle(_clf_result(f, n))
    sink.close()
    _check_logits(sink)


def test_pickle_sink_clf_logits_survive_parts(tmp_path):
    sink = _make_sink(tmp_path, flush_interval=0.0, clf=_Clf())
    for f, n in ((10, 2), (11, 0), (12, 3)):
        sink.handle(_clf_result(f, n))
    assert any(p.endswith("_clf_logits.npz") for p in os.listdir(tmp_path / "parts"))
    sink.close()
    _check_logits(sink)


def test_pickle_sink_drops_logits_with_rows(tmp_path):
    import numpy as np

    from yoto.io import strip_pickle_ext

    sink = _make_sink(tmp_path, flush_interval=1e9, clf=_Clf(), max_buffered_rows=4)
    for f, n in ((10, 2), (11, 2), (12, 3)):
        sink.handle(_clf_result(f, n))
    sink.close()
    yolo = pd.read_pickle(sink.final_pkl[: -len(".pkl.zst")] + "_yolo.pkl.zst")
    z = np.load(strip_pickle_ext(sink.final_pkl) + "_clf_logits.npz")
    assert len(yolo) == 4 == len(z["logits"])
    assert list(z["frame"]) == list(yolo.index)


def test_pickle_sink_without_classifier_writes_no_logits(tmp_path):
    from yoto.io import strip_pickle_ext

    sink = _make_sink(tmp_path, flush_interval=1e9)
    sink.handle(_result(3))
    sink.close()
    assert not os.path.exists(strip_pickle_ext(sink.final_pkl) + "_clf_logits.npz")


def test_failed_logits_write_never_duplicates_rows(tmp_path, monkeypatch):
    import numpy as np

    import yoto.live.sinks as sinks_mod
    from yoto.io import strip_pickle_ext

    real = sinks_mod.np.savez
    state = {"fail": 1}

    def flaky(*a, **k):
        if state["fail"]:
            state["fail"] -= 1
            raise OSError("disk full")
        return real(*a, **k)

    monkeypatch.setattr(sinks_mod.np, "savez", flaky)
    sink = _make_sink(tmp_path, flush_interval=0.0, clf=_Clf())
    for f, n in ((10, 2), (11, 1), (12, 3)):
        try:
            sink.handle(_clf_result(f, n))
        except OSError:
            pass
    sink.close()
    yolo = pd.read_pickle(sink.final_pkl[: -len(".pkl.zst")] + "_yolo.pkl.zst")
    z = np.load(strip_pickle_ext(sink.final_pkl) + "_clf_logits.npz")
    assert len(yolo) == len(z["logits"]) == 6
    assert list(z["frame"]) == list(yolo.index)
