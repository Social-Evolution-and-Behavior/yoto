"""End-to-end live session: fake camera -> real decode -> real pickle.

Uses a replayed synthetic frame rather than a camera.  The AprilTag C
extension is built from source and absent on CI, so the decode test is
skipped there, matching the other decoder tests in this suite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yoto.live.session import run_live_session
from yoto.live.sinks import FrameResult, PickleSink
from yoto.live.sources import LiveFrame


class _ReplaySource:
    """Serves one synthetic frame forever."""

    def __init__(self, image, start=0):
        self.image = image
        self._n = start

    def open(self):
        pass

    def read(self):
        frame = LiveFrame(self.image, self._n, float(self._n))
        self._n += 1
        return frame

    def close(self):
        pass

    @property
    def describe(self):
        return "replay"


def test_live_session_writes_a_pickle_with_counters_stamped(tmp_path):
    """The full loop, with detection stubbed, must produce a valid pickle.

    This checks the pickle's own shape and its session-counter attrs; it
    does not invoke ``clean`` — see
    ``test_live_pickle_with_dropped_frames_cleans_to_a_contiguous_index``
    for the test that actually pipes a live pickle through ``clean``.
    """
    source = _ReplaySource(np.zeros((32, 32, 3), np.uint8))

    def detect(frame):
        return FrameResult(
            frame_number=frame.frame_number,
            timestamp=frame.timestamp,
            detection_rows=[
                {
                    "frame": frame.frame_number,
                    "tag_id": 42,
                    "center_x": 5.0,
                    "center_y": 6.0,
                    "c0x": 0.0,
                    "c0y": 0.0,
                    "c1x": 1.0,
                    "c1y": 0.0,
                    "c2x": 1.0,
                    "c2y": 1.0,
                    "c3x": 0.0,
                    "c3y": 1.0,
                }
            ],
            yolo_rows=[],
        )

    sink = PickleSink(
        parts_dir=str(tmp_path / "parts"),
        raw_dir=str(tmp_path / "raw"),
        stem="000000",
        source_desc="replay",
        flush_interval=0.0,
    )
    stats = run_live_session(source, detect, [sink], max_frames=10)

    assert stats.processed == 10
    df = pd.read_pickle(sink.final_pkl)
    assert len(df) == 10
    assert df.index.name == "frame"

    from yoto.io import load_corners

    assert load_corners(df, tag_id=42).shape == (10, 4, 2)

    # The session's own counters must survive into the written pickle: this is
    # the chain a user reads afterwards to audit a run, and no unit test
    # crosses all three stages (session finally -> sink hook -> pickle).
    assert df.attrs["yoto_frames_processed"] == 10
    assert df.attrs["yoto_frames_dropped"] == stats.dropped
    assert df.attrs["yoto_frames_failed"] == 0
    assert "yoto_live_ended_utc" in df.attrs


def test_real_decoder_runs_in_the_live_loop_without_raising(tmp_path):
    """The real AprilTag decoder and YOLO bookkeeping inside the session loop.

    Exercises the real AprilTag C extension running inside the live session,
    and verifies that per-frame YOLO sidecars are written. Uses a blank frame
    which decodes to nothing by design; decode correctness is not covered (no
    decodable-tag fixture exists in this repo).
    """
    pytest.importorskip("apriltag")

    from yoto.detection import (
        _build_apriltag_params_simple,
        _create_detector,
        _process_frame_cpu,
    )

    params = _build_apriltag_params_simple()
    detector = _create_detector(params)
    boxes = np.array([[4.0, 4.0, 24.0, 24.0]])

    def detect(frame):
        rows, _quads, yolo_rows = _process_frame_cpu(
            frame.frame_number,
            frame.image,
            boxes,
            frame.image.shape[1],
            frame.image.shape[0],
            0.34,
            params,
            detector,
            confs_np=np.array([0.9], dtype=np.float32),
            save_yolo=True,
            save_quads=False,
        )
        return FrameResult(frame.frame_number, frame.timestamp, rows, yolo_rows)

    sink = PickleSink(
        parts_dir=str(tmp_path / "parts"),
        raw_dir=str(tmp_path / "raw"),
        stem="000000",
        source_desc="replay",
        flush_interval=0.0,
    )
    stats = run_live_session(
        _ReplaySource(np.zeros((32, 32, 3), np.uint8)),
        detect,
        [sink],
        max_frames=3,
    )

    assert stats.processed == 3
    assert stats.failed == 0
    sidecar = sink.final_pkl.replace(".pkl.zst", "_yolo.pkl.zst")
    side = pd.read_pickle(sidecar)
    assert len(side) == 3  # one YOLO box per frame, decoded or not


def test_live_pickle_with_dropped_frames_cleans_to_a_contiguous_index(tmp_path):
    """A sparse live pickle must clean to a contiguous frame axis.

    Live detection is usually slower than the camera, so the *normal* case
    is a session that only produced a detection on a fraction of the
    frames it saw. Regression for the bug where ``PickleSink`` never
    stamped ``yoto_n_frames``: without it, ``_ensure_wide`` has nothing to
    reindex onto, so ``clean`` silently compresses the frame axis down to
    only the frames that had a detection — turning real multi-frame gaps
    into single-index steps, which corrupts every frame-count-based knob
    (``--interpolation-limit``, ``--max-jump-distance``,
    ``--max-consecutive-misses``) without raising anything.
    """
    from yoto.cleaning import clean_tracking_data

    source = _ReplaySource(np.zeros((32, 32, 3), np.uint8))

    # Detect on every 5th frame only (0, 5, 10, ..., 50) — a stand-in for a
    # detector that keeps up with only one frame in five of a live camera.
    def detect(frame):
        rows = []
        if frame.frame_number % 5 == 0:
            rows.append(
                {
                    "frame": frame.frame_number,
                    "tag_id": 42,
                    "center_x": 5.0 + frame.frame_number,
                    "center_y": 6.0,
                    "c0x": 0.0,
                    "c0y": 0.0,
                    "c1x": 1.0,
                    "c1y": 0.0,
                    "c2x": 1.0,
                    "c2y": 1.0,
                    "c3x": 0.0,
                    "c3y": 1.0,
                }
            )
        return FrameResult(
            frame_number=frame.frame_number,
            timestamp=frame.timestamp,
            detection_rows=rows,
            yolo_rows=[],
        )

    sink = PickleSink(
        parts_dir=str(tmp_path / "parts"),
        raw_dir=str(tmp_path / "raw"),
        stem="000000",
        source_desc="replay",
        flush_interval=0.0,
    )
    # 51 frames processed: the session processes 51 unique frames. Due to
    # frame drops by design (the capture thread runs ahead and _LatestSlot.get()
    # returns only the newest frame), the highest frame_number seen is
    # scheduling-dependent and may exceed 50. Only the relational properties
    # (contiguity, consistency with yoto_n_frames) are stable across runs.
    stats = run_live_session(source, detect, [sink], max_frames=51)
    assert stats.processed == 51

    raw = pd.read_pickle(sink.final_pkl)
    # yoto_n_frames is computed as (max_frame_number - min_frame_number + 1)
    # across all frames the detector was called with. It reflects the true
    # span of the session, not just the sparse frames that had detections.
    # Which frames have detections depends on the detector's logic
    # (every 5th frame here) plus thread scheduling when drops occur.
    n_frames = raw.attrs["yoto_n_frames"]
    # Raw pickle only has rows for frames with detections (the sparse case).
    # yoto_n_frames must span at least the max detection frame.
    assert n_frames >= raw.index.max() + 1
    raw_row_count = len(raw)
    assert raw_row_count >= 1  # At least some detections exist

    cleaned, _distances, _metrics = clean_tracking_data(raw, min_detections=5)

    # After cleaning, the frame axis must be contiguous and span the full range.
    assert cleaned.index.min() == 0
    assert cleaned.index.max() == n_frames - 1
    assert list(cleaned.index) == list(range(n_frames))
    # Cleaned row count must equal the full frame span: every frame in the
    # axis is present (with NaN detections for frames without tags).
    # This assertion proves the axis was NOT compressed to only the frames
    # with detections — the regression test for the bug.
    assert len(cleaned) == n_frames
    assert len(cleaned) > raw_row_count


def test_attaching_at_a_high_camera_frame_number_does_not_oom_clean(tmp_path):
    """Regression for the OOM: attaching to a camera already deep into its
    lifetime must not make ``clean`` allocate an axis sized to the camera's
    absolute frame count.

    Before the fix, ``yoto_n_frames`` was stamped as
    ``last_frame_number + 1`` using the camera's *absolute* frame number, so
    a session that attached at frame 40,000 and tracked 51 frames produced
    ``yoto_n_frames == 40051`` — ``clean`` would then try to allocate a
    40,051-row frame per tag column. This test drives a session whose
    frames start at 40,000 and asserts the row count explicitly, so a
    regression back to the camera's absolute numbering is loud.
    """
    from yoto.cleaning import clean_tracking_data

    start = 40000
    source = _ReplaySource(np.zeros((32, 32, 3), np.uint8), start=start)

    # Detect on every 5th frame only, same as the contiguity test above.
    def detect(frame):
        rows = []
        if frame.frame_number % 5 == 0:
            rows.append(
                {
                    "frame": frame.frame_number,
                    "tag_id": 42,
                    "center_x": 5.0 + frame.frame_number,
                    "center_y": 6.0,
                    "c0x": 0.0,
                    "c0y": 0.0,
                    "c1x": 1.0,
                    "c1y": 0.0,
                    "c2x": 1.0,
                    "c2y": 1.0,
                    "c3x": 0.0,
                    "c3y": 1.0,
                }
            )
        return FrameResult(
            frame_number=frame.frame_number,
            timestamp=frame.timestamp,
            detection_rows=rows,
            yolo_rows=[],
        )

    sink = PickleSink(
        parts_dir=str(tmp_path / "parts"),
        raw_dir=str(tmp_path / "raw"),
        stem="000000",
        source_desc="replay",
        flush_interval=0.0,
    )
    # 51 frames processed: the session processes 51 frames starting from
    # frame 40000. Frame numbers are relabeled session-relative (0..50) and
    # yoto_frame_offset records the camera's original offset. Due to frame
    # drops, the highest session-relative frame seen is scheduling-dependent
    # but must be at most 50 when 51 frames are processed from a starting
    # point. The key property is that yoto_n_frames is much smaller than
    # the camera's absolute frame count, which is what prevents OOM.
    stats = run_live_session(source, detect, [sink], max_frames=51)
    assert stats.processed == 51

    raw = pd.read_pickle(sink.final_pkl)
    # The stored axis is session-relative, not the camera's absolute
    # lifetime count. Verify offset is correctly set.
    assert raw.attrs["yoto_frame_offset"] == start
    # yoto_n_frames must be small (not the camera's absolute frame count):
    # this is the guard against OOM. It should be at most around 51, not
    # 40051 which would be the OOM bug.
    n_frames = raw.attrs["yoto_n_frames"]
    assert n_frames <= 60  # Well under 100; the OOM bug would be ~40051
    # Raw pickle only has rows where (session_relative_frame % 5 == 0),
    # so its max must be less than or equal to the full frame span.
    assert n_frames >= raw.index.max() + 1
    assert list(raw.index) == [i for i in range(n_frames) if i % 5 == 0]

    cleaned, _distances, _metrics = clean_tracking_data(raw, min_detections=5)

    assert cleaned.index.min() == 0
    assert cleaned.index.max() == n_frames - 1
    assert list(cleaned.index) == list(range(n_frames))
    assert len(cleaned) == n_frames
