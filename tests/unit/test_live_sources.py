"""Tests for live frame sources and source-spec parsing."""

from __future__ import annotations

import numpy as np
import pytest

from yoto.exceptions import LiveSessionError
from yoto.live.sources import (
    LiveFrame,
    MotifSource,
    OpenCVSource,
    parse_source,
)


def test_parse_source_motif_url():
    src = parse_source("motif://os-motif05/40284280", api_key="k")
    assert isinstance(src, MotifSource)
    assert src.host == "os-motif05"
    assert src.serial == "40284280"


def test_parse_source_webcam_index():
    src = parse_source("0")
    assert isinstance(src, OpenCVSource)
    assert src.spec == 0


def test_parse_source_url():
    src = parse_source("rtsp://cam.local/stream")
    assert isinstance(src, OpenCVSource)
    assert src.spec == "rtsp://cam.local/stream"


def test_parse_source_motif_requires_api_key():
    with pytest.raises(LiveSessionError, match="API key"):
        parse_source("motif://os-motif05/40284280")


def test_parse_source_motif_rejects_malformed_url():
    with pytest.raises(LiveSessionError, match="motif://"):
        parse_source("motif://os-motif05", api_key="k")


def test_describe_never_contains_the_api_key():
    src = parse_source("motif://os-motif05/40284280", api_key="supersecret")
    assert "supersecret" not in src.describe
    assert "os-motif05" in src.describe


class _StubStream:
    """Stands in for a motifapi ImageStreamer."""

    def __init__(self, frames):
        self._frames = list(frames)

    def get_next_image(self, copy=False):
        return self._frames.pop(0)


def test_motif_source_converts_bayer_and_passes_frame_number(monkeypatch):
    # An 8x8 Bayer mosaic converts to an 8x8x3 BGR frame.
    bayer = np.full((8, 8), 128, np.uint8)
    md = {"frame_number": 4242, "timestamp": 1234.5}

    src = MotifSource("host", "serial", "key", bayer="BayerBG2BGR")
    src._stream = _StubStream([(bayer, md)])
    src._bayer_code = __import__("cv2").COLOR_BayerBG2BGR

    frame = src.read()
    assert isinstance(frame, LiveFrame)
    assert frame.image.shape == (8, 8, 3)
    assert frame.frame_number == 4242
    assert frame.timestamp == pytest.approx(1234.5)


def test_motif_source_bayer_none_passes_frame_through():
    bgr = np.zeros((4, 4, 3), np.uint8)
    src = MotifSource("host", "serial", "key", bayer="none")
    src._stream = _StubStream([(bgr, {"frame_number": 1, "timestamp": 0.0})])
    src._bayer_code = src._resolve_bayer_code()
    assert src._bayer_code is None
    assert src.read().image.shape == (4, 4, 3)


def test_motif_source_rejects_unknown_bayer_code():
    src = MotifSource("host", "serial", "key", bayer="NotAThing")
    with pytest.raises(LiveSessionError, match="not an OpenCV conversion"):
        src._resolve_bayer_code()


# ---------------------------------------------------------------------------
# Replaying a recording directory as though it were the camera
# ---------------------------------------------------------------------------


def _make_recording(
    root,
    chunks=(3, 2),
    start_number=5164781,
    start_time=1.79e9,
    fps=10.0,
    sidecars=True,
):
    """A synthetic Motif recording: numbered chunks plus npz sidecars."""
    import cv2

    root.mkdir(parents=True, exist_ok=True)
    number, stamp = start_number, start_time
    for i, count in enumerate(chunks):
        writer = cv2.VideoWriter(
            str(root / f"{i:06d}.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (64, 48),
        )
        for k in range(count):
            writer.write(np.full((48, 64, 3), (i * 40 + k * 10) % 255, np.uint8))
        writer.release()
        if sidecars:
            np.savez(
                root / f"{i:06d}.npz",
                frame_number=np.arange(number, number + count, dtype=np.int64),
                frame_time=stamp + np.arange(count, dtype=np.float64) / fps,
            )
        number += count
        stamp += count / fps
    return root


def _drain(src, limit=50):
    frames = []
    try:
        for _ in range(limit):
            frames.append(src.read())
    except LiveSessionError:
        pass
    return frames


def test_a_directory_is_replayed_as_a_live_source(tmp_path):
    from yoto.live.sources import DirectorySource

    src = parse_source(str(_make_recording(tmp_path / "rec")))
    assert isinstance(src, DirectorySource)
    assert src.describe == f"dir:{tmp_path / 'rec'}"


def test_replay_carries_the_cameras_own_frame_numbers_across_chunks(tmp_path):
    # The sidecar's numbering is the point: a long recording starts
    # millions of frames in, which is exactly what the pickle's
    # session-relative rebasing has to cope with.  A counter from zero
    # would never exercise it.
    src = parse_source(str(_make_recording(tmp_path / "rec")), replay_speed=0)
    src.open()
    frames = _drain(src)
    src.close()

    assert [f.frame_number for f in frames] == [
        5164781,
        5164782,
        5164783,
        5164784,
        5164785,
    ]


def test_replay_carries_the_original_capture_timestamps(tmp_path):
    # Elapsed time drives the track estimator's horizon, so the gaps the
    # camera produced must survive the replay rather than being
    # re-invented from the wall clock.
    src = parse_source(str(_make_recording(tmp_path / "rec")), replay_speed=0)
    src.open()
    frames = _drain(src)
    src.close()

    gaps = [round(b.timestamp - a.timestamp, 3) for a, b in zip(frames, frames[1:])]
    assert gaps == [0.1, 0.1, 0.1, 0.1], "10 fps, including across the chunk join"


def test_a_finished_replay_says_so_rather_than_hanging(tmp_path):
    # Nothing else can notice a source that stopped delivering: the
    # session's frame-counted watchdog only advances when a frame
    # arrives, so the source has to report this itself.
    src = parse_source(str(_make_recording(tmp_path / "rec")), replay_speed=0)
    src.open()
    assert src.finished is False
    _drain(src)
    assert src.finished is True

    with pytest.raises(LiveSessionError, match="End of recording"):
        src.read()
    src.close()


def test_a_looping_replay_starts_again_and_never_finishes(tmp_path):
    src = parse_source(
        str(_make_recording(tmp_path / "rec", chunks=(2,))),
        replay_speed=0,
        replay_loop=True,
    )
    src.open()
    numbers = [src.read().frame_number for _ in range(5)]
    src.close()

    assert numbers == [5164781, 5164782, 5164781, 5164782, 5164781]
    assert src.finished is False


def test_replay_without_sidecars_still_works(tmp_path):
    # A directory of plain videos is a useful source too; it just cannot
    # reproduce the camera's numbering.
    src = parse_source(
        str(_make_recording(tmp_path / "rec", sidecars=False)), replay_speed=0
    )
    src.open()
    frames = _drain(src)
    src.close()

    assert [f.frame_number for f in frames] == [0, 1, 2, 3, 4]
    assert len({f.timestamp for f in frames}) == 5, "timestamps still advance"


def test_a_directory_with_no_chunks_says_what_it_wanted(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "metadata.yaml").write_text("title: nothing\n")

    src = parse_source(str(empty))
    with pytest.raises(LiveSessionError, match="000000.mp4"):
        src.open()


def test_real_time_pacing_follows_the_recordings_own_clock(tmp_path):
    # speed is a divisor on the recording's elapsed time, so 10x on a
    # 0.1 s gap is 0.01 s — fast enough to assert without a slow test.
    import time

    src = parse_source(
        str(_make_recording(tmp_path / "rec", chunks=(4,))), replay_speed=10.0
    )
    src.open()
    started = time.monotonic()
    _drain(src)
    elapsed = time.monotonic() - started
    src.close()

    # Three 0.1 s gaps at 10x = 0.03 s, and it must not be instant.
    assert elapsed >= 0.02, f"replay was not paced at all ({elapsed:.3f}s)"
    assert elapsed < 2.0, f"replay ignored the speed multiplier ({elapsed:.3f}s)"
