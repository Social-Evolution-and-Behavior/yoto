"""Tests for the live session loop and its frame-dropping slot."""

from __future__ import annotations

import threading
import time

import numpy as np

from yoto.live.session import (
    _SHOULD_STOP_EVERY,
    LiveStats,
    _LatestSlot,
    run_live_session,
)
from yoto.live.sinks import FrameResult
from yoto.live.sources import LiveFrame


def _frame(n: int) -> LiveFrame:
    return LiveFrame(np.zeros((2, 2), np.uint8), n, float(n))


# --------------------------------------------------------------------------
# _LatestSlot
# --------------------------------------------------------------------------


def test_slot_get_returns_the_newest_and_counts_the_drop():
    slot = _LatestSlot()
    slot.put(_frame(0))
    slot.put(_frame(1))
    got = slot.get(timeout=0.1)
    assert got is not None and got.frame_number == 1
    assert slot.drops == 1


def test_slot_get_clears_the_slot():
    slot = _LatestSlot()
    slot.put(_frame(3))
    assert slot.get(timeout=0.1).frame_number == 3
    assert slot.get(timeout=0.01) is None


def test_slot_get_times_out_when_empty():
    assert _LatestSlot().get(timeout=0.01) is None


# --------------------------------------------------------------------------
# run_live_session
# --------------------------------------------------------------------------


class _FakeSource:
    """Yields frames on demand; optionally raises on some reads.

    ``read()`` sleeps briefly to behave like a real source whose read
    blocks — a source that returns instantly is what let the capture
    thread race through its whole ``count`` budget before the consumer
    thread ever ran (see the max_stall tests below for the actual bound
    on that scenario).
    """

    def __init__(self, count=1000, raise_every=0):
        self.count = count
        self.raise_every = raise_every
        self.opened = False
        self.closed = False
        self._n = 0

    def open(self):
        self.opened = True

    def read(self):
        time.sleep(0.001)
        self._n += 1
        if self.raise_every and self._n % self.raise_every == 0:
            raise RuntimeError("simulated read failure")
        if self._n > self.count:
            raise RuntimeError("exhausted")
        return _frame(self._n - 1)

    def close(self):
        self.closed = True

    @property
    def describe(self):
        return "fake"


class _RecordingSink:
    def __init__(self):
        self.results = []
        self.closed = False

    def handle(self, result):
        self.results.append(result)

    def close(self):
        self.closed = True


def _detect_ok(frame: LiveFrame) -> FrameResult:
    return FrameResult(
        frame_number=frame.frame_number,
        timestamp=frame.timestamp,
        detection_rows=[{"frame": frame.frame_number, "tag_id": 42}],
        yolo_rows=[],
    )


def test_session_stops_at_max_frames_and_closes_everything():
    source = _FakeSource()
    sink = _RecordingSink()
    stats = run_live_session(source, _detect_ok, [sink], max_frames=5)
    assert isinstance(stats, LiveStats)
    assert stats.processed == 5
    assert len(sink.results) == 5
    assert sink.closed is True
    assert source.closed is True


def test_session_reports_tag_ids_seen():
    stats = run_live_session(_FakeSource(), _detect_ok, [], max_frames=3)
    assert stats.tag_ids == {42}


def test_session_survives_a_source_that_raises_periodically():
    source = _FakeSource(raise_every=3)
    stats = run_live_session(source, _detect_ok, [], max_frames=5)
    assert stats.processed == 5
    assert stats.read_errors >= 1


def test_session_counts_detect_failures_without_aborting():
    calls = {"n": 0}

    def flaky(frame):
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            raise ValueError("boom")
        return _detect_ok(frame)

    stats = run_live_session(_FakeSource(), flaky, [], max_frames=4)
    assert stats.processed == 4
    assert stats.failed >= 1


def test_session_honours_max_duration():
    stats = run_live_session(_FakeSource(), _detect_ok, [], max_duration=0.05)
    assert stats.elapsed >= 0.05
    assert stats.processed >= 1


def test_session_stops_on_the_stop_event():
    stop = threading.Event()
    source = _FakeSource()

    def detect_then_stop(frame):
        stop.set()
        return _detect_ok(frame)

    stats = run_live_session(source, detect_then_stop, [], stop_event=stop)
    assert stats.processed == 1


def test_session_emits_status_lines():
    lines = []
    run_live_session(
        _FakeSource(),
        _detect_ok,
        [],
        max_frames=4,
        status_every=2,
        status_line=lines.append,
    )
    assert len(lines) >= 2
    assert "fps" in lines[0]


def test_session_stops_when_should_stop_returns_true():
    # Polled once per status interval, so with status_every=2 the session
    # ends shortly after the second frame rather than at max_frames=100.
    stats = run_live_session(
        _FakeSource(),
        _detect_ok,
        [],
        max_frames=100,
        status_every=2,
        should_stop=lambda: True,
    )
    assert stats.processed == 2


def test_should_stop_still_runs_with_the_status_lines_turned_off():
    """``--status-every 0`` silences the status lines.  It must not also
    disable the watchdog that ends a session when the recording it is
    tracking stops — that watchdog is the other half of Stop Recording.
    """
    lines: list[str] = []
    stats = run_live_session(
        _FakeSource(),
        _detect_ok,
        [],
        max_frames=1000,
        status_every=0,
        status_line=lines.append,
        should_stop=lambda: True,
    )
    assert stats.processed == _SHOULD_STOP_EVERY
    assert lines == []


def test_session_ignores_a_should_stop_that_stays_false():
    stats = run_live_session(
        _FakeSource(),
        _detect_ok,
        [],
        max_frames=4,
        status_every=2,
        should_stop=lambda: False,
    )
    assert stats.processed == 4


def test_session_drops_frames_when_detection_is_slower_than_capture():
    # A detect_fn slower than the source forces the slot to overwrite.
    def slow_detect(frame):
        time.sleep(0.02)
        return _detect_ok(frame)

    stats = run_live_session(_FakeSource(), slow_detect, [], max_frames=5)
    assert stats.dropped > 0
    assert stats.processed == 5


# --------------------------------------------------------------------------
# max_stall
# --------------------------------------------------------------------------


def test_session_stops_via_max_stall_when_source_permanently_exhausts():
    # A source with a small, finite budget and no max_stall would hang
    # forever once it permanently stops delivering frames: max_frames can
    # never be reached. max_stall is the actual bound for that case.
    stats = run_live_session(
        _FakeSource(count=20), _detect_ok, [], max_frames=1000, max_stall=0.2
    )
    assert stats.processed == 20
    assert stats.stalled is True


def test_session_reviewer_repro_terminates_via_max_stall():
    # Regression for the reported hang: a source that gives up long before
    # a detect_fn much slower than it can ever draw max_frames worth of
    # frames out of it. Without max_stall this never returns.
    def slow_detect(frame):
        time.sleep(0.02)
        return _detect_ok(frame)

    stats = run_live_session(
        _FakeSource(count=50), slow_detect, [], max_frames=100, max_stall=0.3
    )
    assert stats.processed < 100
    assert stats.stalled is True


def test_session_ignores_max_stall_when_frames_keep_arriving():
    stats = run_live_session(_FakeSource(), _detect_ok, [], max_frames=5, max_stall=1.0)
    assert stats.processed == 5
    assert stats.stalled is False


# --------------------------------------------------------------------------
# cleanup isolation
# --------------------------------------------------------------------------


def test_session_survives_a_source_close_that_raises():
    class _RaisingCloseSource(_FakeSource):
        def close(self):
            self.closed = True
            raise RuntimeError("close failed")

    source = _RaisingCloseSource()
    sink = _RecordingSink()
    stats = run_live_session(source, _detect_ok, [sink], max_frames=3)
    assert stats.processed == 3
    assert source.closed is True
    assert sink.closed is True


def test_session_survives_a_sink_close_that_raises():
    class _RaisingCloseSink(_RecordingSink):
        def close(self):
            self.closed = True
            raise RuntimeError("close failed")

    source = _FakeSource()
    raising_sink = _RaisingCloseSink()
    other_sink = _RecordingSink()
    stats = run_live_session(
        source, _detect_ok, [raising_sink, other_sink], max_frames=3
    )
    assert stats.processed == 3
    assert raising_sink.closed is True
    assert other_sink.closed is True
    assert source.closed is True


def test_session_does_not_close_source_while_capture_thread_is_still_alive():
    """A capture thread stuck in a blocking read must not race source.close()
    against it — closing while alive is the segfault-shaped bug; skipping
    close and leaving the source to the daemon thread is the fix.

    The source blocks on its very first ``read()``, like a stalled RTSP
    ``cv2.VideoCapture.read()`` — well past the loop's own timeouts and the
    2s join, so ``thread.join`` in the session's ``finally`` reliably times
    out with the thread still alive.
    """
    release_capture = threading.Event()

    class _StuckSource(_FakeSource):
        def read(self):
            release_capture.wait(timeout=10)
            raise RuntimeError("released")

    source = _StuckSource()
    stats = run_live_session(source, _detect_ok, [], max_duration=0.05)
    assert stats.processed == 0
    assert source.closed is False  # must not have raced a concurrent read
    release_capture.set()  # let the daemon thread unwind so it isn't left blocked


def test_session_closes_source_normally_when_the_thread_stops_in_time():
    source = _FakeSource()
    run_live_session(source, _detect_ok, [], max_frames=3)
    assert source.closed is True


def test_session_dispatch_guards_against_a_raising_sink():
    """handle() raising (e.g. OSError from a full disk) must not end the
    session, and the failure must be counted."""

    class _RaisingHandleSink(_RecordingSink):
        def handle(self, result):
            raise OSError("disk full (simulated)")

    sink = _RaisingHandleSink()
    stats = run_live_session(_FakeSource(), _detect_ok, [sink], max_frames=5)
    assert stats.processed == 5
    assert stats.sink_errors == 5
    assert sink.results == []  # every call raised before appending
    assert sink.closed is True


def test_session_dispatch_guard_does_not_affect_other_sinks():
    class _RaisingHandleSink(_RecordingSink):
        def handle(self, result):
            raise OSError("disk full (simulated)")

    raising_sink = _RaisingHandleSink()
    other_sink = _RecordingSink()
    stats = run_live_session(
        _FakeSource(), _detect_ok, [raising_sink, other_sink], max_frames=3
    )
    assert stats.processed == 3
    assert stats.sink_errors == 3
    assert len(other_sink.results) == 3


def test_default_sink_errors_is_zero():
    stats = run_live_session(_FakeSource(), _detect_ok, [], max_frames=2)
    assert stats.sink_errors == 0


def test_session_stamps_final_counters_on_sinks_that_accept_them():
    class _AttrSink(_RecordingSink):
        def __init__(self):
            super().__init__()
            self.attrs = {}

        def update_attrs(self, extra):
            self.attrs.update(extra)

    sink = _AttrSink()
    run_live_session(_FakeSource(), _detect_ok, [sink], max_frames=3)
    assert sink.attrs["yoto_frames_processed"] == 3
    assert "yoto_live_ended_utc" in sink.attrs


def test_session_calls_handle_frame_on_sinks_that_define_it():
    class _FrameSink(_RecordingSink):
        def __init__(self):
            super().__init__()
            self.frames = []

        def handle_frame(self, frame, result):
            self.frames.append((frame.frame_number, result.frame_number))

    sink = _FrameSink()
    run_live_session(_FakeSource(), _detect_ok, [sink], max_frames=3)
    assert len(sink.frames) == 3
    # The hook must receive the LiveFrame and the matching FrameResult.
    assert all(a == b for a, b in sink.frames)


def test_session_still_dispatches_to_sinks_without_handle_frame():
    # PickleSink defines no handle_frame; a missing hook must be a no-op,
    # not an AttributeError that kills the session.
    sink = _RecordingSink()
    assert not hasattr(sink, "handle_frame")
    stats = run_live_session(_FakeSource(), _detect_ok, [sink], max_frames=3)
    assert stats.processed == 3
    assert len(sink.results) == 3


def test_handle_frame_failure_is_counted_not_raised():
    class _BadFrameSink(_RecordingSink):
        def handle_frame(self, frame, result):
            raise RuntimeError("view exploded")

    stats = run_live_session(_FakeSource(), _detect_ok, [_BadFrameSink()], max_frames=3)
    assert stats.processed == 3
    assert stats.sink_errors >= 1


def test_on_status_receives_progress_every_frame():
    seen = []
    stats = run_live_session(
        _FakeSource(), _detect_ok, [], max_frames=4, on_status=seen.append
    )
    assert len(seen) == 4
    assert seen[-1].processed == 4
    assert seen[-1].dropped == stats.dropped
    assert seen[-1].tag_count == 1
    assert seen[-1].elapsed > 0


def test_status_line_reports_capture_and_processed_rates():
    lines = []
    run_live_session(
        _FakeSource(),
        _detect_ok,
        [],
        max_frames=4,
        status_every=2,
        status_line=lines.append,
    )
    assert lines
    # Both rates must appear: a network-capped stream otherwise looks like
    # a yoto bottleneck.
    assert "captured" in lines[0]
    assert "processed" in lines[0]


def test_should_stop_is_polled_even_when_no_frames_arrive():
    """A source that stopped delivering must still end the session.

    ``should_stop`` used to be polled only on a processed frame, so
    nothing noticed a source that had run out — the recording watchdog
    and a replayed recording both hit this, and the session waited for
    ever.
    """
    import threading
    import time

    from yoto.live.session import run_live_session

    class _DeadSource:
        describe = "test://dead"

        def open(self) -> None:
            pass

        def read(self):
            # Never delivers, exactly like a recording that ended.
            time.sleep(0.01)
            raise RuntimeError("no more frames")

        def close(self) -> None:
            pass

    polls = []

    def _should_stop() -> bool:
        polls.append(time.monotonic())
        return len(polls) >= 2

    done = threading.Event()
    stats = {}

    def _run():
        stats["out"] = run_live_session(
            _DeadSource(),
            lambda frame: None,
            [],
            should_stop=_should_stop,
            status_every=0,
        )
        done.set()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    assert done.wait(timeout=10.0), "the session never noticed and hung"
    assert stats["out"].processed == 0
    assert len(polls) >= 2


def test_status_line_suffix_is_appended_and_never_fatal():
    lines = []
    run_live_session(
        _FakeSource(),
        _detect_ok,
        [],
        max_frames=4,
        status_every=2,
        status_line=lines.append,
        status_suffix=lambda: " | clf other-id 0.13% | tags 26/40",
    )
    assert lines[0].endswith(" | clf other-id 0.13% | tags 26/40")

    def boom():
        raise RuntimeError("no")

    lines.clear()
    stats = run_live_session(
        _FakeSource(),
        _detect_ok,
        [],
        max_frames=4,
        status_every=2,
        status_line=lines.append,
        status_suffix=boom,
    )
    assert stats.processed == 4 and lines
