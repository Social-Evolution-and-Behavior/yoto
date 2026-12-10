"""Tests for the off-thread AprilTag detector rebuild."""

from __future__ import annotations

import threading
import time

from yoto.live.detector import DetectorHolder
from yoto.live.params import LiveParams


def _params():
    return LiveParams(
        {
            "decimate": 1.5,
            "blur": 0.2,
            "refine_edges": 1,
            "decode_sharpening": 9.8,
            "max_hamming": 3,
        },
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=237,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="/tmp/w.pt",
    )


class _Build:
    """A stub detector factory that records calls and can be made slow."""

    def __init__(self, delay=0.0, fail=False):
        self.calls = 0
        self.delay = delay
        self.fail = fail
        self.lock = threading.Lock()

    def __call__(self, apriltag_params, family):
        with self.lock:
            self.calls += 1
            n = self.calls
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("bad parameter combination")
        return f"detector-{n}"


def test_first_detector_is_built_eagerly():
    build = _Build()
    h = DetectorHolder(_params(), build=build)
    try:
        assert h.current() == "detector-1"
        assert build.calls == 1
    finally:
        h.close()


def test_a_burst_of_edits_coalesces_into_one_rebuild():
    # A slider drag emits many values, far faster than the debounce window,
    # so no sleep between requests is needed -- they land inside the same
    # debounce by construction, not by timing margin. At 425 ms per real
    # rebuild, one rebuild per value would stall tracking for seconds.
    build = _Build()
    h = DetectorHolder(_params(), debounce=0.05, build=build)
    try:
        for _ in range(10):
            h.request_rebuild()
        deadline = time.monotonic() + 2.0
        while h.rebuilds == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)  # let a spurious second rebuild happen if it would
        assert h.rebuilds == 1, f"expected 1 rebuild, got {h.rebuilds}"
        assert build.calls == 2  # the eager first build, plus one rebuild
    finally:
        h.close()


def test_current_never_blocks_during_a_rebuild_and_serves_the_old_detector():
    build = _Build(delay=0.3)
    h = DetectorHolder(_params(), debounce=0.01, build=build)
    try:
        first = h.current()
        h.request_rebuild()
        time.sleep(0.1)  # rebuild is in flight
        t0 = time.monotonic()
        during = h.current()
        assert time.monotonic() - t0 < 0.05, "current() blocked on the rebuild"
        assert during == first, "detection must keep using the old detector"
        time.sleep(0.5)
        assert h.current() != first, "the new detector never swapped in"
    finally:
        h.close()


def test_a_failed_rebuild_keeps_the_old_detector():
    build = _Build()
    h = DetectorHolder(_params(), debounce=0.01, build=build)
    try:
        first = h.current()
        build.fail = True
        h.request_rebuild()
        time.sleep(0.3)
        # A bad combination must never leave the session with no detector.
        assert h.current() == first
        assert h.rebuild_errors == 1
        assert "bad parameter combination" in (h.last_error or "")
    finally:
        h.close()


def test_close_is_idempotent_and_stops_the_worker():
    h = DetectorHolder(_params(), build=_Build())
    h.close()
    h.close()
    assert h.rebuilding is False


class _SlowSecondBuild:
    """Builds instantly the first time, then sleeps on every later call."""

    def __init__(self, delay):
        self.calls = 0
        self.delay = delay
        self.lock = threading.Lock()

    def __call__(self, apriltag_params, family):
        with self.lock:
            self.calls += 1
            n = self.calls
        if n > 1:
            time.sleep(self.delay)
        return f"detector-{n}"


def test_close_returns_before_a_slow_build_finishes_and_discards_its_result():
    # close()'s join has a 2 s timeout, so a build slower than that must
    # not keep close() waiting -- and once it finishes on its own, it must
    # not mutate a holder the caller believes is already closed.
    build = _SlowSecondBuild(delay=2.2)
    h = DetectorHolder(_params(), debounce=0.01, build=build)
    first = h.current()
    h.request_rebuild()
    time.sleep(0.1)  # the slow rebuild is in flight
    t0 = time.monotonic()
    h.close()
    elapsed = time.monotonic() - t0
    assert elapsed < build.delay, f"close() waited for the build ({elapsed:.2f}s)"
    # Wait past when the stub build would finish and try to swap in.
    time.sleep(build.delay)
    assert h.rebuilds == 0
    assert h.current() == first


def test_a_family_change_rebuilds_with_the_new_family():
    seen = []

    def build(apriltag_params, family):
        seen.append(family)
        return family

    params = _params()
    h = DetectorHolder(params, debounce=0.01, build=build)
    try:
        params.update({"tag_family": "tag25h9"})
        h.request_rebuild()
        deadline = time.monotonic() + 2.0
        while h.current() != "tag25h9" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert seen == ["tag36ARTag", "tag25h9"]
    finally:
        h.close()
