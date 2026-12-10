"""Own the AprilTag detector and rebuild it without stalling detection.

The decoder parameters are bound into the AprilTag C object at
construction and the Python wrapper exposes no setters, so changing one
means building a new detector.  That costs 425 ms on ``tag36ARTag``
(254 ms on ``tag36h11``, 1.1 ms on ``tag25h9``) against 0.27 ms for a
decode — over two frames at 5 fps.  So a rebuild happens on a worker
thread while detection keeps using the old detector, and a burst of
slider values coalesces into one rebuild rather than one per value.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

from yoto.live.params import LiveParams

logger = logging.getLogger(__name__)

#: Quiet period after the last request before a rebuild starts.
DEFAULT_DEBOUNCE: float = 0.3


class DetectorHolder:
    """The current AprilTag detector, replaceable at runtime.

    Lifetime is the **session**, not the process: it owns the session's
    detector and is closed with that session.  The tag family is read from
    the params on every build, so a family change is just another rebuild.
    """

    def __init__(
        self,
        params: LiveParams,
        *,
        debounce: float = DEFAULT_DEBOUNCE,
        build: Callable[[dict[str, Any], str], Any] | None = None,
    ) -> None:
        self._params = params
        self._debounce = debounce
        self._build = build if build is not None else _default_build

        self._lock = threading.Lock()
        self._detector = self._build(
            params.snapshot().apriltag_params, params.tag_family
        )
        self._deadline: float | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._closed = False

        self._rebuilds = 0
        self._rebuild_errors = 0
        self._rebuilding = False
        self._last_error: str | None = None

        self._worker = threading.Thread(
            target=self._loop, name="yoto-live-detector", daemon=True
        )
        self._worker.start()

    # -- reading -----------------------------------------------------------

    def current(self) -> Any:
        """The live detector.  Never waits for a rebuild."""
        with self._lock:
            return self._detector

    @property
    def rebuilds(self) -> int:
        with self._lock:
            return self._rebuilds

    @property
    def rebuild_errors(self) -> int:
        with self._lock:
            return self._rebuild_errors

    @property
    def rebuilding(self) -> bool:
        with self._lock:
            return self._rebuilding

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    # -- rebuilding --------------------------------------------------------

    def request_rebuild(self) -> None:
        """Ask for a rebuild once the requests stop arriving."""
        with self._lock:
            self._deadline = time.monotonic() + self._debounce
        self._wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=0.1)
            self._wake.clear()
            while not self._stop.is_set():
                with self._lock:
                    deadline = self._deadline
                if deadline is None:
                    break
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    # A newer request pushes the deadline out, so a drag
                    # collapses to a single rebuild at the end.
                    self._stop.wait(min(remaining, 0.1))
                    continue
                with self._lock:
                    if self._deadline is not None and self._deadline > time.monotonic():
                        continue
                    self._deadline = None
                    self._rebuilding = True
                try:
                    self._rebuild_once()
                finally:
                    with self._lock:
                        self._rebuilding = False
                break

    def _rebuild_once(self) -> None:
        snap = self._params.snapshot()
        try:
            replacement = self._build(snap.apriltag_params, self._params.tag_family)
        except Exception as exc:
            with self._lock:
                if self._closed:
                    return
                self._rebuild_errors += 1
                self._last_error = str(exc)
            logger.warning("AprilTag detector rebuild failed: %s", exc)
            return
        with self._lock:
            if self._closed:
                # The session closed while this build was in flight: it
                # must not install a detector or bump counters on an
                # object the caller believes is done mutating.
                return
            self._detector = replacement
            self._rebuilds += 1
            self._last_error = None
        logger.info("AprilTag detector rebuilt (%d total)", self._rebuilds)

    def close(self) -> None:
        """Stop the worker.  Safe to call twice.

        Never blocks beyond its join timeout waiting on a rebuild — a
        build already in flight past that timeout keeps running on the
        worker thread, but ``_closed`` makes it a no-op: it is discarded
        rather than installed, and ``rebuilding`` is left for the worker
        itself to clear so it never lies about work still in progress.
        """
        with self._lock:
            self._closed = True
        self._stop.set()
        self._wake.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)


def _default_build(apriltag_params: dict[str, Any], family: str) -> Any:
    from yoto.detection import _create_detector

    return _create_detector(apriltag_params, family=family)
