"""The browser view: retain and encode frames only while someone watches.

Encoding a 4512x4512 frame costs tens of milliseconds and competes with
detection, so nothing is copied or encoded unless a browser is actively
pulling the stream (or a one-shot snapshot was requested).  Closing the
tab closes the MJPEG response, which drops the subscriber count back to
zero; a client that vanishes without closing it cleanly stops pulling,
and retention lapses on its own a few seconds later.

A view's lifetime is the process, not the session: ``close()`` is the
per-session sink hook and only releases what the session retained, while
``shutdown()`` is the terminal one the CLI calls at exit.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Any, Iterator

import cv2
import numpy as np

from yoto.constants import (
    COL_BOX_X1,
    COL_BOX_X2,
    COL_BOX_Y1,
    COL_BOX_Y2,
    COL_CENTER_X,
    COL_CENTER_Y,
    CORNER_COLS,
    LIVE_ALERT_ZONE_COLOR,
    LIVE_ALERT_ZONE_HIGHLIGHT_THICKNESS,
    LIVE_ALERT_ZONE_THICKNESS,
    LIVE_TRACK_AREA_COLOR,
)
from yoto.live.sinks import FrameResult
from yoto.live.sources import LiveFrame

logger = logging.getLogger(__name__)

_BOUNDARY = b"yotoframe"

#: Retention lapses this long after the last chunk a consumer actually
#: pulled from :meth:`ViewSink.jpeg_frames`.  The subscriber count alone
#: cannot be trusted to fall back to zero: on a client disconnect
#: starlette cancels the streaming task without closing the sync
#: generator, so its release would wait for cyclic GC — and meanwhile the
#: detection thread would keep copying full-resolution frames for a tab
#: that is gone.  A pull time is self-healing where a count is not.
#: Derived from ``max_fps`` (a few missed frames wide, so a slow stream is
#: never cut off between frames) and floored so a fast one still tolerates
#: a brief hiccup.
_RETAIN_GRACE_FRAMES: float = 5.0
_RETAIN_GRACE_FLOOR: float = 2.0


class _Subscription:
    """One viewer's slot, released exactly once by whoever gets there first.

    Both the stream generator's ``finally`` and the response's background
    task try to release it, and a cancelled response can leave the
    generator running for one more iteration, so releasing must be
    idempotent rather than "the last one wins".
    """

    def __init__(self, view: "ViewSink") -> None:
        self._view = view
        self._released = False
        self._lock = threading.Lock()

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._view._drop_subscriber()


class ViewSink:
    """A :class:`~yoto.live.sinks.DetectionSink` that feeds the browser."""

    def __init__(
        self,
        *,
        scale: int = 4,
        quality: int = 85,
        max_fps: float = 5.0,
    ) -> None:
        self.scale = scale
        self.quality = quality
        self.max_fps = max_fps
        self.encode_errors = 0
        #: Which overlay layers the stream draws.  Display only — turning
        #: one off changes nothing about what is detected or written.
        self.show_yolo = False
        self.show_quads = False
        self.show_ids = True

        #: Tag-ID to display-name mapping, for showing the tracker to
        #: people rather than to an experimenter.  Display only: the
        #: pickle keeps the numbers.
        self.names: dict[int, str] | None = None

        #: The running session's estimator, set by ``run_session`` and
        #: cleared when the session ends.  A view outlives sessions, so
        #: this is per-session state on a process-lifetime object.
        self.estimator: Any | None = None

        #: The zone alert controller (process lifetime, like the view).
        #: Only its ``zone`` is read, to outline the zone on the stream.
        self.alert: Any | None = None
        #: Index of the alert zone drawn thicker (the page's zone list).
        self.highlight_zone: int | None = None

        self._lock = threading.Lock()
        self._latest: np.ndarray[Any, Any] | None = None
        self._latest_number: int | None = None
        self._latest_detection_rows: list[dict[str, Any]] | None = None
        self._latest_yolo_rows: list[dict[str, Any]] | None = None
        self._latest_estimates: list[dict[str, Any]] | None = None
        self._new_frame = threading.Event()
        self._subscribers = 0
        self._snapshot_waiters = 0
        self._last_pull: float | None = None
        self._shutdown = False

    # -- state -------------------------------------------------------------

    @property
    def subscribers(self) -> int:
        with self._lock:
            return self._subscribers

    @property
    def last_frame_number(self) -> int | None:
        with self._lock:
            return self._latest_number

    @property
    def retain_grace(self) -> float:
        """Seconds retention survives after the last pull."""
        if self.max_fps > 0:
            return max(_RETAIN_GRACE_FLOOR, _RETAIN_GRACE_FRAMES / self.max_fps)
        return _RETAIN_GRACE_FLOOR

    def open_subscription(self) -> _Subscription:
        """Count one viewer until the returned handle is released.

        The pull clock starts now, not at the first pull, so the frames
        arriving while the response is still being set up are retained.
        """
        with self._lock:
            self._subscribers += 1
            self._last_pull = time.monotonic()
        return _Subscription(self)

    @contextlib.contextmanager
    def subscribe(self) -> Iterator[_Subscription]:
        """Count one viewer for the duration of the block."""
        subscription = self.open_subscription()
        try:
            yield subscription
        finally:
            subscription.release()

    def _drop_subscriber(self) -> None:
        with self._lock:
            self._subscribers -= 1
            if self._subscribers <= 0 and self._snapshot_waiters <= 0:
                # Stop holding pixels (and the rows drawn over them)
                # the moment nobody is watching.
                self._latest = None
                self._latest_number = None
                self._latest_detection_rows = None
                self._latest_yolo_rows = None
                self._latest_estimates = None

    def _watched(self, now: float) -> bool:
        """Is a viewer actually pulling?  The caller holds the lock.

        A raised count with a stale pull time means a client went away
        without its subscription being released, which must not keep the
        detection thread paying for the view.
        """
        if self._subscribers <= 0 or self._last_pull is None:
            return False
        return now - self._last_pull <= self.retain_grace

    # -- sink protocol -----------------------------------------------------

    def handle(self, result: FrameResult) -> None:
        """Nothing to do: counters reach the browser via ``on_status``."""

    def handle_frame(self, frame: LiveFrame, result: FrameResult) -> None:
        """Retain the newest frame and its rows, but only if watched.

        Drawing the overlay happens later, in the encode path, so this
        keeps the rows alongside the pixels rather than drawing here on
        the detection thread.
        """
        now = time.monotonic()
        estimator = self.estimator
        estimates: list[dict[str, Any]] = []
        if estimator is not None:
            try:
                estimates = [
                    {
                        "tag_id": key,
                        COL_CENTER_X: pos.x,
                        COL_CENTER_Y: pos.y,
                        "source": pos.source,
                    }
                    for key, pos in estimator.positions(result.timestamp).items()
                ]
            except Exception:
                # The view is the least important consumer of the
                # estimate; a failure here draws nothing and nothing else.
                logger.debug("Could not read estimated positions", exc_info=True)
        with self._lock:
            if self._shutdown:
                return
            if self._snapshot_waiters <= 0 and not self._watched(now):
                return
            # Always copy: MotifSource reads with copy=False, so with
            # --bayer none this array is the driver's buffer and will be
            # overwritten under us.  One memcpy per *displayed* frame.
            self._latest = frame.image.copy()
            self._latest_number = frame.frame_number
            self._latest_detection_rows = result.detection_rows
            self._latest_yolo_rows = result.yolo_rows
            self._latest_estimates = estimates
        self._new_frame.set()

    def close(self) -> None:
        """Release what the session retained; stay usable for the next one.

        This is the per-session :class:`~yoto.live.sinks.DetectionSink`
        hook, and a session ending must not disable the view: the server
        outlives sessions, and starting a second one from the picker is
        the whole point of the browser UI.  Waiters are woken so they
        notice the frames have stopped; the terminal flag belongs to
        :meth:`shutdown`.
        """
        with self._lock:
            self._latest = None
            self._latest_number = None
            self._latest_detection_rows = None
            self._latest_yolo_rows = None
            self._latest_estimates = None
        self._new_frame.set()

    def shutdown(self) -> None:
        """Retire the view for good: the process is exiting."""
        with self._lock:
            self._shutdown = True
            self._latest = None
            self._latest_number = None
            self._latest_detection_rows = None
            self._latest_yolo_rows = None
            self._latest_estimates = None
        self._new_frame.set()

    # -- encoding ----------------------------------------------------------

    def _encode_jpeg(
        self,
        image: np.ndarray[Any, Any],
        detection_rows: list[dict[str, Any]] | None,
        yolo_rows: list[dict[str, Any]] | None,
        estimates: list[dict[str, Any]] | None = None,
    ) -> bytes | None:
        # Imported here, not at module scope: yoto.detection pulls in
        # torch, and this module must stay cheap to import.
        from yoto.detection import _draw_image_overlay

        scale = max(1, int(self.scale))
        if scale > 1:
            image = cv2.resize(
                image,
                (image.shape[1] // scale, image.shape[0] // scale),
                interpolation=cv2.INTER_AREA,
            )

        # Resize first, then scale the coordinates: drawing on the full
        # resolution image and downscaling afterwards makes 2px lines and
        # labels nearly invisible at 1/4 or 1/8.
        scaled_rows = [
            {
                "tag_id": row.get("tag_id"),
                **{
                    col: row[col] / scale
                    for col in (COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS)
                    if col in row
                },
            }
            for row in (detection_rows or [])
        ]
        boxes = [
            (
                row[COL_BOX_X1] / scale,
                row[COL_BOX_Y1] / scale,
                row[COL_BOX_X2] / scale,
                row[COL_BOX_Y2] / scale,
            )
            for row in (yolo_rows or [])
            if COL_BOX_X1 in row
            and COL_BOX_Y1 in row
            and COL_BOX_X2 in row
            and COL_BOX_Y2 in row
        ]
        boxes_np = np.array(boxes, dtype=np.float64).reshape(-1, 4)
        scaled_estimates = [
            {
                "tag_id": row.get("tag_id"),
                "source": row.get("source"),
                COL_CENTER_X: row[COL_CENTER_X] / scale,
                COL_CENTER_Y: row[COL_CENTER_Y] / scale,
            }
            for row in (estimates or [])
            if COL_CENTER_X in row and COL_CENTER_Y in row
        ]
        image = _draw_image_overlay(
            image,
            boxes_np,
            scaled_rows,
            show_boxes=self.show_yolo,
            show_quads=self.show_quads,
            show_ids=self.show_ids,
            estimate_rows=scaled_estimates,
            names=self.names,
        )
        self._draw_zone(image, scale)

        ok, buf = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.quality)]
        )
        if not ok:
            return None
        return bytes(buf)

    def _draw_zone(self, image: np.ndarray[Any, Any], scale: int) -> None:
        """Outline the tracking area and the alert zones, whatever the
        overlay toggles say.

        Drawn on the already-resized image, so the lines stay visible at
        1/4 or 1/8 like the rest of the overlay.  The zone under the mouse
        in the page's zone list (``highlight_zone``) is drawn thicker.
        """
        try:
            area = getattr(self.alert, "track_zone", None)
            if area is not None:
                _outline(
                    image, area, scale, LIVE_TRACK_AREA_COLOR, LIVE_ALERT_ZONE_THICKNESS
                )
            zones = getattr(self.alert, "zones", None)
            for i, zone in enumerate(zones.parts if zones is not None else ()):
                width = (
                    LIVE_ALERT_ZONE_HIGHLIGHT_THICKNESS
                    if i == self.highlight_zone
                    else LIVE_ALERT_ZONE_THICKNESS
                )
                _outline(image, zone, scale, LIVE_ALERT_ZONE_COLOR, width)
        except Exception:
            # Display only: a bad zone must never cost the frame.
            logger.debug("Could not draw the alert zone", exc_info=True)

    def jpeg_frames(self, subscription: _Subscription | None = None) -> Iterator[bytes]:
        """Multipart MJPEG chunks, throttled to ``max_fps``.

        Runs in starlette's threadpool via ``StreamingResponse``, so the
        encode never touches the event loop or the detection thread.  A
        stale view is acceptable; a stalled detector is not, so frames are
        dropped rather than queued.

        Reaching the top of the loop means a consumer called ``next()``,
        so that is where the pull clock is stamped — including while
        waiting for a frame, which is still an active pull.  A generator
        left suspended at the ``yield`` by a cancelled response stops
        stamping it, which is what lets retention lapse.  Passing the
        *subscription* also lets such an orphan exit instead of looping
        forever in a threadpool thread.
        """
        interval = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        while True:
            if subscription is not None and subscription.released:
                return
            with self._lock:
                if self._shutdown:
                    return
                self._last_pull = time.monotonic()
                image = self._latest
                detection_rows = self._latest_detection_rows
                yolo_rows = self._latest_yolo_rows
                estimates = self._latest_estimates
            if image is None:
                if not self._new_frame.wait(timeout=1.0):
                    continue
                self._new_frame.clear()
                continue
            self._new_frame.clear()
            try:
                payload = self._encode_jpeg(image, detection_rows, yolo_rows, estimates)
            except Exception:
                with self._lock:
                    self.encode_errors += 1
                logger.debug("JPEG encode failed", exc_info=True)
                return
            if payload is None:
                with self._lock:
                    self.encode_errors += 1
                return
            yield (
                b"--"
                + _BOUNDARY
                + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(payload)).encode()
                + b"\r\n\r\n"
                + payload
                + b"\r\n"
            )
            if interval:
                time.sleep(interval)

    def snapshot_png(self, timeout: float = 5.0) -> bytes:
        """One full-resolution lossless PNG of the next frame, unannotated.

        Unlike the stream, this draws no overlay: the point of a snapshot
        is judging whether a tag is blurry or badly lit, and quad/box
        marks drawn over it would obscure exactly the pixels being judged.

        With no subscribers nothing is retained, so there is no "latest
        frame" to encode; this asks for a one-shot retain and waits.  A
        downscaled lossy stream is the wrong tool for judging whether a
        tag is blurry, which is the main reason to look at all.

        Concurrent snapshots (e.g. a double-clicked browser button) are
        counted rather than tracked as a single flag, so one caller's
        completion never cancels another's wait — only the first waiter
        to arrive clears the stale frame, and the retained frame is only
        dropped once every waiter (and every subscriber) is gone.
        """
        with self._lock:
            first_waiter = self._snapshot_waiters == 0
            self._snapshot_waiters += 1
            if first_waiter:
                self._latest = None
                self._latest_number = None
                self._latest_detection_rows = None
                self._latest_yolo_rows = None
                self._latest_estimates = None
        self._new_frame.clear()
        try:
            deadline = time.monotonic() + timeout
            while True:
                with self._lock:
                    image = self._latest
                if image is not None:
                    try:
                        ok, buf = cv2.imencode(".png", image)
                    except Exception as exc:
                        with self._lock:
                            self.encode_errors += 1
                        raise RuntimeError("PNG encode failed") from exc
                    if not ok:
                        with self._lock:
                            self.encode_errors += 1
                        raise RuntimeError("PNG encode failed")
                    return bytes(buf)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"No frame arrived within {timeout:g}s; "
                        "is a session running?"
                    )
                self._new_frame.wait(timeout=min(0.1, remaining))
        finally:
            with self._lock:
                self._snapshot_waiters -= 1
                if self._subscribers <= 0 and self._snapshot_waiters <= 0:
                    # Nobody is watching and no other snapshot is pending:
                    # drop both the pixels and the number that named them,
                    # so a later query sees a clean "nothing retained".
                    self._latest = None
                    self._latest_number = None
                    self._latest_detection_rows = None
                    self._latest_yolo_rows = None
                    self._latest_estimates = None


def _outline(
    image: np.ndarray[Any, Any],
    zone: Any,
    scale: int,
    color: tuple[int, int, int],
    width: int,
) -> None:
    pts = np.array(zone.points, dtype=np.float64) / scale
    if zone.shape == "polygon":
        cv2.polylines(image, [np.round(pts).astype(np.int32)], True, color, width)
        return
    (x1, y1), (x2, y2) = pts[0], pts[1]
    lo = (int(round(min(x1, x2))), int(round(min(y1, y2))))
    hi = (int(round(max(x1, x2))), int(round(max(y1, y2))))
    if zone.shape == "rect":
        cv2.rectangle(image, lo, hi, color, width)
        return
    center = ((lo[0] + hi[0]) // 2, (lo[1] + hi[1]) // 2)
    axes = ((hi[0] - lo[0]) // 2, (hi[1] - lo[1]) // 2)
    cv2.ellipse(image, center, axes, 0, 0, 360, color, width)
