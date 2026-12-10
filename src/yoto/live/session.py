"""The live session loop.

A capture thread fills a one-slot holder that always keeps the newest
frame; the caller's thread pulls from it, detects, and dispatches.  The
loop knows nothing about YOLO, AprilTag or Motif: the source and the
detect function are injected, which is what makes it testable without a
camera, a GPU or the AprilTag library.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, NamedTuple, Sequence

from yoto.live.sinks import DetectionSink, FrameResult
from yoto.live.sources import FrameSource, LiveFrame

logger = logging.getLogger(__name__)

#: Backoff bounds for a source that keeps failing to deliver frames.
_BACKOFF_MIN: float = 0.01
_BACKOFF_MAX: float = 1.0

#: How long a source may go without a frame before we start warning.
_STALL_WARN_AFTER: float = 30.0

#: Minimum spacing between logged sink-dispatch-failure warnings. A full
#: disk fails every frame, so logging every occurrence would itself spam
#: the log (and, for a slow handler, the disk) once per frame for the
#: rest of a multi-day run; the failure is still counted every time.
_SINK_ERROR_WARN_INTERVAL: float = 30.0

#: Longest gap, in processed frames, between ``should_stop()`` polls. The
#: poll rides the status interval when that is shorter, but never depends
#: on it being set at all: the watchdog that ends a session when the
#: recording it tracks finishes is the other half of the Stop Recording
#: control, and ``--status-every 0`` (no status lines at all) must not
#: silently disable it. One Motif call per few dozen frames at worst.
_SHOULD_STOP_EVERY: int = 30

#: How often ``should_stop()`` is polled while no frames are arriving.
#: The frame-counted poll below cannot help here: it advances only when a
#: frame is processed, so a source that has stopped delivering — a
#: recording that ended, a replay that ran out of chunks — would never be
#: noticed and the session would wait for ever.
_IDLE_STOP_INTERVAL: float = 1.0

#: Minimum spacing enforced between successful captures. This is an
#: anti-spin guard, not a starvation fix: it guarantees one GIL yield per
#: captured frame, so a non-blocking source (a replayed file at full
#: speed, an RTSP wrapper handing back a cached frame) cannot busy-spin a
#: core and starve the consumer thread the way a tight, yield-free loop
#: would. It does not, by itself, bound how long a session can wait for a
#: frame that is never coming — that is what ``max_stall`` is for. Against
#: a real camera, whose ``read()`` already blocks for tens of milliseconds,
#: this sleep is a no-op.
_MIN_CAPTURE_INTERVAL: float = 0.001


class LiveStats(NamedTuple):
    """Outcome of a live session."""

    processed: int
    dropped: int
    failed: int
    read_errors: int
    elapsed: float
    tag_ids: set[int]
    stalled: bool = False
    sink_errors: int = 0


class LiveProgress(NamedTuple):
    """A numeric snapshot of a running session, for live status displays."""

    processed: int
    dropped: int
    failed: int
    read_errors: int
    sink_errors: int
    elapsed: float
    tag_count: int
    frame_number: int
    lag: float


class _LatestSlot:
    """A one-frame holder that overwrites rather than queues.

    Overwriting is the point: under load the newest frame is the only
    one worth detecting, and a queue would trade latency for staleness.
    Each overwrite of an unread frame counts as a drop.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: LiveFrame | None = None
        self._ready = threading.Condition(self._lock)
        self.drops = 0

    def put(self, frame: LiveFrame) -> None:
        with self._ready:
            if self._value is not None:
                self.drops += 1
            self._value = frame
            self._ready.notify()

    def get(self, timeout: float) -> LiveFrame | None:
        with self._ready:
            if self._value is None:
                self._ready.wait(timeout)
            frame, self._value = self._value, None
            return frame


def _capture_loop(
    source: FrameSource,
    slot: _LatestSlot,
    stop_event: threading.Event,
    errors: list[int],
) -> None:
    """Read frames into *slot* until stopped.

    A read failure is never fatal: back off, count it, and keep trying.
    A camera being power-cycled must not end a multi-day session.
    """
    backoff = _BACKOFF_MIN
    last_ok = time.monotonic()
    last_warn = 0.0

    while not stop_event.is_set():
        try:
            slot.put(source.read())
            backoff = _BACKOFF_MIN
            last_ok = time.monotonic()
            # Cap the capture rate via _MIN_CAPTURE_INTERVAL. A real source
            # blocks on I/O at the camera's own frame rate (tens of
            # milliseconds per frame), so this is a no-op in practice. But a
            # source that returns instantly — a test double, or a
            # cached/looping feed — would otherwise race through its whole
            # supply in microseconds, since the slot only ever holds the
            # single newest frame: the consumer thread can be starved for
            # good (not just handed dropped frames) if the source is
            # exhausted before it is ever scheduled. A tiny sleep bounds
            # the capture thread to a rate no sane camera reaches, and
            # costs nothing against a real one.
            time.sleep(_MIN_CAPTURE_INTERVAL)
        except Exception as exc:
            errors[0] += 1
            stalled = time.monotonic() - last_ok
            if stalled >= _STALL_WARN_AFTER and (
                time.monotonic() - last_warn >= _STALL_WARN_AFTER
            ):
                last_warn = time.monotonic()
                logger.warning(
                    "No frame from %s for %.0fs (last error: %s)",
                    source.describe,
                    stalled,
                    exc,
                )
            else:
                logger.debug("Source read failed: %s", exc)
            stop_event.wait(backoff)
            backoff = min(backoff * 2, _BACKOFF_MAX)


def _suffix(make: Callable[[], str] | None) -> str:
    """Extra status-line text; never lets a failure reach the loop."""
    if make is None:
        return ""
    try:
        return make()
    except Exception:  # noqa: BLE001 - a status line must never stop a run
        logger.debug("status suffix failed", exc_info=True)
        return ""


def run_live_session(
    source: FrameSource,
    detect_fn: Callable[[LiveFrame], FrameResult],
    sinks: Sequence[DetectionSink],
    *,
    stop_event: threading.Event | None = None,
    max_frames: int | None = None,
    max_duration: float | None = None,
    max_stall: float | None = None,
    on_status: Callable[[LiveProgress], None] | None = None,
    status_every: int = 30,
    status_line: Callable[[str], None] | None = None,
    status_suffix: Callable[[], str] | None = None,
    should_stop: Callable[[], bool] | None = None,
    final_attrs: Callable[[], dict[str, Any]] | None = None,
) -> LiveStats:
    """Run a live detection session until stopped, and return its stats.

    Parameters
    ----------
    source
        Opened by this function and closed on exit.
    detect_fn
        Called with the newest frame; returns the rows for it.  An
        exception is counted as a failed frame and the frame is skipped —
        one bad frame must never end a session.
    sinks
        Each receives every :class:`FrameResult`, and is closed on exit.
    stop_event
        Set it from a signal handler to end the session.
    max_frames, max_duration
        Bounds for finite runs; ``None`` means unlimited.
    max_stall
        If set, end the session when this many seconds pass with no frame
        received from the capture thread — i.e. ``max_frames`` can never
        be reached because the source has stopped delivering. ``None``
        (the default) retries forever: a camera being power-cycled must
        not end a multi-day session, so giving up on a stall is opt-in,
        not automatic.
    on_status
        Called once per processed frame with a :class:`LiveProgress`
        snapshot.  Used by the browser view to report live counters; keep
        the callback cheap, it runs on the detection thread.
    status_every
        Emit a status line every this many processed frames.
    status_line
        Receives each status line.  Defaults to ``logger.info``.
    should_stop
        Polled every status interval, and in any case at least every
        ``_SHOULD_STOP_EVERY`` processed frames; returning ``True`` ends
        the session cleanly.  Used to notice that the recording being
        tracked has finished, without paying a REST call per frame.
        Turning the status lines off (``status_every=0``) does not turn
        the watchdog off.
    final_attrs
        Called once, right before the counters are stamped and the sinks
        are closed, for attrs only known at the very end (e.g. whether
        detection parameters changed mid-run).  Its return value is
        merged into the same ``counters`` dict, so it reaches
        ``update_attrs`` before ``PickleSink.close()`` writes the pickle
        — stamping afterwards, once a sink is closed, is too late.  A
        raising callback is swallowed and logged: nothing about
        provenance may end a session.
    """
    stop = stop_event if stop_event is not None else threading.Event()
    emit = status_line if status_line is not None else (lambda s: logger.info("%s", s))

    slot = _LatestSlot()
    read_errors = [0]
    processed = 0
    failed = 0
    stalled = False
    sink_errors = 0
    last_sink_warn = 0.0
    tag_ids: set[int] = set()

    should_stop_every = (
        min(status_every, _SHOULD_STOP_EVERY) if status_every else _SHOULD_STOP_EVERY
    )

    started = time.monotonic()
    thread: threading.Thread | None = None
    try:
        source.open()
        thread = threading.Thread(
            target=_capture_loop,
            args=(source, slot, stop, read_errors),
            name="yoto-live-capture",
            daemon=True,
        )
        thread.start()

        last_frame_at = time.monotonic()
        last_idle_check = last_frame_at
        while not stop.is_set():
            if max_frames is not None and processed >= max_frames:
                break
            if max_duration is not None and time.monotonic() - started >= max_duration:
                break

            frame = slot.get(timeout=0.1)
            if frame is None:
                now_mono = time.monotonic()
                if (
                    should_stop is not None
                    and now_mono - last_idle_check >= _IDLE_STOP_INTERVAL
                ):
                    last_idle_check = now_mono
                    if should_stop():
                        logger.info("Stopping: should_stop() returned True")
                        break
                if (
                    max_stall is not None
                    and time.monotonic() - last_frame_at >= max_stall
                ):
                    logger.warning(
                        "Stopping: no frame received for %.1fs (max_stall)",
                        max_stall,
                    )
                    stalled = True
                    break
                continue
            last_frame_at = time.monotonic()

            try:
                result = detect_fn(frame)
            except Exception as exc:
                failed += 1
                logger.debug(
                    "Detection failed on frame %d: %s", frame.frame_number, exc
                )
                continue

            processed += 1
            for row in result.detection_rows:
                tag_id = row.get("tag_id")
                if tag_id is not None:
                    tag_ids.add(int(tag_id))
            for sink in sinks:
                try:
                    sink.handle(result)
                    # Optional: only a viewer needs the pixels, so sinks
                    # that do not define this never see a frame.
                    hook = getattr(sink, "handle_frame", None)
                    if hook is not None:
                        hook(frame, result)
                except Exception as exc:
                    sink_errors += 1
                    now_mono = time.monotonic()
                    if now_mono - last_sink_warn >= _SINK_ERROR_WARN_INTERVAL:
                        last_sink_warn = now_mono
                        logger.warning(
                            "Sink %r failed to handle frame %d: %s "
                            "(%d sink failure(s) so far)",
                            sink,
                            frame.frame_number,
                            exc,
                            sink_errors,
                        )

            if on_status is not None:
                try:
                    on_status(
                        LiveProgress(
                            processed=processed,
                            dropped=slot.drops,
                            failed=failed,
                            read_errors=read_errors[0],
                            sink_errors=sink_errors,
                            elapsed=time.monotonic() - started,
                            tag_count=len(tag_ids),
                            frame_number=frame.frame_number,
                            lag=time.time() - frame.timestamp,
                        )
                    )
                except Exception:
                    logger.debug("on_status callback failed", exc_info=True)

            if should_stop is not None and processed % should_stop_every == 0:
                if should_stop():
                    logger.info("Stopping: should_stop() returned True")
                    break

            if status_every and processed % status_every == 0:
                elapsed = time.monotonic() - started
                captured = processed + slot.drops
                emit(
                    f"frame {frame.frame_number} | "
                    f"{processed / elapsed:.1f} fps processed | "
                    f"{captured / elapsed:.1f} fps captured | "
                    f"lag {time.time() - frame.timestamp:.2f}s | "
                    f"dropped {slot.drops} | failed {failed} | "
                    f"tags {len(result.detection_rows)}" + _suffix(status_suffix)
                )
    finally:
        # Each cleanup step is isolated: one raising must not skip, or be
        # skipped by, any of the others. sink.close() in particular is
        # where PickleSink writes its pickle — a suppressed close there
        # would be silent data loss, not just untidiness.
        stop.set()
        thread_joined = thread is None
        if thread is not None:
            try:
                thread.join(timeout=2.0)
                thread_joined = not thread.is_alive()
            except Exception:
                logger.warning("Error joining capture thread", exc_info=True)
        if thread_joined:
            try:
                source.close()
            except Exception:
                logger.warning(
                    "Error closing source %s", source.describe, exc_info=True
                )
        else:
            # The capture thread is still blocked inside a native read
            # (e.g. cv2.VideoCapture.read() on a stalled RTSP source) —
            # calling source.close() here would race a concurrent
            # cap.release() against that in-flight read, a use-after-free
            # in native code. Leave the source to the daemon thread; the
            # process exiting (or the thread eventually unblocking and
            # looping back to stop_event.is_set()) is what releases it.
            logger.warning(
                "Capture thread for %s did not stop within timeout; "
                "leaving source open for the daemon thread instead of "
                "closing it concurrently",
                source.describe,
            )
        counters = {
            "yoto_frames_processed": processed,
            "yoto_frames_dropped": slot.drops,
            "yoto_frames_failed": failed,
            "yoto_sink_errors": sink_errors,
            "yoto_live_ended_utc": datetime.now(timezone.utc).isoformat(),
        }
        if final_attrs is not None:
            try:
                counters.update(final_attrs())
            except Exception:
                logger.debug("final_attrs callback failed", exc_info=True)
        for sink in sinks:
            try:
                updater = getattr(sink, "update_attrs", None)
                if updater is not None:
                    updater(counters)
            except Exception:
                logger.warning(
                    "Error stamping final counters on sink %r", sink, exc_info=True
                )
        for sink in sinks:
            try:
                sink.close()
            except Exception:
                logger.warning("Error closing sink %r", sink, exc_info=True)

    return LiveStats(
        processed=processed,
        dropped=slot.drops,
        failed=failed,
        read_errors=read_errors[0],
        elapsed=time.monotonic() - started,
        tag_ids=tag_ids,
        stalled=stalled,
        sink_errors=sink_errors,
    )
