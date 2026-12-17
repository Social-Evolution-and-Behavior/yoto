"""Own at most one live session, startable and stoppable at runtime.

The server is long-lived and a session is a worker it manages, so the
browser can start and stop sessions without anyone returning to the
terminal.  ``run_session`` is the single construction+run path: the
headless CLI calls it directly on the main thread, and the manager calls
it on a worker thread.  One path means the recording rule — a recording
*we* started is stopped only by the explicit Stop control, never as a
side effect of how a session happened to end — cannot drift between them.
"""

from __future__ import annotations

import argparse
import os
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, NamedTuple

from yoto.constants import LIVE_STATUS_TAIL_LINES
from yoto.exceptions import LiveSessionError
from yoto.live.console import StatusTail
from yoto.live.detector import DetectorHolder
from yoto.live.params import LiveParams
from yoto.live.session import LiveProgress, LiveStats, run_live_session

logger = logging.getLogger(__name__)

#: How long ``restart_with_recording`` waits for the new session to report
#: its output path before returning anyway.  Matches ``stop()``'s default
#: timeout: both bound one step of the same restart.
OUTPUT_READY_TIMEOUT: float = 10.0

#: How long a recording-control call waits for the control lock before
#: giving up.  Short on purpose: a restart holds the lock across Motif
#: network calls, ``stop()`` and ``start()``, and Stop Recording — the
#: only sanctioned way to stop a recording — must stay responsive rather
#: than queue behind that for tens of seconds, or forever if the Motif
#: call hangs.  A refusal the operator can retry beats a hung control.
CONTROL_LOCK_TIMEOUT: float = 2.0

#: Raised as ``RuntimeError`` so the HTTP layer maps it to 409, the same
#: way it maps ``start()``'s "already running" conflict.
#: How long the background restore waits for the session that was
#: writing a stopped recording's pickle to finish before giving up on
#: putting the live view back.  Generous because it holds no request: a
#: long run's final concat-and-compress can take a while, and the Motif
#: stream can stall for a read timeout when its recording ends.
VIEW_RESTORE_TIMEOUT: float = 120.0

#: Seconds between asks to the camera while a recording of ours is
#: believed running.  A recording ends by routes yoto never sees (a Motif
#: duration limit, a full disk, the Motif web UI); without asking, the
#: page and the hub would show "recording" forever after it ended.
RECORDING_WATCH_INTERVAL: float = 2.0

CONTROL_BUSY_MESSAGE = (
    "Recording control is busy with another recording operation; "
    "nothing was changed. Try again in a moment."
)


class SessionSpec(NamedTuple):
    """What the caller chooses per session.

    Everything else — detection parameters, ``--start-recording``, the
    AprilTag preset — comes from the CLI args the process started with and
    is deliberately not settable per session in C1.
    """

    source: str
    save_tracking: bool = True
    output_dir: str | None = None
    #: Whether this session may start a camera recording of its own.
    #: ``None`` follows ``--start-recording``, which is what the CLI's
    #: first session wants.  Sessions the browser starts pass ``False``:
    #: it has a Start Recording control of its own, and inheriting the
    #: flag would make every Start — including the monitor view restored
    #: after Stop Recording — begin another recording.
    start_recording: bool | None = None
    #: A recording the caller has *already* started (the GUI's Start
    #: Recording control).  Set means "adopt this one": ``run_session``
    #: neither starts a recording nor probes for one, so the recording is
    #: started exactly once and with the codec the caller chose, while
    #: the watchdog still arms on the adopted filename.
    recording_filename: str | None = None
    #: With nowhere to save (no recording, no output dir), show the
    #: camera without saving instead of failing.  The hub's cameras start
    #: this way; Record restarts them onto the recording, which saves.
    preview_when_idle: bool = False


class SessionStatus(NamedTuple):
    """A snapshot for the browser."""

    running: bool
    source: str | None
    started_utc: str | None
    output_pkl: str | None
    last_error: str | None
    processed: int
    dropped: int
    failed: int
    read_errors: int
    sink_errors: int
    elapsed: float
    tag_count: int
    capture_fps: float
    processed_fps: float
    stalled: bool
    #: Filename of a recording this process started and that is still
    #: running, or ``None``.  Never cleared by a session ending — nothing
    #: stops a recording but the explicit Stop control, so this stays set
    #: until that control (or the Motif interface) is used.
    still_recording: str | None = None
    #: ``True`` while a recording of ours is running with no tracking
    #: session alive on it — whether tracking never started, failed to
    #: restart, or died by itself.  Derived in ``status()`` from those two
    #: facts rather than latched by whoever noticed it first, so it
    #: appears however tracking was lost and clears the moment tracking
    #: is back.  The UI needs to shout about this: the video is running
    #: but nothing is decoding it.
    recording_without_tracking: bool = False
    #: Codec of ``still_recording``, or ``None``.  Reported because a
    #: running recording's codec cannot be changed: the operator has to be
    #: able to see which one is rolling before asking for another.
    recording_codec: str | None = None
    #: Seconds ``still_recording`` has been rolling, or ``None``.  Timed
    #: from when the recording started rather than from when a session
    #: attached to it, so a tracking restart does not reset the clock the
    #: operator is watching.
    recording_elapsed: float | None = None
    #: Forwarded from the current session's ``DetectorHolder.rebuilding``;
    #: ``False`` when no session is running, since there is no detector to
    #: rebuild.
    detector_rebuilding: bool = False
    #: The tag classifier's agreement meter and settings, or ``None``.
    classifier: dict[str, Any] | None = None
    #: Tags seen / number given / missing / admitted, or ``None``.
    tags: dict[str, Any] | None = None


_IDLE = SessionStatus(
    running=False,
    source=None,
    started_utc=None,
    output_pkl=None,
    last_error=None,
    processed=0,
    dropped=0,
    failed=0,
    read_errors=0,
    sink_errors=0,
    elapsed=0.0,
    tag_count=0,
    capture_fps=0.0,
    processed_fps=0.0,
    stalled=False,
)


def run_session(
    args: argparse.Namespace,
    spec: SessionSpec,
    *,
    view: Any | None = None,
    stop_event: threading.Event | None = None,
    on_status: Callable[[LiveProgress], None] | None = None,
    on_output: Callable[[str | None], None] | None = None,
    params: LiveParams | None = None,
    on_motif: Callable[[Any, str, str | None, bool, str], None] | None = None,
    on_holder: Callable[[DetectorHolder], None] | None = None,
    on_estimator: Callable[[Any], None] | None = None,
    alert: Any | None = None,
) -> LiveStats:
    """Build and run one live session.

    Mirrors what ``_run_live`` did inline before this extraction: resolve
    the Motif client and recording, resolve the output paths, build the
    source, the detect function and the sinks, then run the loop.  Startup
    and the loop share one ``try/finally`` that releases the param lock
    and closes the detector on every exit path — but never stops a
    recording; see the ``finally`` block below for why.
    """
    from yoto import cli as _cli
    from yoto.live.motif import (
        active_recording_filename,
        resolve_api_key,
        resolve_output_dirs,
        start_recording,
    )
    from yoto.live.sinks import AreaFilter, PickleSink
    from yoto.live.sources import MOTIF_SCHEME
    from yoto.live.track import TrackEstimator

    api = None
    serial = None
    api_key = None
    recording_filename = None
    started_recording = False

    may_record = (
        args.start_recording if spec.start_recording is None else spec.start_recording
    )
    if spec.recording_filename is not None:
        # The caller already started the recording, so this session is an
        # attach: starting a second one would be a duplicate Motif start
        # with the wrong codec.
        may_record = False
    if may_record != args.start_recording:
        # Kept on the namespace too: the recording watchdog is built from
        # it, and a session that did not start a recording must still arm
        # the watchdog for the one it is tracking.
        args = argparse.Namespace(**{**vars(args), "start_recording": may_record})

    if params is None:
        params = _cli._build_live_params(args)
    params.begin_session()
    holder = DetectorHolder(params)
    if on_holder is not None:
        on_holder(holder)
    # First in the list, deliberately: run_live_session dispatches sinks
    # in order, so the pickle and the browser view both see a frame the
    # estimator has already consumed.  It is built whether or not
    # tracking is saved — the loop needs positions either way, which is
    # what makes --save-tracking False a usable test mode.
    classifier = getattr(args, "live_classifier", None)
    estimator = TrackEstimator(
        params.track_config,
        # Read every frame: a tag family changed from the page turns the
        # classifier's reads and checks off until it matches again.
        family_ok=lambda: classifier is not None
        and classifier.family == params.tag_family,
        codebook=None if classifier is None else classifier.codebook,
    )
    if on_estimator is not None:
        on_estimator(estimator)
    # The estimator sees only what lies inside the tracking area (and so
    # does the alert, which reads the estimator's positions); the pickle
    # sink gets every row, so clean still has the full frame.
    sinks: list[Any] = [
        AreaFilter(estimator, lambda: None if alert is None else alert.track_zone)
    ]
    alert_sink: Any | None = None
    locked_by_this_session = False

    try:
        if spec.source.startswith(MOTIF_SCHEME):
            parts = [p for p in spec.source[len(MOTIF_SCHEME) :].split("/") if p]
            if len(parts) < 2:
                raise LiveSessionError(
                    f"Malformed source {spec.source!r}; expected "
                    "'motif://<host>/<camera-serial>'"
                )
            host, serial = parts[0], parts[1]
            try:
                from motifapi import MotifApi
            except ImportError as exc:
                raise LiveSessionError(
                    "motifapi is required for motif:// sources and is not "
                    "installed.  It is not on PyPI — install it from the "
                    "loopbio-provided package."
                ) from exc
            api_key = resolve_api_key(host, args.api_key_file)
            api = MotifApi(host, api_key)
            if spec.recording_filename is not None:
                # Adopted: this process started it, just not in this
                # session, so it is still ours to report as left running.
                recording_filename = spec.recording_filename
                started_recording = True
            elif may_record:
                recording_filename = start_recording(
                    api,
                    serial,
                    args.recording_codec,
                    filename=getattr(args, "recording_name", None),
                    duration=getattr(args, "recording_seconds", None),
                )
                started_recording = True
            else:
                recording_filename = active_recording_filename(api, serial)
            if on_motif is not None:
                on_motif(
                    api, serial, recording_filename, started_recording, spec.source
                )

        # A spec can name a recording for a source that is not a
        # motif:// URL (the recording controls hand one over for whatever
        # source is running), and that path is what makes the standard
        # "beside the video" layout reachable, so it is honoured whatever
        # the scheme.
        if recording_filename is None and spec.recording_filename is not None:
            recording_filename = spec.recording_filename

        idle = recording_filename is None and spec.output_dir is None
        paths = resolve_output_dirs(
            recording_filename,
            spec.output_dir,
            save_tracking=spec.save_tracking and not (spec.preview_when_idle and idle),
        )

        source = _cli._build_live_source_for(args, spec.source, api_key=api_key)
        detect_fn = _cli._build_live_detect_fn(args, params, holder)

        if alert is not None:
            # Second, right after the estimator: it reads the positions
            # the estimator has just updated for this frame.
            csv_path = (
                None
                if paths is None
                else os.path.join(
                    paths.raw_dir, paths.stem + args.dataname + "_alerts.csv"
                )
            )
            alert_sink = alert.begin_session(
                replay=getattr(source, "finished", None) is not None,
                csv_path=csv_path,
                recording=recording_filename or source.describe,
                estimator=estimator,
            )
            # Inserted, not appended: it must run before the pickle and
            # the view.  Built here, before the pickle sink, so a failure
            # opening the CSV cannot cost the tracking output.
            sinks.insert(1, alert_sink)

        if paths is not None:
            params.lock()  # saving run: knobs locked until unlocked
            locked_by_this_session = True
            sink = PickleSink(
                parts_dir=paths.parts_dir,
                raw_dir=paths.raw_dir,
                stem=paths.stem,
                source_desc=source.describe,
                flush_interval=args.flush_interval,
                dataname=args.dataname,
                attrs={
                    **_cli._live_attrs(args, serial, recording_filename, params),
                    **_alert_attrs(alert),
                },
                clf=getattr(args, "live_classifier", None),
            )
            sinks.append(sink)
            if on_output is not None:
                on_output(sink.final_pkl)
        elif on_output is not None:
            on_output(None)
        if view is not None:
            view.estimator = estimator
            sinks.append(view)

        should_stop = _cli._build_recording_watchdog(api, serial, recording_filename)
        # A replayed recording runs out; a camera does not.  Its own
        # watchdog rides alongside the recording one, because a source
        # that has stopped delivering frames is invisible to everything
        # else — the loop would simply wait for ever.
        finished = getattr(source, "finished", None)
        if finished is not None:
            recording_stop = should_stop

            def should_stop() -> bool:  # type: ignore[misc]
                if source.finished:
                    print("Recording replayed to the end — ending the session.")
                    return True
                return bool(recording_stop() if recording_stop else False)

        def _final_attrs() -> dict[str, Any]:
            # Called by run_live_session itself, before it stamps counters
            # and closes the sinks — merging the provenance flag into the
            # same ``counters`` dict is what gets it into the written
            # pickle; stamping it afterwards, on an already-closed sink,
            # would silently drop it.
            if not params.changed_midrun:
                return {}
            return {
                "yoto_params_changed_midrun": True,
                "yoto_param_changes": params.change_log(),
            }

        def _status_suffix() -> str:
            parts = []
            if classifier is not None:
                agree = classifier.agreement()
                if agree["n"]:
                    parts.append(f"clf other-id {100 * agree['other']:.2f}%")
            tags = estimator.tags_status()
            if tags["nb_tags"]:
                parts.append(f"tags {tags['seen']}/{tags['nb_tags']}")
            return "".join(f" | {p}" for p in parts)

        return run_live_session(
            source,
            detect_fn,
            sinks,
            status_suffix=_status_suffix,
            stop_event=stop_event,
            max_frames=args.max_frames,
            max_duration=args.max_duration,
            status_every=args.status_every,
            status_line=StatusTail(
                getattr(args, "status_lines", LIVE_STATUS_TAIL_LINES)
            ),
            should_stop=should_stop,
            on_status=on_status,
            final_attrs=_final_attrs,
        )
    finally:
        # A recording is stopped ONLY by the explicit Stop control — not
        # here, not on Ctrl-C, not on a crash. The video is the
        # irreplaceable artifact and Motif owns its lifetime, and the
        # Motif interface can always stop it if needed, so this process
        # never stops one as a side effect of a session ending.
        try:
            if locked_by_this_session:
                params.release()
        finally:
            holder.close()
        if alert_sink is not None:
            # Idempotent: run_live_session normally closed it already, but
            # a startup failure after begin_session must not leave the
            # alert CSV open.
            alert_sink.close()
        try:
            if view is not None:
                view.estimator = None
        except Exception:
            logger.debug("Could not detach the estimator from the view", exc_info=True)


def _alert_attrs(alert: Any | None) -> dict[str, Any]:
    """The zone alert's provenance for the pickle attrs (never the token)."""
    if alert is None:
        return {}
    try:
        state = alert.describe()
    except Exception:
        logger.debug("Could not describe the zone alert", exc_info=True)
        return {}
    if not state.get("settings", {}).get("enabled"):
        return {}
    return {
        "yoto_alert": {
            "zone": state.get("zone"),
            "image_size": state.get("image_size"),
            "settings": state.get("settings"),
        }
    }


class SessionManager:
    """At most one session at a time; one GPU, one detector, one output."""

    def __init__(
        self,
        args: argparse.Namespace,
        view: Any | None = None,
        params: LiveParams | None = None,
        alert: Any | None = None,
    ) -> None:
        from yoto import cli as _cli

        self._args = args
        self._view = view
        #: Process-lifetime zone alert controller, handed to every session.
        self.alert = alert
        #: Process-lifetime parameter object — outlives any single
        #: session so an edit made with no session running still applies
        #: to the next one.
        self.params = params if params is not None else _cli._build_live_params(args)
        #: Called with each session's output path (``None`` when nothing
        #: is being written).  The served CLI path sets it so the
        #: operator still sees where data is going without a browser.
        self.on_output: Callable[[str | None], None] | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._spec: SessionSpec | None = None
        self._progress: LiveProgress | None = None
        self._output_pkl: str | None = None
        self._started_utc: str | None = None
        self._last_error: str | None = None
        self._stalled = False
        self._done = threading.Event()
        self._done.set()
        #: Set the moment ``_on_output`` fires for the current session —
        #: that happens right after the sink is created, well before the
        #: source is opened, so it is a cheap, race-free way to know the
        #: new session's output path (if any) is resolved and visible in
        #: ``status()``.
        self._output_ready = threading.Event()
        #: Set by ``_on_motif`` once a Motif session has started; kept
        #: (not cleared in ``stop()``) so the recording-control methods
        #: still work between sessions, e.g. starting a recording from an
        #: idle picker.
        self._api: Any | None = None
        self._serial: str | None = None
        #: The ``motif://host/serial`` source the retained ``_api``/
        #: ``_serial`` belong to, kept (like them) across sessions.  A
        #: recording lives on that camera, so a restart must put tracking
        #: back on *it* — ``_spec`` is cleared by ``stop()`` and
        #: ``args.source`` may name a different camera entirely.
        self._motif_source: str | None = None
        self._recording_filename: str | None = None
        #: Whether *this process* started ``_recording_filename`` (as
        #: opposed to merely attaching to one already running) — gates
        #: ``status().still_recording``, since only a recording we started
        #: is ours to report as left running.
        self._recording_started = False
        #: When ``_recording_filename`` started, for the page's
        #: "recording for hh:mm:ss" clock.  Moves with the three
        #: ownership fields, and survives an attach to our own
        #: recording: the camera has been rolling since it started,
        #: not since this session noticed.
        self._recording_since: float | None = None
        #: Codec of ``_recording_filename`` while ``_recording_started``
        #: is ``True``; ``None`` otherwise.  A running recording's codec
        #: cannot be changed in place, so a Start Recording asking for a
        #: different one has to be refused rather than silently ignored.
        self._recording_codec: str | None = None
        #: The current session's detector, set via ``on_holder`` and
        #: cleared when the session ends — ``request_detector_rebuild``
        #: and ``status().detector_rebuilding`` are no-ops/``False``
        #: without one.
        self._holder: DetectorHolder | None = None
        #: The current session's track estimator (tags status, admission).
        self._estimator: Any = None
        #: Serializes the recording-control operations against each other.
        #: Deliberately *not* ``_lock``: these hold it across Motif
        #: network calls and across ``stop()``/``start()``, and
        #: ``status()`` must never block behind that.
        self._control_lock = threading.Lock()
        #: Held by the background view restore, so a slow wind-down
        #: cannot stack restorers.
        self._restore_lock = threading.Lock()
        #: Asks the camera whether our recording is still running; see
        #: ``_watch_recording``.  One at a time, started on demand.
        self._watch_thread: threading.Thread | None = None
        #: Bumped per session.  A worker winding down still reports its
        #: output path and its final counters, and those callbacks can
        #: land after the next session has started — the stale path then
        #: shows as "Writing <file>" for a session that writes nothing.
        #: Callbacks carry the generation they belong to and the stale
        #: ones are dropped.
        self._generation = 0

    # -- lifecycle -----------------------------------------------------

    def start(self, spec: SessionSpec) -> None:
        """Start a session.  Raises if one is already running.

        The slot is claimed atomically under the lock (``_done.clear()``
        happens in the same critical section as the "already running"
        check) so two concurrent callers cannot both pass the guard —
        without this, checking ``_thread.is_alive()`` and then assigning
        ``_thread`` in two separate lock acquisitions lets both threads
        observe "not running" and both start a session.  Validation runs
        after the claim, and a validation failure releases it, so a bad
        source leaves the manager idle and startable rather than wedged.
        """
        with self._lock:
            if not self._done.is_set():
                raise RuntimeError("A live session is already running")
            self._done.clear()
            self._generation += 1
            self._output_ready.clear()
            self._stop = threading.Event()
            self._spec = spec
            self._progress = None
            self._output_pkl = None
            self._last_error = None
            self._stalled = False
            self._started_utc = datetime.now(timezone.utc).isoformat()

        try:
            from yoto import cli as _cli

            _cli._build_live_source_for(self._args, spec.source)
        except Exception as exc:
            with self._lock:
                self._spec = None
                self._last_error = str(exc)
                self._done.set()
            raise

        thread = threading.Thread(
            target=self._run, args=(spec,), name="yoto-live-session", daemon=True
        )
        with self._lock:
            self._thread = thread
        thread.start()

    def _run(self, spec: SessionSpec) -> None:
        with self._lock:
            generation = self._generation

        def current() -> bool:
            with self._lock:
                return self._generation == generation

        def fresh(callback: Callable[[Any], None]) -> Callable[[Any], None]:
            """*callback*, muted once this session has been superseded."""

            def guarded(value: Any) -> None:
                if current():
                    callback(value)

            return guarded

        try:
            stats = run_session(
                self._args,
                spec,
                view=self._view,
                stop_event=self._stop,
                on_status=fresh(self._on_status),
                on_output=fresh(self._on_output),
                params=self.params,
                on_motif=self._on_motif,
                on_holder=fresh(self._on_holder),
                on_estimator=fresh(self._on_estimator),
                alert=self.alert,
            )
            if current():
                with self._lock:
                    self._stalled = stats.stalled
        except Exception as exc:
            logger.warning("Live session ended with an error: %s", exc)
            if current():
                with self._lock:
                    self._last_error = str(exc)
        finally:
            with self._lock:
                if self._generation == generation:
                    self._holder = None
                    self._estimator = None
            self._done.set()

    def _on_motif(
        self,
        api: Any,
        serial: str,
        filename: str | None,
        started: bool,
        source: str,
    ) -> None:
        with self._lock:
            # A session that merely attaches reports ``started=False``
            # even when it re-found the very recording this process
            # started, so taking ``started`` at face value would make a
            # recording of ours stop being reported as ours (and lose the
            # codec that hangs off that flag) on the next session start.
            ours = (
                filename is not None
                and filename == self._recording_filename
                and self._recording_started
            )
            self._api = api
            self._serial = serial
            self._motif_source = source
            self._recording_filename = filename
            self._recording_started = started or ours
            if started and not ours:
                self._recording_since = time.time()
            elif not (started or ours):
                self._recording_since = None
            if started and not ours:
                # This session started it itself, so it carries the codec
                # the process was launched with.
                self._recording_codec = getattr(self._args, "recording_codec", None)
            elif not self._recording_started:
                self._recording_codec = None
            watch = self._recording_started
        if watch:
            self._ensure_recording_watch()

    def _on_holder(self, holder: DetectorHolder) -> None:
        with self._lock:
            self._holder = holder

    def _on_estimator(self, estimator: Any) -> None:
        with self._lock:
            self._estimator = estimator

    def remove_admitted(self, tag_id: int) -> bool | None:
        """Take an admitted tag out of the colony; None with no session."""
        with self._lock:
            estimator = self._estimator
        if estimator is None:
            return None
        return bool(estimator.remove_admitted(int(tag_id)))

    def _classifier_status(self) -> dict[str, Any] | None:
        clf = getattr(self._args, "live_classifier", None)
        if clf is None:
            return None
        return {
            **clf.agreement(),
            "cutoff": self.params.snapshot().clf_min_conf,
            "family": clf.family,
            "family_ok": clf.family == self.params.tag_family,
            "device": "GPU" if clf.on_gpu else "CPU",
            "failed_frames": clf.failed_frames,
        }

    @property
    def default_output_dir(self) -> str | None:
        """The folder ``--output-dir`` configured, if any.

        Exposed so a route need not reach into the CLI namespace.
        """
        return getattr(self._args, "output_dir", None)

    def request_detector_rebuild(self) -> None:
        """Ask the current session's detector to rebuild.  No-op if idle.

        Thin forwarder so a route never has to reach into a session-scoped
        ``DetectorHolder`` itself.
        """
        with self._lock:
            holder = self._holder
        if holder is not None:
            holder.request_rebuild()

    def detector_state(self) -> dict[str, Any]:
        """Rebuild state of the current session's detector.

        Thin forwarder for the same reason as
        :meth:`request_detector_rebuild`: the holder is session-scoped, so
        a route must not reach into it.  With no session running there is
        nothing rebuilding and nothing has failed, so the idle state is
        reported rather than an error — a failed rebuild that kept the old
        decoder is only meaningful while that decoder is in use.
        """
        with self._lock:
            holder = self._holder
        if holder is None:
            return {"rebuilding": False, "errors": 0, "last_error": None}
        return {
            "rebuilding": holder.rebuilding,
            "errors": holder.rebuild_errors,
            "last_error": holder.last_error,
        }

    def stop(self, timeout: float = 10.0) -> bool:
        """Stop the session and wait for it to finalise its output.

        Returns ``True`` if the worker finished within *timeout*, ``False``
        if it did not — in which case a sink's output may still be being
        written.  Never raises, so an HTTP route can still respond; a
        timeout is instead logged so it is observable.
        """
        with self._lock:
            thread = self._thread
        self._stop.set()
        if thread is not None:
            thread.join(timeout=timeout)
        finished = self._done.wait(timeout=timeout)
        with self._lock:
            if thread is not None and not thread.is_alive():
                self._thread = None
                self._spec = None
                if finished:
                    # The pickle is written and final once the worker has
                    # wound down, so keeping the path here would have the
                    # page report "Writing <path>" for a finished file
                    # until the next session started.  A timed-out worker
                    # may still be writing, so that path is kept.
                    self._output_pkl = None
        if not finished:
            logger.warning(
                "Live session did not stop within %.1fs; its output may "
                "still be being written",
                timeout,
            )
        return finished

    def wait(
        self,
        stop_event: threading.Event,
        *,
        until_session_ends: bool = False,
    ) -> None:
        """Block until *stop_event* is set, then stop any running session.

        With *until_session_ends*, also return once the session has ended
        by itself.  Only a bounded CLI run wants that: the server
        outliving a session is the point of the design, so waiting for a
        signal is the default.
        """
        while not stop_event.wait(timeout=0.25):
            if until_session_ends and self._done.is_set():
                break
        self.stop()

    # -- recording control -------------------------------------------------

    def restart_with_recording(
        self,
        codec: str,
        *,
        name: str | None = None,
        save_tracking: bool = True,
        output_dir: str | None = None,
        duration: int | None = None,
    ) -> None:
        """Start a recording and restart tracking onto it.

        *name* is passed to Motif as the recording's filename, and only
        applies when this call actually starts the recording: an adopted
        one is already named.  *save_tracking* decides whether the new
        session writes a pickle, so a recording can be made with the
        overlay running and nothing saved.  *output_dir* is where that
        pickle goes, falling back to ``--output-dir`` and then to the
        recording's own directory.  *duration* is whole seconds and is
        enforced by Motif, not by yoto.

        Four steps, in this order, so the pickle always matches the
        recording it describes:

        1. stop and join the current session, finalising its pickle
        2. start the recording
        3. resolve the output paths from the returned filename
        4. start a fresh saving session on that path

        The steps are not individually reversible, so the failure
        behaviour is deliberate: if step 2 fails the manager is left idle
        (the old session's output path belonged to the previous recording,
        so silently restarting it would mislabel data); if step 4 fails the
        **recording is left running**, because the user asked for a
        recording and the video is the irreplaceable artifact.

        The whole sequence runs under ``_control_lock``, so two clicks on
        Start Recording (FastAPI serves sync routes from a threadpool)
        issue exactly one Motif start.  That lock is acquired with a short
        timeout: a control call that would have to queue behind this one's
        network calls is refused as busy instead, which is what keeps Stop
        Recording responsive.

        Whether a recording is already running is decided by asking the
        camera every time, not by trusting this process's ownership
        flags: a recording can end without the Stop control (a duration
        limit, a full disk, the Motif web UI) and nothing clears them
        then, and a recording can equally have been *started* from the
        Motif web UI on a camera this process attached to while idle,
        which no ownership flag records at all.

        When the camera confirms a recording of ours is still running,
        step 2 is skipped entirely: with tracking on it this returns as
        a no-op (a true double-click), without tracking it *adopts* the running
        recording rather than starting a second one that would orphan the
        first, and with a different codec requested it raises, since a
        running recording's codec cannot be changed.  When the camera is
        recording something that is not ours — including a recording
        this process never saw start — that is adopted too, for the same
        reason.  When it is recording nothing, the stale
        ownership flags are cleared and a new recording is started.
        """
        from yoto.live.motif import active_recording_filename, start_recording

        if not self._control_lock.acquire(timeout=CONTROL_LOCK_TIMEOUT):
            raise RuntimeError(CONTROL_BUSY_MESSAGE)
        try:
            # One snapshot of the retained Motif identity: reading _api
            # and _serial separately could pair the new session's client
            # with the previous camera's serial and control a recording
            # nobody asked to control.
            with self._lock:
                api = self._api
                serial = self._serial
                # The recording this process believes it started on this
                # camera.  A belief only; the probe below asks the camera.
                ours = self._recording_filename if self._recording_started else None
                ours_codec = self._recording_codec
                tracking = self._thread is not None and self._thread.is_alive()
                # Restart on the camera the recording will live on, not on
                # whatever source this process happened to be launched
                # with; fall back to the launch source only when no Motif
                # session has ever run.
                source = self._motif_source or getattr(self._args, "source", None)

            if api is None or serial is None:
                raise LiveSessionError(
                    "Recording control needs a motif:// source; there is no "
                    "recording to control."
                )
            adopt: str | None = None
            # Always ask the camera what it is writing, whatever this
            # process believes.  The ownership fields are a *belief* on
            # both sides: a recording ends by routes this process never
            # sees (a Motif duration limit, a full disk, someone pressing
            # stop in the Motif web UI) and only stop_recording_only
            # clears them; and a recording can *begin* by routes it never
            # sees either (the Motif web UI, on a camera attached to while
            # idle), which no ownership field ever records.  Probing only
            # when a recording is believed to be ours would miss exactly
            # that second case and start a second recording on a camera
            # already rolling.  Read-only, and deliberately not under
            # self._lock — the state lock must never cover Motif I/O.  If
            # the probe itself raises, nothing is started and nothing is
            # stopped: acting on an unknown camera state is worse than
            # refusing.  (An outage cannot be worked around by skipping
            # the probe: start_recording is a Motif call to the same host,
            # so it would fail too.)
            running = active_recording_filename(api, serial)
            if ours is None or running != ours:
                # The camera is not recording what we believed was ours
                # (including when we believed nothing).  Drop the three
                # ownership fields together — a stale filename in
                # status().still_recording is what pins the operator to a
                # finished file — and decide from the camera's answer.
                with self._lock:
                    self._recording_filename = None
                    self._recording_started = False
                    self._recording_codec = None
                    self._recording_since = None
                ours = None
            if running is not None and ours is None:
                # The camera is recording something that is not ours
                # (started from the Motif web UI, say, and merely
                # attached to).  Starting a second recording here is
                # exactly the orphaning failure the recording rule
                # forbids, so adopt what is running instead.  The
                # adopted recording is then reported as ours, since
                # otherwise nothing tells the operator the camera is
                # still rolling after the server exits.
                adopt = running
            if ours is not None:
                if ours_codec != codec:
                    # The codec is fixed when the recording starts, so
                    # honouring this would mean stopping the recording —
                    # which only the Stop Recording control may do.
                    raise LiveSessionError(
                        f"A recording started by this process is already "
                        f"running with codec {ours_codec!r}, and the codec of "
                        f"a running recording cannot be changed. Use the Stop "
                        f"Recording control first, then start a new recording "
                        f"with {codec!r}."
                    )
                if tracking:
                    # Idempotent: a recording of ours is already running
                    # with tracking on it, so there is nothing to start.
                    return
                # A recording of ours is running with nothing tracking it
                # (the session was stopped, or it died).  Adopt it:
                # starting a second Motif recording on this camera would
                # orphan the first one, and nothing would report it.
                adopt = ours
            if source is None:
                raise LiveSessionError(
                    "No session is running and no default source is "
                    "configured, so there is no source to restart tracking "
                    "on. Start a session first."
                )

            if not self.stop():
                # The old worker is still appending frames.  Starting the
                # recording now would let frames captured after it began
                # land in the pre-recording pickle — and start() would
                # raise anyway, abandoning a recording we just started.
                raise LiveSessionError(
                    "The previous session did not stop in time, so its "
                    "output is still being written; not starting a "
                    "recording that would be mislabelled.  Try again."
                )
            filename = (
                adopt
                if adopt is not None
                else start_recording(
                    api, serial, codec, filename=name, duration=duration
                )
            )
            with self._lock:
                self._recording_filename = filename
                # Ours, so status().still_recording must report it — that
                # notice is the only thing telling the operator the camera
                # is still rolling after the server exits.
                self._recording_started = True
                self._recording_codec = codec
                if self._recording_since is None or filename != adopt:
                    # A recording we just started begins now; an adopted
                    # one has been running since before this click, and
                    # its clock must not restart.
                    self._recording_since = time.time()
            self._ensure_recording_watch()
            # A configured output directory wins: yoto may be running
            # somewhere that cannot write beside the recording, and
            # ``resolve_output_dirs`` then makes a folder named after the
            # recording inside it.  With none configured, passing None
            # lets it use the recording's own directory, which is the
            # standard layout offline ``detect`` would have produced.
            self.start(
                SessionSpec(
                    source=source,
                    save_tracking=save_tracking,
                    output_dir=output_dir or self.default_output_dir,
                    recording_filename=filename,
                )
            )
            # The new session resolves and reports its output path (or
            # None, for a non-saving one) right after the sink is created,
            # well before it opens the source — so this is a short,
            # bounded wait, not a wait for the session itself to do
            # anything slow.  Either event firing (output resolved, or the
            # session already ended) means status() now reflects the new
            # session.
            deadline = time.monotonic() + OUTPUT_READY_TIMEOUT
            while not self._output_ready.is_set() and not self._done.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                # Sliced because two events must be watched at once; the
                # wait blocks rather than spinning.
                self._output_ready.wait(min(0.05, remaining))
        finally:
            self._control_lock.release()

    def stop_recording_only(self) -> None:
        """Stop the camera recording and fall back to watching.

        Stopping the video ends the session that was writing into that
        recording's pickle — one pickle describes one video, so it has to
        finalise with it — but the operator is still standing at the
        camera, so tracking restarts immediately in monitor mode: the
        overlay, the counts and the parameter panel stay live and nothing
        is written.  Without that, stopping a recording left a frozen
        last frame on screen and a page with nothing running.

        The one code path in yoto that stops a recording; it runs under
        ``_control_lock`` so it cannot interleave with a restart.  It
        waits only ``CONTROL_LOCK_TIMEOUT`` for that lock and then raises:
        a restart can hold it for tens of seconds, and a Stop control that
        hangs for that long is worse than one that says "busy, try again".
        """
        from yoto.live.motif import stop_recording

        if not self._control_lock.acquire(timeout=CONTROL_LOCK_TIMEOUT):
            raise RuntimeError(CONTROL_BUSY_MESSAGE)
        try:
            with self._lock:
                api = self._api
                serial = self._serial
            if api is None or serial is None:
                raise LiveSessionError(
                    "Recording control needs a motif:// source; there is no "
                    "recording to control."
                )
            with self._lock:
                watching = self._spec.source if self._spec else None
            stop_recording(api, serial)
            with self._lock:
                self._recording_filename = None
                self._recording_started = False
                self._recording_codec = None
                self._recording_since = None
            if watching is None:
                return
            # Putting the view back waits for the old session to finalise
            # its pickle, and that can outlast any sensible request: a
            # long run's final concat-and-compress takes time, and the
            # Motif stream can stall for a read timeout once its
            # recording ends.  The recording is already stopped, which is
            # what was asked for, so the handoff runs on its own thread
            # and this returns now.  Failing the request instead reported
            # an error for work that had succeeded, and left the operator
            # pressing Start against a session still winding down.
            threading.Thread(
                target=self._restore_view,
                args=(watching,),
                name="yoto-live-restore",
                daemon=True,
            ).start()
        finally:
            self._control_lock.release()

    def _ensure_recording_watch(self) -> None:
        """Start ``_watch_recording`` unless one is already running."""
        with self._lock:
            if self._watch_thread is not None and self._watch_thread.is_alive():
                return
            self._watch_thread = threading.Thread(
                target=self._watch_recording, name="yoto-live-rec-watch", daemon=True
            )
            self._watch_thread.start()

    def _watch_recording(self) -> None:
        """Follow the camera while a recording of ours is believed running.

        When the camera is no longer writing it (a Motif duration limit,
        a full disk, the Motif web UI), clear the ownership fields and put
        the monitor view back -- what Stop does, minus the Motif stop
        call, so ``status()`` and the hub tell the truth.  A camera that
        does not answer leaves everything as it is: not knowing is not
        the same as ended, and the hub treats an unknown camera as
        recording.  Exits once nothing of ours is believed running.
        """
        from yoto.live import motif as live_motif

        while True:
            time.sleep(RECORDING_WATCH_INTERVAL)
            with self._lock:
                api, serial = self._api, self._serial
                ours = self._recording_filename if self._recording_started else None
            if ours is None or api is None or serial is None:
                return
            try:
                running = live_motif.active_recording_filename(api, serial)
            except Exception:  # noqa: BLE001 -- unknown, keep the belief
                continue
            if running == ours:
                continue
            # Record and Stop hold this lock across their own camera
            # calls; if one is in flight it decides, so ask again later.
            if not self._control_lock.acquire(timeout=CONTROL_LOCK_TIMEOUT):
                continue
            try:
                with self._lock:
                    still = (
                        self._recording_filename if self._recording_started else None
                    )
                    if still != ours:
                        continue  # Record or Stop changed it meanwhile
                    self._recording_filename = None
                    self._recording_started = False
                    self._recording_codec = None
                    self._recording_since = None
                    watching = (self._spec.source if self._spec else None) or (
                        self._motif_source
                    )
                logger.info("Recording %s ended on the camera, not by yoto", ours)
            finally:
                self._control_lock.release()
            if watching is not None:
                threading.Thread(
                    target=self._restore_view,
                    args=(watching,),
                    name="yoto-live-restore",
                    daemon=True,
                ).start()
            return

    def _restore_view(self, source: str) -> None:
        """Wait out the stopped recording's session, then watch again.

        Runs on its own thread.  Every way this can fail leaves the
        camera untouched and the page telling the truth — no session
        running — which is why none of it raises.
        """
        if not self._restore_lock.acquire(blocking=False):
            return  # a restore is already in flight
        try:
            if not self.stop(timeout=VIEW_RESTORE_TIMEOUT):
                logger.warning(
                    "The session that was writing the stopped recording's "
                    "tracking data has not finished after %.0fs; leaving the "
                    "view stopped rather than starting one beside it",
                    VIEW_RESTORE_TIMEOUT,
                )
                return
            if not self._control_lock.acquire(timeout=CONTROL_LOCK_TIMEOUT):
                return  # another recording operation owns the camera now
            try:
                if not self._done.is_set():
                    return  # something else started a session meanwhile
                self.start(
                    SessionSpec(
                        source=source, save_tracking=False, start_recording=False
                    )
                )
            except (RuntimeError, LiveSessionError) as exc:
                logger.warning("Could not restore the live view: %s", exc)
            finally:
                self._control_lock.release()
        finally:
            self._restore_lock.release()

    # -- state -----------------------------------------------------------

    def _on_status(self, progress: LiveProgress) -> None:
        with self._lock:
            self._progress = progress

    def _on_output(self, path: str | None) -> None:
        with self._lock:
            self._output_pkl = path
        self._output_ready.set()
        callback = self.on_output
        if callback is not None:
            try:
                callback(path)
            except Exception:
                logger.debug("on_output callback failed", exc_info=True)

    def active_webcam_index(self) -> int | None:
        """The webcam index a running session holds, if any.

        Discovery uses this to avoid probing a device in use — probing
        opens it.
        """
        with self._lock:
            spec = self._spec
            running = self._thread is not None and self._thread.is_alive()
        if not running or spec is None:
            return None
        try:
            return int(spec.source)
        except (TypeError, ValueError):
            return None

    def status(self) -> SessionStatus:
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            spec = self._spec
            progress = self._progress
            out = self._output_pkl
            started = self._started_utc
            err = self._last_error
            stalled = self._stalled
            still_recording = (
                self._recording_filename if self._recording_started else None
            )
            recording_codec = self._recording_codec if still_recording else None
            since = self._recording_since if still_recording else None
            holder = self._holder
            estimator = self._estimator
        classifier = self._classifier_status()
        tags = None
        if estimator is not None and running:
            try:
                tags = estimator.tags_status()
            except Exception:  # noqa: BLE001 - status must never fail
                logger.debug("Could not read the tags status", exc_info=True)
        # Derived, never latched: a recording of ours rolling with no
        # tracking thread alive on it is the state the operator most
        # needs to notice, and it must raise itself however tracking was
        # lost — including a session that died on its own, which no
        # producer used to cover — and clear itself as soon as tracking
        # is running again.
        recording_without_tracking = still_recording is not None and not running
        recording_elapsed = None if since is None else max(0.0, time.time() - since)
        detector_rebuilding = holder.rebuilding if holder is not None else False
        if progress is None:
            return _IDLE._replace(
                running=running,
                source=spec.source if spec else None,
                started_utc=started,
                output_pkl=out,
                last_error=err,
                stalled=stalled,
                still_recording=still_recording,
                recording_codec=recording_codec,
                recording_elapsed=recording_elapsed,
                recording_without_tracking=recording_without_tracking,
                detector_rebuilding=detector_rebuilding,
                classifier=classifier,
                tags=tags,
            )
        elapsed = progress.elapsed or 1e-9
        return SessionStatus(
            running=running,
            source=spec.source if spec else None,
            started_utc=started,
            output_pkl=out,
            last_error=err,
            processed=progress.processed,
            dropped=progress.dropped,
            failed=progress.failed,
            read_errors=progress.read_errors,
            sink_errors=progress.sink_errors,
            elapsed=progress.elapsed,
            tag_count=progress.tag_count,
            capture_fps=(progress.processed + progress.dropped) / elapsed,
            processed_fps=progress.processed / elapsed,
            stalled=stalled,
            still_recording=still_recording,
            recording_codec=recording_codec,
            recording_elapsed=recording_elapsed,
            recording_without_tracking=recording_without_tracking,
            detector_rebuilding=detector_rebuilding,
            classifier=classifier,
            tags=tags,
        )
