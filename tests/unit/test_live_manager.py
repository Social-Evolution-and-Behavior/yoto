"""Tests for the live session manager."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from yoto import cli
from yoto.live.manager import SessionManager, SessionSpec
from yoto.live.sinks import FrameResult
from yoto.live.sources import LiveFrame


class _StubSource:
    def __init__(self, opened: threading.Event | None = None):
        self.closed = False
        self._n = 0
        #: Set on open(), which happens *after* run_session has finished
        #: its Motif handshake — so waiting on it is a race-free way to
        #: know the manager has seen this session's api/serial.
        self._opened = opened

    def open(self):
        if self._opened is not None:
            self._opened.set()

    def read(self):
        time.sleep(0.002)
        self._n += 1
        return LiveFrame(np.zeros((8, 8, 3), np.uint8), self._n, float(self._n))

    def close(self):
        self.closed = True

    @property
    def describe(self):
        return "stub"


def _detect(frame):
    return FrameResult(frame.frame_number, frame.timestamp, [], [])


@pytest.fixture()
def manager(monkeypatch):
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(),
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda args, params, holder: _detect
    )
    args = cli.build_parser().parse_args(["live", "0", "--save-tracking", "False"])
    return SessionManager(args)


def test_manager_starts_and_reports_running(manager):
    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        for _ in range(100):
            if manager.status().running:
                break
            time.sleep(0.01)
        assert manager.status().running is True
        assert manager.status().source == "0"
    finally:
        manager.stop()


def test_manager_stop_joins_so_output_is_final(manager, tmp_path):
    # save_tracking=True and a real output_dir so a PickleSink is
    # actually created: this must not merely observe status().running
    # go False (that is derived from is_alive() and would pass even
    # against a stop() that never joined), it must observe the sink's
    # output landing on disk before stop() returns.
    manager.start(SessionSpec(source="0", save_tracking=True, output_dir=str(tmp_path)))
    manager.stop()
    assert manager.status().running is False
    pkls = [
        p
        for p in tmp_path.rglob("*.pkl*")
        if not p.name.startswith("part")
        and not p.name.endswith(("_yolo.pkl.zst", "_frames.pkl.zst"))
    ]
    assert len(pkls) == 1


def test_a_stopped_session_no_longer_reports_an_output_in_progress(manager, tmp_path):
    """The page renders a non-empty ``output_pkl`` as "Writing <path>".

    ``stop()`` waits for the pickle to be written, so once it returns
    there is nothing in progress; the path used to linger until the next
    session started, leaving the page claiming a finished file was still
    being written.
    """
    manager.start(SessionSpec(source="0", save_tracking=True, output_dir=str(tmp_path)))
    for _ in range(1000):
        if manager.status().output_pkl:
            break
        time.sleep(0.01)
    assert manager.status().output_pkl is not None
    manager.stop()
    assert manager.status().output_pkl is None


def test_second_start_while_running_raises(manager):
    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        with pytest.raises(RuntimeError, match="already running"):
            manager.start(SessionSpec(source="0", save_tracking=False))
    finally:
        manager.stop()


def test_manager_is_startable_again_after_stop(manager):
    manager.start(SessionSpec(source="0", save_tracking=False))
    manager.stop()
    manager.start(SessionSpec(source="0", save_tracking=False))
    manager.stop()
    assert manager.status().running is False


def test_status_carries_live_counters(manager):
    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        for _ in range(200):
            if manager.status().processed > 0:
                break
            time.sleep(0.01)
        st = manager.status()
        assert st.processed > 0
        assert st.capture_fps >= st.processed_fps > 0
    finally:
        manager.stop()


def test_wait_returns_when_the_process_stop_event_is_set(manager):
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    started = time.monotonic()
    manager.wait(stop)
    assert time.monotonic() - started < 5.0


def test_start_with_a_bad_source_records_the_error(manager, monkeypatch):
    def boom(args, source, api_key=None):
        from yoto.exceptions import LiveSessionError

        raise LiveSessionError("malformed source")

    monkeypatch.setattr(cli, "_build_live_source_for", boom)
    with pytest.raises(Exception, match="malformed source"):
        manager.start(SessionSpec(source="motif://nope", save_tracking=False))
    assert manager.status().running is False
    assert "malformed source" in manager.status().last_error

    # The failed claim must be released, so the manager is startable again
    # with a source that validates cleanly.
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(),
    )
    manager.start(SessionSpec(source="0", save_tracking=False))
    manager.stop()


def test_concurrent_starts_claim_the_slot_exactly_once(manager, monkeypatch):
    """Two concurrent start() calls must not both launch a session.

    Reproduces the race in the old start(): checking is_alive() and then
    assigning _thread in two separate lock acquisitions let two callers
    both observe "not running" and both start a worker.
    """
    stub_build = cli._build_live_source_for  # the fixture's stub

    def slow_build(args, source, api_key=None):
        time.sleep(0.15)
        return stub_build(args, source, api_key=api_key)

    monkeypatch.setattr(cli, "_build_live_source_for", slow_build)

    results: list[object] = []

    def _go():
        try:
            manager.start(SessionSpec(source="0", save_tracking=False))
            results.append("ok")
        except RuntimeError as exc:
            results.append(exc)

    threads = [threading.Thread(target=_go) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    try:
        oks = [r for r in results if r == "ok"]
        errors = [r for r in results if isinstance(r, RuntimeError)]
        assert len(oks) == 1
        assert len(errors) == 1
        assert "already running" in str(errors[0])

        with manager._lock:
            thread = manager._thread
        assert thread is not None and thread.is_alive()
    finally:
        manager.stop()


def test_active_webcam_index_reports_the_device_in_use(manager):
    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        assert manager.active_webcam_index() == 0
    finally:
        manager.stop()
    assert manager.active_webcam_index() is None


def _bounded_manager(monkeypatch, max_frames: int = 2) -> SessionManager:
    """A manager whose session ends by itself after *max_frames* frames."""
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(),
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda args, params, holder: _detect
    )
    args = cli.build_parser().parse_args(
        ["live", "0", "--save-tracking", "False", "--max-frames", str(max_frames)]
    )
    return SessionManager(args)


def test_wait_returns_when_the_session_ends_by_itself(monkeypatch):
    # A bounded run must not hold the port open waiting for a signal that
    # is never coming; the next invocation would die on bind.
    session_manager = _bounded_manager(monkeypatch)
    session_manager.start(SessionSpec(source="0", save_tracking=False))
    stop = threading.Event()
    done = threading.Event()

    def run() -> None:
        session_manager.wait(stop, until_session_ends=True)
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert done.wait(timeout=10.0), "wait() never returned after the session ended"
    assert not stop.is_set()  # it ended on its own, not by a signal


def test_wait_keeps_serving_after_the_session_ends_by_default(monkeypatch):
    # The server outliving a session is the point of the design: the
    # default wait must keep going so another session can be started from
    # the browser.
    session_manager = _bounded_manager(monkeypatch)
    session_manager.start(SessionSpec(source="0", save_tracking=False))
    stop = threading.Event()
    done = threading.Event()

    def run() -> None:
        session_manager.wait(stop)
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert session_manager._done.wait(timeout=10.0)  # the session has finished
    assert not done.wait(timeout=1.0), "wait() returned without a stop signal"
    stop.set()
    assert done.wait(timeout=10.0)


def test_on_output_callback_reports_the_output_path(monkeypatch):
    # The served CLI path prints this; without the callback it only ever
    # reached the manager's status dict.
    seen: list[str | None] = []
    session_manager = _bounded_manager(monkeypatch, max_frames=1)
    session_manager.on_output = seen.append
    session_manager.start(SessionSpec(source="0", save_tracking=False))
    session_manager.stop()
    assert seen == [None]  # monitor-only session: nothing is being written


def test_changed_midrun_flag_lands_in_the_written_pickle(monkeypatch, tmp_path):
    """Provenance must survive into the pickle attrs, not merely into
    ``LiveParams`` — a saving session's own ``finally`` used to stamp
    ``yoto_params_changed_midrun``/``yoto_param_changes`` after
    ``run_live_session`` had already flushed and closed the
    ``PickleSink``, so the flag never reached the file on disk.
    """
    import pandas as pd

    from yoto.detection import _build_apriltag_params_simple
    from yoto.live.manager import run_session
    from yoto.live.params import LiveParams

    params = LiveParams(
        _build_apriltag_params_simple(),
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=100,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="unused.pt",
    )

    def _detect(frame):
        # A mid-run, explicitly-unlocked parameter change — the scenario
        # the "unlock behind a warning" affordance exists for.
        if frame.frame_number == 1:
            params.unlock(acknowledged=True)
            params.update({"conf": 0.5}, frame=frame.frame_number)
        return FrameResult(frame.frame_number, frame.timestamp, [], [])

    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(),
    )
    monkeypatch.setattr(cli, "_build_live_detect_fn", lambda a, p, h: _detect)

    args = cli.build_parser().parse_args(
        ["live", "0", "--max-frames", "3", "--output-dir", str(tmp_path)]
    )
    run_session(
        args,
        SessionSpec(source="0", save_tracking=True, output_dir=str(tmp_path)),
        params=params,
    )

    pkls = [
        p
        for p in tmp_path.rglob("*.pkl*")
        if not p.name.startswith("part")
        and not p.name.endswith(("_yolo.pkl.zst", "_frames.pkl.zst"))
    ]
    assert len(pkls) == 1
    attrs = pd.read_pickle(pkls[0]).attrs
    assert attrs.get("yoto_params_changed_midrun") is True
    changes = attrs.get("yoto_param_changes")
    assert changes and any(c.get("knob") == "conf" for c in changes)


def test_an_idle_parameter_edit_is_recorded_in_the_written_pickle(
    monkeypatch, tmp_path
):
    """Edits made with no session running configure the *next* session.

    The attrs used to be stamped from the launch args, so tuning a knob
    from the idle page and then starting a saving run wrote a provenance
    block naming the launch values — and ``changed_midrun`` is false for
    an idle edit, so nothing flagged the divergence.
    """
    import pandas as pd

    from yoto.detection import _build_apriltag_params_simple
    from yoto.live.manager import run_session
    from yoto.live.params import LiveParams

    params = LiveParams(
        _build_apriltag_params_simple(),
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=999,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="unused.pt",
    )
    # No frame number: this is the browser editing while nothing runs.
    params.update({"pad_ratio": 0.9, "max_tag_id": 42, "no_enhance": True})

    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(),
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda a, p, h: _stub_detect_for_manager
    )
    args = cli.build_parser().parse_args(
        ["live", "0", "--max-frames", "2", "--output-dir", str(tmp_path)]
    )
    run_session(
        args,
        SessionSpec(source="0", save_tracking=True, output_dir=str(tmp_path)),
        params=params,
    )

    pkls = [
        p
        for p in tmp_path.rglob("*.pkl*")
        if not p.name.startswith("part")
        and not p.name.endswith(("_yolo.pkl.zst", "_frames.pkl.zst"))
    ]
    assert len(pkls) == 1
    attrs = pd.read_pickle(pkls[0]).attrs
    assert attrs["yoto_pad_ratio"] == 0.9
    assert attrs["yoto_max_tag_id"] == 42
    assert attrs["yoto_no_enhance"] is True


def test_provenance_does_not_leak_into_the_next_session(monkeypatch, tmp_path):
    """A clean second session must not inherit the first session's flag.

    ``changed_midrun``/the change log used to persist on the process-scoped
    ``LiveParams`` forever, so a session that changed nothing would still
    write out the previous session's ``yoto_params_changed_midrun`` and
    ``yoto_param_changes`` — reporting a clean run as non-uniform.
    """
    import pandas as pd

    from yoto.detection import _build_apriltag_params_simple
    from yoto.live.manager import run_session
    from yoto.live.params import LiveParams

    params = LiveParams(
        _build_apriltag_params_simple(),
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=100,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="unused.pt",
    )

    def _detect_and_change(frame):
        if frame.frame_number == 1:
            params.unlock(acknowledged=True)
            params.update({"conf": 0.5}, frame=frame.frame_number)
        return FrameResult(frame.frame_number, frame.timestamp, [], [])

    def _detect_no_change(frame):
        return FrameResult(frame.frame_number, frame.timestamp, [], [])

    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(),
    )

    out1, out2 = tmp_path / "s1", tmp_path / "s2"
    args1 = cli.build_parser().parse_args(
        ["live", "0", "--max-frames", "3", "--output-dir", str(out1)]
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda a, p, h: _detect_and_change
    )
    run_session(
        args1,
        SessionSpec(source="0", save_tracking=True, output_dir=str(out1)),
        params=params,
    )

    args2 = cli.build_parser().parse_args(
        ["live", "0", "--max-frames", "3", "--output-dir", str(out2)]
    )
    monkeypatch.setattr(cli, "_build_live_detect_fn", lambda a, p, h: _detect_no_change)
    run_session(
        args2,
        SessionSpec(source="0", save_tracking=True, output_dir=str(out2)),
        params=params,
    )

    pkls2 = [
        p
        for p in out2.rglob("*.pkl*")
        if not p.name.startswith("part")
        and not p.name.endswith(("_yolo.pkl.zst", "_frames.pkl.zst"))
    ]
    assert len(pkls2) == 1
    attrs2 = pd.read_pickle(pkls2[0]).attrs
    assert "yoto_params_changed_midrun" not in attrs2
    assert not attrs2.get("yoto_param_changes")


def test_lock_from_a_saving_session_is_released_when_it_ends(monkeypatch, tmp_path):
    """The lock must not outlive the saving session that set it.

    ``LiveParams`` is process-scoped, so a lock left set after the session
    ends would make every later session's controls permanently read-only.
    """
    from yoto.detection import _build_apriltag_params_simple
    from yoto.live.manager import run_session
    from yoto.live.params import LiveParams

    params = LiveParams(
        _build_apriltag_params_simple(),
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=100,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="unused.pt",
    )
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(),
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda a, p, h: _stub_detect_for_manager
    )
    out1, out2 = tmp_path / "s1", tmp_path / "s2"
    args1 = cli.build_parser().parse_args(
        ["live", "0", "--max-frames", "2", "--output-dir", str(out1)]
    )
    run_session(
        args1,
        SessionSpec(source="0", save_tracking=True, output_dir=str(out1)),
        params=params,
    )
    assert params.locked is False

    # Run it again, into a fresh output dir, to confirm this holds across
    # repeated saving sessions, not just once.
    args2 = cli.build_parser().parse_args(
        ["live", "0", "--max-frames", "2", "--output-dir", str(out2)]
    )
    run_session(
        args2,
        SessionSpec(source="0", save_tracking=True, output_dir=str(out2)),
        params=params,
    )
    assert params.locked is False


def _stub_detect_for_manager(frame):
    return FrameResult(frame.frame_number, frame.timestamp, [], [])


class _IdleCamera:
    """A Motif client whose camera is recording nothing.

    Start Recording asks the camera what it is writing before it decides
    anything, so a client stub has to answer ``camera/<serial>``; this
    one answers the way an idle camera does.
    """

    def call(self, path, **kw):
        return {"camera_info": {"filename": None}}


def test_restart_with_recording_finalises_the_old_pickle_first(
    manager, tmp_path, monkeypatch
):
    from yoto.live import motif as live_motif

    monkeypatch.setattr(
        live_motif,
        "start_recording",
        lambda api, serial, codec, **kw: str(tmp_path / "rec" / "000000.mp4"),
    )
    (tmp_path / "rec").mkdir()
    manager._api = _IdleCamera()
    manager._serial = "12345"

    manager.start(
        SessionSpec(source="0", save_tracking=True, output_dir=str(tmp_path / "first"))
    )
    try:
        manager.restart_with_recording("highres-hq-fast")
        # The first session's output must be final before the second starts,
        # or two sinks would be writing at once.
        assert any((tmp_path / "first").rglob("*.pkl*"))
        assert manager.status().running is True
        assert str(tmp_path / "rec") in (manager.status().output_pkl or "")
    finally:
        manager.stop()


def test_restart_leaves_the_recording_running_when_the_new_session_fails(
    manager, tmp_path, monkeypatch
):
    from yoto.live import motif as live_motif

    stopped = []
    monkeypatch.setattr(
        live_motif,
        "start_recording",
        lambda api, serial, codec, **kw: str(tmp_path / "rec" / "000000.mp4"),
    )
    monkeypatch.setattr(
        live_motif, "stop_recording", lambda api, serial: stopped.append(serial)
    )
    (tmp_path / "rec").mkdir()
    manager._api = _IdleCamera()
    manager._serial = "12345"

    def boom(args, source, api_key=None):
        raise RuntimeError("source gone")

    monkeypatch.setattr(cli, "_build_live_source_for", boom)

    with pytest.raises(Exception):
        manager.restart_with_recording("highres-hq-fast")

    # Priority: the video survives. The user asked for a recording.
    assert stopped == []
    assert manager.status().recording_without_tracking is True


def test_restart_leaves_the_manager_idle_when_the_recording_fails(manager, monkeypatch):
    from yoto.live import motif as live_motif

    def boom(api, serial, codec, **kw):
        raise RuntimeError("motif said no")

    monkeypatch.setattr(live_motif, "start_recording", boom)
    manager._api = _IdleCamera()
    manager._serial = "12345"

    manager.start(SessionSpec(source="0", save_tracking=False))
    with pytest.raises(Exception, match="motif said no"):
        manager.restart_with_recording("highres-hq-fast")
    # The old session is already stopped and its path belonged to the
    # previous recording, so do not silently restart it.
    assert manager.status().running is False


def test_stop_recording_only_does_not_stop_the_session(manager, monkeypatch):
    from yoto.live import motif as live_motif

    stopped = []
    monkeypatch.setattr(
        live_motif, "stop_recording", lambda api, serial: stopped.append(serial)
    )
    manager._api = object()
    manager._serial = "12345"
    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        manager.stop_recording_only()
        assert stopped == ["12345"]
        # C1's watchdog is what ends the session when the recording goes;
        # this call must not do it directly.
        assert manager.status().running is True
    finally:
        manager.stop()


def test_request_detector_rebuild_is_a_noop_when_idle(manager):
    # No session, no holder to forward to; must not raise.
    manager.request_detector_rebuild()
    assert manager.status().detector_rebuilding is False


def test_detector_state_is_idle_when_no_session_runs(manager):
    # Nothing is rebuilding and nothing has failed, so the forwarder
    # reports the idle state rather than failing.
    assert manager.detector_state() == {
        "rebuilding": False,
        "errors": 0,
        "last_error": None,
    }


#: The fake host every ``motif://`` test below drives.  Nothing in this
#: module ever contacts a real Motif host or camera.
MOTIF_SOURCE = "motif://fakehost/12345"


def _wait_monitoring(manager, timeout=30.0):
    """Wait for the background restore to put the *monitor* view back.

    Waiting on ``running`` alone is satisfied by the saving session that
    is still winding down, which is exactly the state the restore
    replaces — so this waits for a session that is running and writing
    nothing.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = manager.status()
        if status.running and status.output_pkl is None:
            return True
        time.sleep(0.02)
    return False


def _motif_manager(monkeypatch, tmp_path, *, extra_args=(), opened=None):
    """A manager wired to a fake ``motif://`` host.

    ``motifapi`` is replaced in ``sys.modules`` by a client whose
    ``call`` serves the two endpoints the live code uses, so the *real*
    ``start_recording``, ``active_recording_filename`` and recording
    watchdog run against it — the production Motif branch of
    ``run_session`` is exercised, not stubbed out.  Returns the manager,
    the list of recording calls the fake saw, and its camera state.
    """
    import sys
    import types

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir(exist_ok=True)
    state: dict[str, object] = {"filename": None, "n": 0}
    calls: list[tuple] = []

    class _FakeApi:
        def __init__(self, host, key):
            self.host = host

        def call(self, path, **kw):
            serial = path.split("/")[1]
            if path.endswith("/recording/start"):
                calls.append(("start", serial, kw.get("codec")))
                state["filename"] = str(rec_dir / f"{state['n']:06d}.mp4")
                state["n"] = int(state["n"]) + 1
                return {}
            if path.endswith("/recording/stop"):
                calls.append(("stop", serial))
                state["filename"] = None
                return {}
            return {"camera_info": {"filename": state["filename"]}}

    module = types.ModuleType("motifapi")
    module.MotifApi = _FakeApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "motifapi", module)
    monkeypatch.setenv("MOTIF_API_KEY", "fake-key-that-never-leaves-this-test")
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(opened),
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda args, params, holder: _detect
    )
    args = cli.build_parser().parse_args(
        ["live", "0", "--status-every", "5", *extra_args]
    )
    return SessionManager(args), calls, state


def _starts(calls):
    return [c for c in calls if c[0] == "start"]


def test_restart_with_recording_reports_the_recording_as_still_running(
    manager, tmp_path, monkeypatch
):
    """The Ctrl-C notice and the browser indicator both read
    ``status().still_recording``; a recording started from the GUI must
    appear there, or nothing ever tells the operator the camera is still
    rolling after the server exits.
    """
    from yoto.live import motif as live_motif

    (tmp_path / "rec").mkdir()
    filename = str(tmp_path / "rec" / "000000.mp4")
    monkeypatch.setattr(
        live_motif, "start_recording", lambda api, serial, codec, **kw: filename
    )
    manager._api = _IdleCamera()
    manager._serial = "12345"

    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        manager.restart_with_recording("highres-hq-fast")
        assert manager.status().still_recording == filename
    finally:
        manager.stop()


def test_restart_puts_tracking_back_on_the_recorded_camera(monkeypatch, tmp_path):
    """The recording lives on the Motif camera, so tracking must too.

    Sequence: a Motif session, Stop, a webcam session on the launch
    source, Stop, then Start Recording.  Restarting on ``args.source``
    would record camera A and track camera B, and file the two together.
    """
    opened = threading.Event()
    mgr, calls, _ = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    mgr.stop()

    opened.clear()
    mgr.start(SessionSpec(source="0", save_tracking=False))
    assert opened.wait(10.0)
    mgr.stop()

    opened.clear()
    try:
        mgr.restart_with_recording("highres-hq-fast")
        assert opened.wait(10.0)
        assert mgr.status().source == MOTIF_SOURCE
        assert _starts(calls) == [("start", "12345", "highres-hq-fast")]
    finally:
        mgr.stop()


def test_restart_with_recording_starts_the_recording_exactly_once(
    monkeypatch, tmp_path
):
    """Under ``--start-recording True`` the restarted session must adopt
    the recording the GUI just started, not start a second one with the
    CLI's codec.
    """
    opened = threading.Event()
    mgr, calls, _ = _motif_manager(
        monkeypatch,
        tmp_path,
        extra_args=("--start-recording", "True"),
        opened=opened,
    )

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    mgr.stop_recording_only()  # the explicit Stop control
    calls.clear()  # the first session's own start is not what is tested
    opened.clear()

    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        assert _starts(calls) == [("start", "12345", "gui-chosen-codec")]
    finally:
        mgr.stop()


def test_stop_recording_hands_the_camera_back_to_the_monitor_view(
    monkeypatch, tmp_path
):
    """The Stop control ends the saving session and restores watching.

    Exercised through the real Motif branch: the recording is started and
    stopped through the fake host, so the watchdog, the adopt path and
    the monitor restart all run as they do in production.
    """
    opened = threading.Event()
    mgr, calls, _ = _motif_manager(
        monkeypatch,
        tmp_path,
        extra_args=("--start-recording", "True"),
        opened=opened,
    )
    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    try:
        mgr.stop_recording_only()  # the explicit Stop control
        assert _wait_monitoring(mgr), "the monitor view did not come back"
        status = mgr.status()
        assert ("stop", "12345") in calls
        assert status.running is True, "the monitor view did not come back"
        assert status.still_recording is None
        assert status.output_pkl is None, "the monitor session must not write"
        # And it must not have started another recording on the way.
        assert _starts(calls) == [("start", "12345", "highres-hq-fast")], calls
    finally:
        mgr.stop()


def test_the_watchdog_ends_a_session_whose_recording_vanished(monkeypatch, tmp_path):
    """A recording can end without yoto: a duration limit, a full disk,
    somebody pressing stop in the Motif interface.  The session tracking
    it has to end too, or it appends frames with no video into a pickle
    that names a finished recording.  A session built in
    ``--start-recording True`` mode used to get no watchdog at all.
    """
    opened = threading.Event()
    mgr, _, state = _motif_manager(
        monkeypatch,
        tmp_path,
        extra_args=("--start-recording", "True"),
        opened=opened,
    )
    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    try:
        state["filename"] = None  # stopped somewhere else entirely
        assert mgr._done.wait(timeout=10.0), "the watchdog never ended the session"
    finally:
        mgr.stop()


def test_status_reports_the_codec_of_the_running_recording(monkeypatch, tmp_path):
    """A running recording's codec cannot be changed, so asking for a
    different one is refused — the operator has to be able to see which
    codec is rolling, and a reloaded page has nothing else to go on.
    """
    opened = threading.Event()
    mgr, _, _ = _motif_manager(monkeypatch, tmp_path, opened=opened)
    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    assert mgr.status().recording_codec is None  # attached, nothing ours

    opened.clear()
    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        assert mgr.status().recording_codec == "gui-chosen-codec"
    finally:
        mgr.stop()
    mgr.stop_recording_only()
    assert mgr.status().recording_codec is None


class _DeadSource(_StubSource):
    """Opens by failing, the way a camera pulled mid-run does.

    ``run_session`` has already done its Motif handshake by then, so the
    recording is running and reported as ours while the session is dead —
    the "session died by itself" case.
    """

    def open(self):
        if self._opened is not None:
            self._opened.set()
        raise RuntimeError("source gone")


def test_a_session_dying_by_itself_raises_the_no_tracking_alarm(monkeypatch, tmp_path):
    """Nothing but ``restart_with_recording`` used to raise this alarm, so
    the likeliest way to end up recording without tracking — the session
    dying on its own — went unannounced.
    """
    opened = threading.Event()
    mgr, calls, _ = _motif_manager(
        monkeypatch,
        tmp_path,
        extra_args=("--start-recording", "True"),
        opened=opened,
    )
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _DeadSource(opened),
    )

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert mgr._done.wait(timeout=10.0), "the session never ended"
    st = mgr.status()
    assert _starts(calls) == [("start", "12345", "highres-hq-fast")]
    assert st.running is False
    assert st.still_recording is not None
    assert st.recording_without_tracking is True


def test_the_no_tracking_alarm_clears_once_tracking_is_running_again(
    manager, tmp_path, monkeypatch
):
    """The alarm used to latch: a failed restart left it raised, and the
    operator's successful Start then shouted "no tracking" over a session
    that was in fact tracking.
    """
    from yoto.live import motif as live_motif

    (tmp_path / "rec").mkdir()
    monkeypatch.setattr(
        live_motif,
        "start_recording",
        lambda api, serial, codec, **kw: str(tmp_path / "rec" / "000000.mp4"),
    )
    monkeypatch.setattr(live_motif, "stop_recording", lambda api, serial: None)
    manager._api = _IdleCamera()
    manager._serial = "12345"

    def boom(args, source, api_key=None):
        raise RuntimeError("source gone")

    good = cli._build_live_source_for
    monkeypatch.setattr(cli, "_build_live_source_for", boom)
    with pytest.raises(Exception):
        manager.restart_with_recording("highres-hq-fast")
    assert manager.status().recording_without_tracking is True

    # The operator fixes the source and starts tracking again.  The
    # recording is still rolling, so the alarm must fall silent.
    monkeypatch.setattr(cli, "_build_live_source_for", good)
    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        st = manager.status()
        assert st.running is True
        assert st.still_recording is not None
        assert st.recording_without_tracking is False
    finally:
        manager.stop()


def test_two_concurrent_restarts_start_exactly_one_recording(
    manager, tmp_path, monkeypatch
):
    """FastAPI serves sync routes from a threadpool, so two clicks on
    Start Recording are two concurrent calls.  Two Motif starts on one
    camera is at best a duplicate and at worst a rollover the watchdog
    reads as "the recording ended".
    """
    from yoto.live import motif as live_motif

    (tmp_path / "rec").mkdir()
    filename = str(tmp_path / "rec" / "000000.mp4")
    starts: list[str] = []

    def _start(api, serial, codec, **kw):
        starts.append(codec)
        return filename

    class _Camera:
        """Reports the recording as running once it has been started,
        the way Motif would; the second click asks the camera rather
        than trusting this process's ownership flags.
        """

        def call(self, path, **kw):
            return {"camera_info": {"filename": filename if starts else None}}

    monkeypatch.setattr(live_motif, "start_recording", _start)
    manager._api = _Camera()
    manager._serial = "12345"
    manager.start(SessionSpec(source="0", save_tracking=False))

    errors: list[Exception] = []

    def _go():
        try:
            manager.restart_with_recording("highres-hq-fast")
        except Exception as exc:  # pragma: no cover - only on a regression
            errors.append(exc)

    threads = [threading.Thread(target=_go) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)

    try:
        assert starts == ["highres-hq-fast"]
        assert errors == []
        assert manager.status().running is True
        # The loser must not leave the alarm flag stuck on a session that
        # is in fact tracking.
        assert manager.status().recording_without_tracking is False
    finally:
        manager.stop()


def test_restart_does_not_start_a_recording_it_would_have_to_abandon(
    manager, tmp_path, monkeypatch
):
    """A worker that did not wind down is still appending to the
    *pre*-recording pickle, and ``start()`` would raise anyway — so the
    recording must not be started at all.
    """
    from yoto.exceptions import LiveSessionError
    from yoto.live import motif as live_motif

    starts: list[str] = []
    monkeypatch.setattr(
        live_motif,
        "start_recording",
        lambda api, serial, codec, **kw: starts.append(codec),
    )
    manager._api = _IdleCamera()
    manager._serial = "12345"
    real_stop = manager.stop
    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        monkeypatch.setattr(manager, "stop", lambda *a, **kw: False)
        with pytest.raises(LiveSessionError, match="did not stop in time"):
            manager.restart_with_recording("highres-hq-fast")
        assert starts == []
    finally:
        real_stop()


def test_stop_recording_only_never_pairs_one_cameras_client_with_another(
    manager, monkeypatch
):
    """A camera switch landing mid-call must not stop the wrong camera.

    ``_on_motif`` assigns ``_api`` and then ``_serial``; a reader that
    does not snapshot both under the lock can see the new client paired
    with the previous camera's serial and stop a recording nobody asked
    to stop.  Here the switch is held half-applied under the lock while
    the stop runs, so the bad interleaving is forced, not raced.
    """
    from yoto.live import motif as live_motif

    class _Api:
        def __init__(self, serial):
            self.serial = serial

    mismatched: list[tuple[str, str]] = []
    called = threading.Event()

    def _stop(api, serial):
        if api.serial != serial:
            mismatched.append((api.serial, serial))
        called.set()

    monkeypatch.setattr(live_motif, "stop_recording", _stop)
    manager._api = _Api("11111")
    manager._serial = "11111"

    half_applied = threading.Event()

    def _switch():
        with manager._lock:
            manager._api = _Api("22222")
            half_applied.set()
            # A reader that takes the lock cannot observe this state; one
            # that does not has already issued the stop by now.
            called.wait(timeout=0.5)
            manager._serial = "22222"

    switcher = threading.Thread(target=_switch)
    switcher.start()
    assert half_applied.wait(10.0)
    manager.stop_recording_only()
    switcher.join(timeout=10.0)

    assert called.is_set()
    assert mismatched == []


def test_a_motif_session_files_its_pickle_with_the_recording_it_started(
    monkeypatch, tmp_path
):
    """End-to-end through the production Motif branch: start a recording,
    track it, and leave it running when the session ends.
    """
    opened = threading.Event()
    mgr, calls, _ = _motif_manager(
        monkeypatch,
        tmp_path,
        extra_args=("--start-recording", "True"),
        opened=opened,
    )
    filename = str(tmp_path / "rec" / "000000.mp4")

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=True))
    try:
        assert opened.wait(10.0)
        assert _starts(calls) == [("start", "12345", mgr._args.recording_codec)]
        assert mgr.status().still_recording == filename
    finally:
        mgr.stop()

    # A session ending never stops a recording, and says so afterwards.
    assert ("stop", "12345") not in calls
    assert mgr.status().still_recording == filename
    pkls = [
        p
        for p in (tmp_path / "rec").rglob("*.pkl*")
        if not p.name.startswith("part")
        and not p.name.endswith(("_yolo.pkl.zst", "_frames.pkl.zst"))
    ]
    assert len(pkls) == 1
    assert pkls[0].name.startswith("000000")


def test_detector_rebuilding_is_reported_while_a_real_rebuild_runs(
    monkeypatch, tmp_path
):
    """The rebuild indicator has no data source but this flag, and the
    rebuild request has to reach the *running session's* detector.
    """
    from yoto.live import detector as live_detector

    builds: list[str] = []
    building = threading.Event()
    release = threading.Event()

    def _build(apriltag_params, family):
        builds.append(family)
        if len(builds) > 1:  # the first build is the session's own
            building.set()
            release.wait(timeout=10.0)
        return object()

    opened = threading.Event()
    monkeypatch.setattr(live_detector, "_default_build", _build)
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(opened),
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda args, params, holder: _detect
    )
    args = cli.build_parser().parse_args(["live", "0", "--save-tracking", "False"])
    mgr = SessionManager(args)

    mgr.start(SessionSpec(source="0", save_tracking=False))
    try:
        # open() happens after the session has handed its detector to the
        # manager, so the rebuild request cannot land on an empty slot.
        assert opened.wait(10.0)
        assert mgr.status().detector_rebuilding is False
        mgr.request_detector_rebuild()
        assert building.wait(10.0), "the request never reached the session's detector"
        assert mgr.status().detector_rebuilding is True
    finally:
        release.set()
        mgr.stop()


def test_detector_state_reports_a_failed_rebuild(monkeypatch, tmp_path):
    """A rebuild the AprilTag library rejects keeps the old decoder.

    The stored parameter, the change log and the pickle all carry the new
    value, so the failure has to be readable from the manager or the
    operator never learns the value on screen is not the value in use.
    """
    from yoto.live import detector as live_detector

    builds: list[str] = []

    def _build(apriltag_params, family):
        builds.append(family)
        if len(builds) > 1:  # the first build is the session's own
            raise ValueError("apriltag rejected these parameters")
        return object()

    opened = threading.Event()
    monkeypatch.setattr(live_detector, "_default_build", _build)
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(opened),
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda args, params, holder: _detect
    )
    args = cli.build_parser().parse_args(["live", "0", "--save-tracking", "False"])
    mgr = SessionManager(args)

    mgr.start(SessionSpec(source="0", save_tracking=False))
    try:
        assert opened.wait(10.0)
        mgr.params.update({"decimate": 2.0})
        mgr.request_detector_rebuild()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            state = mgr.detector_state()
            if state["errors"]:
                break
            time.sleep(0.01)
        state = mgr.detector_state()
        assert state["errors"] == 1, "the failed rebuild never surfaced"
        assert "apriltag rejected" in state["last_error"]
        assert state["rebuilding"] is False
        # The reported value is the one the detector refused: that
        # divergence is exactly what the state is for.
        assert mgr.params.snapshot().apriltag_params["decimate"] == 2.0
    finally:
        mgr.stop()


def test_a_later_attach_session_still_reports_our_recording(monkeypatch, tmp_path):
    """Start Recording → session Stop → Start again on the same camera.

    The second session only *attaches*, so Motif reports it as a
    recording it did not start — but the camera is rolling because this
    process started it, and the Ctrl-C notice and the browser indicator
    both read ``status().still_recording``.  Forgetting it there is the
    one failure mode that leaves a recording running with nobody told.
    """
    opened = threading.Event()
    mgr, calls, _ = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    mgr.restart_with_recording("gui-chosen-codec")
    assert opened.wait(10.0)
    filename = mgr.status().still_recording
    assert filename is not None

    mgr.stop()  # the browser's session Stop: tracking only
    opened.clear()
    try:
        mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
        assert opened.wait(10.0)
        assert mgr.status().still_recording == filename
        assert _starts(calls) == [("start", "12345", "gui-chosen-codec")]
    finally:
        mgr.stop()


def test_a_second_start_recording_click_starts_nothing(monkeypatch, tmp_path):
    """A recording of ours with tracking on it: a true double-click.

    There is nothing to start, so the second call is a no-op and the
    session keeps running on the same recording.
    """
    opened = threading.Event()
    mgr, calls, _ = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        filename = mgr.status().still_recording
        started_utc = mgr.status().started_utc
        opened.clear()
        mgr.restart_with_recording("gui-chosen-codec")
        assert _starts(calls) == [("start", "12345", "gui-chosen-codec")]
        assert mgr.status().still_recording == filename
        assert mgr.status().running is True
        # Nothing was restarted: the session that is already tracking the
        # recording kept running, rather than being torn down and rebuilt
        # (which would gap the tracking data for no reason).
        assert mgr.status().started_utc == started_utc
        assert opened.is_set() is False
    finally:
        mgr.stop()


def test_start_recording_adopts_a_running_recording_with_no_tracking(
    monkeypatch, tmp_path
):
    """Start Recording → session Stop → Start Recording again.

    No session is tracking, but the camera is still rolling because we
    started it.  A second Motif start would leave the first recording
    running with nothing tracking it and nothing reporting it, so the
    running recording is adopted instead.
    """
    opened = threading.Event()
    mgr, calls, _ = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    mgr.restart_with_recording("gui-chosen-codec")
    assert opened.wait(10.0)
    filename = mgr.status().still_recording
    assert filename is not None
    mgr.stop()  # the browser's session Stop: tracking only
    calls.clear()  # only what happens from here on is under test
    opened.clear()

    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        assert _starts(calls) == []
        assert mgr.status().running is True
        assert mgr.status().still_recording == filename
        assert mgr.status().output_pkl is not None
        assert mgr.status().output_pkl.startswith(str(tmp_path / "rec"))
    finally:
        mgr.stop()


def test_start_recording_with_a_different_codec_is_refused(monkeypatch, tmp_path):
    """A running recording's codec cannot be changed in place, and only
    the Stop Recording control may stop one — so the request is refused,
    by name, rather than silently recorded with the old codec.
    """
    from yoto.exceptions import LiveSessionError

    opened = threading.Event()
    mgr, calls, _ = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    mgr.restart_with_recording("first-codec")
    assert opened.wait(10.0)
    filename = mgr.status().still_recording
    mgr.stop()
    calls.clear()

    try:
        with pytest.raises(LiveSessionError, match="Stop Recording"):
            mgr.restart_with_recording("second-codec")
        assert _starts(calls) == []
        assert mgr.status().still_recording == filename
    finally:
        mgr.stop()


def test_start_recording_starts_a_new_one_when_ours_already_ended(
    monkeypatch, tmp_path
):
    """A recording of ours that ended by itself must not be adopted.

    A recording ends by routes this process never sees (a Motif duration
    limit, a full disk, someone pressing stop in the Motif web UI), and
    nothing clears the ownership flags then.  Deciding from those flags
    adopts a finished file: no recording, no tracking, no error, and
    ``still_recording`` pinned to the dead filename forever.  The camera
    is asked instead.
    """
    opened = threading.Event()
    mgr, calls, state = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    mgr.restart_with_recording("gui-chosen-codec")
    assert opened.wait(10.0)
    finished = mgr.status().still_recording
    assert finished is not None

    # The recording ends without the Stop control ever being used.
    state["filename"] = None
    assert mgr._done.wait(30.0), "the watchdog never ended the session"
    calls.clear()  # only what the next click does is under test
    opened.clear()

    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        # A real, new recording — not the finished one adopted again.
        assert _starts(calls) == [("start", "12345", "gui-chosen-codec")]
        assert mgr.status().running is True
        assert mgr.status().still_recording == state["filename"]
        assert mgr.status().still_recording != finished
    finally:
        mgr.stop()


def test_a_different_codec_is_allowed_once_our_recording_has_ended(
    monkeypatch, tmp_path
):
    """The codec refusal exists only to protect a *running* recording.

    Once ours has ended by itself, refusing the new codec would leave the
    operator with no way to record at all except a Stop control that
    stops nothing.
    """
    opened = threading.Event()
    mgr, calls, state = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    mgr.restart_with_recording("first-codec")
    assert opened.wait(10.0)
    assert mgr.status().still_recording is not None

    state["filename"] = None
    assert mgr._done.wait(30.0), "the watchdog never ended the session"
    calls.clear()
    opened.clear()

    try:
        mgr.restart_with_recording("second-codec")
        assert opened.wait(10.0)
        assert _starts(calls) == [("start", "12345", "second-codec")]
        assert mgr.status().running is True
        assert mgr.status().still_recording == state["filename"]
    finally:
        mgr.stop()


def test_start_recording_adopts_a_recording_that_is_not_ours(monkeypatch, tmp_path):
    """The camera is already recording something this process only
    attached to (started from the Motif web UI, say).  Starting a second
    recording on that camera would leave the first one running with
    nothing tracking it and nothing reporting it, so it is adopted.
    """
    opened = threading.Event()
    mgr, calls, state = _motif_manager(monkeypatch, tmp_path, opened=opened)
    external = str(tmp_path / "rec" / "started-elsewhere.mp4")
    state["filename"] = external

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    calls.clear()
    opened.clear()

    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        assert _starts(calls) == []
        assert mgr.status().running is True
        assert mgr.status().still_recording == external
        assert state["filename"] == external
    finally:
        mgr.stop()


def test_start_recording_adopts_a_recording_this_process_never_saw(
    monkeypatch, tmp_path
):
    """The camera was idle when this process attached, so no ownership
    field ever named a recording; then one was started from the Motif web
    UI.  Deciding from those fields would start a second recording on a
    camera already rolling and orphan one of them, so the camera is asked
    first and what it is writing is adopted.
    """
    opened = threading.Event()
    mgr, calls, state = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    assert mgr.status().still_recording is None  # nothing believed to be ours
    calls.clear()
    opened.clear()

    # Started from the Motif web UI, behind this process's back.
    external = str(tmp_path / "rec" / "started-in-the-web-ui.mp4")
    state["filename"] = external

    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        assert _starts(calls) == []  # no second recording
        assert mgr.status().running is True
        assert mgr.status().still_recording == external
        assert state["filename"] == external
    finally:
        mgr.stop()


def test_start_recording_on_an_idle_camera_starts_exactly_one_recording(
    monkeypatch, tmp_path
):
    """The cold start: nothing believed to be ours and nothing running on
    the camera.  Asking the camera first must not get in the way of the
    ordinary Start Recording press.
    """
    opened = threading.Event()
    mgr, calls, state = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    assert mgr.status().still_recording is None
    assert state["filename"] is None
    calls.clear()
    opened.clear()

    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        assert _starts(calls) == [("start", "12345", "gui-chosen-codec")]
        assert mgr.status().running is True
        assert mgr.status().still_recording == state["filename"]
    finally:
        mgr.stop()


def test_a_failed_probe_with_nothing_believed_starts_and_stops_nothing(
    monkeypatch, tmp_path
):
    """With nothing believed to be ours the camera could still be
    recording, so a probe that fails leaves the state unknown: starting
    would risk a second recording, and a stop is never this control's to
    make.  The error surfaces instead.
    """
    from yoto.live import motif as live_motif

    opened = threading.Event()
    mgr, calls, _ = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    assert mgr.status().still_recording is None
    started_utc = mgr.status().started_utc
    calls.clear()
    opened.clear()

    def _unreachable(api, serial):
        raise RuntimeError("motif host unreachable")

    monkeypatch.setattr(live_motif, "active_recording_filename", _unreachable)
    try:
        with pytest.raises(RuntimeError, match="unreachable"):
            mgr.restart_with_recording("gui-chosen-codec")
        assert calls == []  # nothing started, and nothing stopped
        assert mgr.status().still_recording is None
        assert mgr.status().running is True
        assert mgr.status().started_utc == started_utc
        assert opened.is_set() is False
    finally:
        mgr.stop()


def test_a_failed_recording_state_probe_starts_and_stops_nothing(monkeypatch, tmp_path):
    """Acting on an unknown camera state is worse than refusing: a second
    recording would orphan the first, and a stop is never this control's
    to make.  So the error surfaces and everything is left as it was.
    """
    from yoto.live import motif as live_motif

    opened = threading.Event()
    mgr, calls, _ = _motif_manager(monkeypatch, tmp_path, opened=opened)

    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    mgr.restart_with_recording("gui-chosen-codec")
    assert opened.wait(10.0)
    filename = mgr.status().still_recording
    assert filename is not None
    started_utc = mgr.status().started_utc
    calls.clear()
    opened.clear()

    def _unreachable(api, serial):
        raise RuntimeError("motif host unreachable")

    monkeypatch.setattr(live_motif, "active_recording_filename", _unreachable)
    try:
        with pytest.raises(RuntimeError, match="unreachable"):
            mgr.restart_with_recording("gui-chosen-codec")
        assert calls == []  # nothing started, and nothing stopped
        assert mgr.status().still_recording == filename
        assert mgr.status().running is True
        assert mgr.status().started_utc == started_utc
        assert opened.is_set() is False
    finally:
        mgr.stop()


def test_stop_recording_reports_busy_instead_of_queueing_behind_a_restart(
    manager, tmp_path, monkeypatch
):
    """Stop Recording is the only sanctioned way to stop a recording, so
    it must never hang: a restart holds the recording control across
    Motif network calls and a session restart, and queueing behind that
    can take tens of seconds — or forever, if the Motif call hangs.  The
    busy refusal is retryable; a wedged control is not.
    """
    from yoto.live import motif as live_motif

    (tmp_path / "rec").mkdir()
    in_start = threading.Event()
    release = threading.Event()

    def _start(api, serial, codec, **kw):
        in_start.set()
        assert release.wait(30.0)
        return str(tmp_path / "rec" / "000000.mp4")

    stops: list[str] = []
    monkeypatch.setattr(live_motif, "start_recording", _start)
    monkeypatch.setattr(
        live_motif, "stop_recording", lambda api, serial, **kw: stops.append(serial)
    )
    manager._api = _IdleCamera()
    manager._serial = "12345"

    restart = threading.Thread(
        target=lambda: manager.restart_with_recording("gui-chosen-codec")
    )
    restart.start()
    assert in_start.wait(10.0), "the restart never reached the Motif start"
    # Driven from a thread so an unresponsive control fails the test
    # instead of hanging it.
    outcome: list[BaseException | None] = []

    def _stop_control() -> None:
        try:
            manager.stop_recording_only()
            outcome.append(None)
        except BaseException as exc:  # noqa: B036 - recorded, then asserted on
            outcome.append(exc)

    stop_control = threading.Thread(target=_stop_control)
    stop_control.start()
    try:
        stop_control.join(10.0)
        assert (
            not stop_control.is_alive()
        ), "Stop Recording queued behind the restart instead of reporting busy"
        assert isinstance(outcome[0], RuntimeError)
        assert "busy" in str(outcome[0])
        # Refused, not half-applied: nothing was stopped.
        assert stops == []
    finally:
        release.set()
        stop_control.join(timeout=30.0)
        restart.join(timeout=30.0)
        manager.stop()

    # And once the restart is done the control works again.
    manager.stop_recording_only()
    assert stops == ["12345"]


def test_the_recording_clock_runs_from_when_the_recording_started(
    manager, tmp_path, monkeypatch
):
    """The page shows "recording for hh:mm:ss" from this.

    Timed from the recording, not from the session watching it, so a
    tracking restart does not rewind a clock the operator is using to
    decide when an experiment has run long enough.
    """
    from yoto.live import motif as live_motif

    (tmp_path / "rec").mkdir()
    filename = str(tmp_path / "rec" / "000000.mp4")
    monkeypatch.setattr(
        live_motif, "start_recording", lambda api, serial, codec, **kw: filename
    )
    manager._api = _IdleCamera()
    manager._serial = "12345"

    assert manager.status().recording_elapsed is None, "idle must report no clock"

    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        manager.restart_with_recording("highres-hq-fast")
        first = manager.status().recording_elapsed
        assert first is not None and first >= 0.0

        # Backdate the start and confirm the clock follows it rather than
        # being recomputed from anything session-shaped.
        with manager._lock:
            manager._recording_since -= 90.0
        assert 90.0 <= manager.status().recording_elapsed < 95.0
    finally:
        manager.stop()

    # A session ending does not stop a recording, so the clock keeps
    # running with it.
    assert manager.status().recording_elapsed is not None


def test_stopping_the_recording_stops_its_clock(manager, tmp_path, monkeypatch):
    from yoto.live import motif as live_motif

    (tmp_path / "rec").mkdir()
    filename = str(tmp_path / "rec" / "000000.mp4")
    monkeypatch.setattr(
        live_motif, "start_recording", lambda api, serial, codec, **kw: filename
    )
    monkeypatch.setattr(live_motif, "stop_recording", lambda api, serial: None)
    manager._api = _IdleCamera()
    manager._serial = "12345"

    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        manager.restart_with_recording("highres-hq-fast")
        assert manager.status().recording_elapsed is not None
        manager.stop_recording_only()
        assert manager.status().recording_elapsed is None
        assert manager.status().still_recording is None
    finally:
        manager.stop()


def test_stopping_the_recording_leaves_the_camera_being_watched(
    manager, tmp_path, monkeypatch
):
    """Stop Recording stops the video, not the operator's view.

    The pickle belongs to the video that ended, so that session has to
    finalise — but the camera is still there and the person is still
    standing at it, so tracking comes back in monitor mode rather than
    leaving a frozen frame and a dead page.
    """
    from yoto.live import motif as live_motif

    (tmp_path / "rec").mkdir()
    filename = str(tmp_path / "rec" / "000000.mp4")
    stopped: list[str] = []
    monkeypatch.setattr(
        live_motif, "start_recording", lambda api, serial, codec, **kw: filename
    )
    monkeypatch.setattr(
        live_motif, "stop_recording", lambda api, serial: stopped.append(serial)
    )
    manager._api = _IdleCamera()
    manager._serial = "12345"

    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        manager.restart_with_recording("highres-hq-fast")
        assert manager.status().still_recording == filename

        manager.stop_recording_only()
        assert stopped == ["12345"], "the recording was not stopped"
        assert _wait_monitoring(manager), "the monitor view did not come back"
        status = manager.status()
        assert status.still_recording is None
        assert status.output_pkl is None, "the monitor session must not write"
        assert status.source == "0"
    finally:
        manager.stop()


def test_stopping_a_recording_with_no_session_starts_nothing(
    manager, tmp_path, monkeypatch
):
    # Nothing was being watched, so there is nothing to put back.
    from yoto.live import motif as live_motif

    stopped: list[str] = []
    monkeypatch.setattr(
        live_motif, "stop_recording", lambda api, serial: stopped.append(serial)
    )
    manager._api = _IdleCamera()
    manager._serial = "12345"

    manager.stop_recording_only()
    assert stopped == ["12345"]
    assert manager.status().running is False


def test_a_slow_session_does_not_make_stop_recording_fail(
    manager, tmp_path, monkeypatch
):
    """Stopping the recording succeeded; the request must say so.

    The view is put back on a background thread precisely because
    waiting for the old session to finalise can outlast a request — a
    long run's final concat, or a Motif stream stalling for a read
    timeout when its recording ends.  Reporting an error for work that
    succeeded also left the operator pressing Start against a session
    still winding down.
    """
    from yoto.live import manager as mgr_mod
    from yoto.live import motif as live_motif

    (tmp_path / "rec").mkdir()
    filename = str(tmp_path / "rec" / "000000.mp4")
    monkeypatch.setattr(
        live_motif, "start_recording", lambda api, serial, codec, **kw: filename
    )
    stopped: list[str] = []
    monkeypatch.setattr(
        live_motif, "stop_recording", lambda api, serial: stopped.append(serial)
    )
    manager._api = _IdleCamera()
    manager._serial = "12345"
    manager.start(SessionSpec(source="0", save_tracking=False))
    try:
        manager.restart_with_recording("highres-hq-fast")

        # The worker will not wind down inside the restore's budget.
        monkeypatch.setattr(mgr_mod, "VIEW_RESTORE_TIMEOUT", 0.05)
        original_stop = manager.stop
        monkeypatch.setattr(manager, "stop", lambda timeout=10.0: False)

        manager.stop_recording_only()  # must not raise
        assert stopped == ["12345"], "the recording was not stopped"
        assert manager.status().still_recording is None

        monkeypatch.setattr(manager, "stop", original_stop)
    finally:
        manager.stop()


def _run_with_patched_session(replacement, *, save_tracking):
    """Run ``run_session`` against a fake ``run_live_session``.

    Everything that would touch a camera, a GPU or Motif is stubbed, so
    this exercises only how the sinks are assembled.  The brief's stub
    ``argparse.Namespace`` under-specifies what ``run_session`` actually
    needs: it also calls ``_cli._build_live_params(args)`` (which reads
    ``conf``/``iou``/``pad_ratio``/``no_enhance``/... off ``args``) and
    constructs a real ``DetectorHolder``.  Parsing a real ``live``
    command line gets every one of those fields its normal default in
    one call, so nothing here has to guess at a field list by hand; the
    two flags the tests care about (``yoloweights``, ``max_frames``) are
    overridden explicitly.
    """
    from unittest import mock

    from yoto import cli
    from yoto.live.manager import SessionSpec, run_session

    args = cli.build_parser().parse_args(
        ["live", "0", "--save-tracking", str(save_tracking)]
    )
    args.yoloweights = "/tmp/w.pt"
    args.max_frames = 1

    spec = SessionSpec(source="0", output_dir=None, save_tracking=save_tracking)

    with (
        mock.patch("yoto.live.manager.run_live_session", replacement),
        mock.patch("yoto.cli._build_live_source_for") as source,
        mock.patch("yoto.cli._build_live_detect_fn") as detect,
        mock.patch("yoto.live.detector.DetectorHolder.close"),
    ):
        source.return_value = mock.MagicMock(describe="test://cam")
        detect.return_value = lambda frame: None
        return run_session(args, spec)


def test_the_estimator_is_the_first_sink_so_the_view_sees_its_answer():
    # run_live_session dispatches sinks in list order, and the view reads
    # the estimator's answer for the frame it is drawing.
    from yoto.live.track import TrackEstimator

    seen: dict[str, object] = {}

    def _capture(source, detect_fn, sinks, **kwargs):
        seen["sinks"] = list(sinks)
        from yoto.live.session import LiveStats

        return LiveStats(0, 0, 0, 0, 0.0, set())

    _run_with_patched_session(_capture, save_tracking=False)

    sinks = seen["sinks"]
    # Wrapped by the tracking-area filter, which hands it the rows inside.
    from yoto.live.sinks import AreaFilter

    assert isinstance(sinks[0], AreaFilter)
    assert isinstance(sinks[0]._inner, TrackEstimator)


def test_the_estimator_runs_even_with_save_tracking_false():
    # The loop still needs positions when nothing is being written: that
    # is how the loop gets tested without a recording.
    from yoto.live.track import TrackEstimator

    seen: dict[str, object] = {}

    def _capture(source, detect_fn, sinks, **kwargs):
        seen["sinks"] = list(sinks)
        from yoto.live.session import LiveStats

        return LiveStats(0, 0, 0, 0, 0.0, set())

    _run_with_patched_session(_capture, save_tracking=False)

    assert any(
        isinstance(getattr(s, "_inner", s), TrackEstimator) for s in seen["sinks"]
    )
    from yoto.live.sinks import PickleSink

    assert not any(isinstance(s, PickleSink) for s in seen["sinks"])


def test_the_estimator_reads_the_live_knobs_not_a_frozen_copy():
    from yoto.live.params import LiveParams
    from yoto.live.track import TrackEstimator

    params = LiveParams(
        {},
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=237,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="/tmp/w.pt",
    )
    est = TrackEstimator(params.track_config)
    assert est._config().horizon_s == 0.5

    params.update({"track_horizon_s": 2.0})
    assert est._config().horizon_s == 2.0


def test_the_provenance_block_carries_the_estimator_settings():
    # With the frames table, these are what make a prediction the loop
    # acted on reproducible offline.
    import argparse

    from yoto.cli import _live_attrs
    from yoto.live.params import LiveParams

    params = LiveParams(
        {},
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=237,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="/tmp/w.pt",
    )
    params.update({"track_horizon_s": 1.5, "track_fill": False})
    args = argparse.Namespace(
        apriltag_preset=None,
        tag_family="tag36ARTag",
        yoloweights="/tmp/w.pt",
    )

    attrs = _live_attrs(args, "40285542", "/data/run.mp4", params)
    assert attrs["yoto_track_horizon_s"] == 1.5
    assert attrs["yoto_track_fill"] is False
    assert attrs["yoto_track_max_speed"] == 500.0
    assert attrs["yoto_track_fill_mode"] == "motion"
    assert attrs["yoto_nb_tags"] is None
    assert attrs["yoto_tag_classifier"] is None
    assert attrs["yoto_clf_reads"] is True and attrs["yoto_clf_veto"] is True


class _FakeSender:
    def __init__(self):
        self.sent = []

    def start(self):
        pass

    def reload_token(self):
        pass

    def send(self, channel, text):
        self.sent.append((channel, text))
        return True

    def status(self):
        return {"state": "ok", "pending": 0}

    def close(self, timeout=0.0):
        pass


def _tag_row(tag_id, cx, cy, half=10.0):
    from yoto.constants import COL_CENTER_X, COL_CENTER_Y, CORNER_COLS

    corners = [cx - half, cy + half, cx + half, cy + half]
    corners += [cx + half, cy - half, cx - half, cy - half]
    row = {"tag_id": tag_id, COL_CENTER_X: cx, COL_CENTER_Y: cy}
    row.update(dict(zip(CORNER_COLS, corners)))
    return row


def _alert_session(monkeypatch, tmp_path, *, save):
    from yoto.live.alert import AlertController
    from yoto.live.manager import run_session

    seen = {}

    def _detect_tag(frame):
        return FrameResult(
            frame.frame_number, frame.timestamp, [_tag_row(7, 4.0, 4.0)], []
        )

    real = __import__("yoto.live.manager", fromlist=["x"])
    original = real.run_live_session

    def _spy(source, detect_fn, sinks, **kw):
        seen["sinks"] = list(sinks)
        return original(source, detect_fn, sinks, **kw)

    monkeypatch.setattr(real, "run_live_session", _spy)
    monkeypatch.setattr(
        cli,
        "_build_live_source_for",
        lambda args, source, api_key=None: _StubSource(),
    )
    monkeypatch.setattr(cli, "_build_live_detect_fn", lambda a, p, h: _detect_tag)
    sender = _FakeSender()
    alert = AlertController(str(tmp_path / "token"), sender=sender)
    alert.update({"enabled": True, "dwell_s": 0.5, "channel": "#t"})
    alert.set_zone({"shape": "rect", "points": [[0, 0], [8, 8]]})
    args = cli.build_parser().parse_args(
        ["live", "0", "--max-frames", "4", "--output-dir", str(tmp_path)]
    )
    run_session(
        args,
        SessionSpec(source="0", save_tracking=save, output_dir=str(tmp_path)),
        alert=alert,
    )
    return seen["sinks"], sender, alert


def test_the_alert_sink_runs_right_after_the_estimator(monkeypatch, tmp_path):
    from yoto.live.alert import AlertSink
    from yoto.live.track import TrackEstimator

    sinks, sender, _ = _alert_session(monkeypatch, tmp_path, save=False)
    assert isinstance(getattr(sinks[0], "_inner", None), TrackEstimator)
    assert isinstance(sinks[1], AlertSink)
    assert len(sender.sent) == 1
    channel, text = sender.sent[0]
    assert channel == "#t" and "Tag 7" in text


def test_a_saving_session_writes_the_alert_csv_beside_the_pickle(monkeypatch, tmp_path):
    _alert_session(monkeypatch, tmp_path, save=True)
    csvs = list(tmp_path.rglob("*_alerts.csv"))
    assert len(csvs) == 1
    pkl_dir = {p.parent for p in tmp_path.rglob("*.pkl*")}
    assert csvs[0].parent in pkl_dir
    assert "fire" in csvs[0].read_text()


def test_a_hub_camera_previews_until_a_recording_gives_it_a_place_to_save(
    monkeypatch,
):
    # Connected from the hub with no recording and no --output-dir: the
    # session must show the camera (monitor only) instead of dying with
    # "Nowhere to write tracking data".  Record restarts it onto the file.
    seen: list[str | None] = []
    session_manager = _bounded_manager(monkeypatch, max_frames=1)
    session_manager.on_output = seen.append
    session_manager.start(
        SessionSpec(source="0", save_tracking=True, preview_when_idle=True)
    )
    session_manager.stop()
    assert seen == [None]
    assert session_manager.status().last_error is None


def test_a_recording_motif_ends_by_itself_is_reported_as_ended(monkeypatch, tmp_path):
    """A recording can end without the Stop control: a Motif duration
    limit, a full disk, the Motif web UI.  The page (and the hub) read
    ``status().still_recording``, so it has to follow the camera, not
    this process's memory of having started it -- otherwise the hub keeps
    showing "recording" and a Stop button after Motif has finished.  The
    camera then goes back to the monitor view, as after Stop.
    """
    from yoto.live import manager as live_manager

    monkeypatch.setattr(live_manager, "RECORDING_WATCH_INTERVAL", 0.1)
    opened = threading.Event()
    mgr, calls, state = _motif_manager(monkeypatch, tmp_path, opened=opened)
    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        assert mgr.status().still_recording is not None

        state["filename"] = None  # Motif's duration limit ends it
        deadline = time.monotonic() + 10.0
        while mgr.status().still_recording is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert mgr.status().still_recording is None, "still reported as recording"
        assert _wait_monitoring(mgr), "the monitor view did not come back"
        assert [c for c in calls if c[0] == "stop"] == [], "yoto must not stop it"
    finally:
        mgr.stop()


def test_an_unreachable_camera_is_still_reported_as_recording(monkeypatch, tmp_path):
    """Not knowing is not the same as ended: while Motif does not answer,
    the recording stays reported (the hub then refuses a plain disconnect
    and Ctrl-C leaves it running)."""
    from yoto.live import manager as live_manager
    from yoto.live import motif as live_motif

    monkeypatch.setattr(live_manager, "RECORDING_WATCH_INTERVAL", 0.1)
    opened = threading.Event()
    mgr, _, state = _motif_manager(monkeypatch, tmp_path, opened=opened)
    mgr.start(SessionSpec(source=MOTIF_SOURCE, save_tracking=False))
    assert opened.wait(10.0)
    opened.clear()
    try:
        mgr.restart_with_recording("gui-chosen-codec")
        assert opened.wait(10.0)
        filename = mgr.status().still_recording

        def _unreachable(api, serial):
            raise OSError("motif host unreachable")

        monkeypatch.setattr(live_motif, "active_recording_filename", _unreachable)
        time.sleep(1.0)
        assert mgr.status().still_recording == filename
    finally:
        mgr.stop()
