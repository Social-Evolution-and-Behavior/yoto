"""CLI tests for ``yoto live`` and the shared detection-flag refactor."""

from __future__ import annotations

import pytest

from yoto import cli


class _StubSrc:
    def open(self):
        pass

    def read(self):
        import time

        import numpy as np

        from yoto.live.sources import LiveFrame

        time.sleep(0.002)
        return LiveFrame(np.zeros((8, 8, 3), np.uint8), 0, 0.0)

    def close(self):
        pass

    @property
    def describe(self):
        return "stub"


def _stub_detect(frame):
    from yoto.live.sinks import FrameResult

    return FrameResult(frame.frame_number, frame.timestamp, [], [])


def _detect_defaults():
    parser = cli.build_parser()
    return vars(parser.parse_args(["detect", "/tmp/x.mp4"]))


#: Snapshot of ``yoto detect``'s parsed defaults before the refactor.
#: Extracting shared flags must not change a single one of them.
EXPECTED_DETECT_DEFAULTS = {
    "allowed_ids": None,
    "apriltag_preset": None,
    "batch_size": 2,
    "command": "detect",
    "conf": 0.1,
    "dataname": "_apriltagDetect14",
    "debug": False,
    "iou": 0.4,
    "max_tag_id": None,
    "max_tag_offset_ratio": 0.6,
    # 0 means "derive from decimate": a crop below 4 x decimate crashes
    # the AprilTag C library outright, so that floor always applies and
    # this knob only raises it.
    "min_crop_px": 0,
    "no_apriltag": False,
    "no_enhance": False,
    "no_yolo": False,
    "output_dir": None,
    "pad_ratio": 0.34,
    "parallel": None,
    "save_quads": False,
    "save_yolo": True,
    "silence_ids": None,
    "tag_classifier": None,
    "tag_classifier_tta": None,
    "tag_family": "tag36ARTag",
    "tag_offset_filter": True,
    "use_nvdec": True,
    "video": "/tmp/x.mp4",
    "video_nb": None,
}


def test_detect_defaults_are_unchanged_by_the_refactor():
    got = _detect_defaults()
    got.pop("func", None)
    got.pop("yoloweights", None)  # absolute path, machine dependent
    assert got == EXPECTED_DETECT_DEFAULTS


def test_live_parser_accepts_a_source_and_live_flags():
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "live",
            "motif://os-motif05/40284280",
            "--start-recording",
            "True",
            "--save-tracking",
            "False",
            "--flush-interval",
            "5",
            "--max-frames",
            "10",
        ]
    )
    assert args.source == "motif://os-motif05/40284280"
    assert args.start_recording is True
    assert args.save_tracking is False
    assert args.flush_interval == 5.0
    assert args.max_frames == 10


def test_live_defaults():
    args = cli.build_parser().parse_args(["live", "0"])
    assert args.save_tracking is True
    assert args.start_recording is False
    assert args.recording_codec == "highres-hq-fast"
    assert args.bayer == "BayerBG2BGR"
    assert args.flush_interval == 30.0
    assert args.status_every == 30
    assert args.max_frames is None
    assert args.max_duration is None
    assert args.output_dir is None


def test_live_inherits_the_shared_detection_flags():
    args = cli.build_parser().parse_args(["live", "0"])
    # Shared with detect.
    assert args.tag_family == "tag36ARTag"
    assert args.tag_offset_filter is True
    assert args.save_yolo is True
    # Video-only flags must NOT be present on live.
    assert not hasattr(args, "use_nvdec")
    assert not hasattr(args, "parallel")
    assert not hasattr(args, "video_nb")
    assert not hasattr(args, "save_quads")


def _stub_motifapi(monkeypatch):
    """Intercept ``from motifapi import MotifApi`` with a network-free stub."""
    import sys
    import types

    class _FakeApi:
        def __init__(self, host, key):
            self.host = host
            self.key = key

    fake_module = types.ModuleType("motifapi")
    fake_module.MotifApi = _FakeApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "motifapi", fake_module)


def _stub_live_pipeline(monkeypatch):
    """Stub the source and detect function so ``_run_live`` needs no camera."""
    import numpy as np

    from yoto.live.sinks import FrameResult
    from yoto.live.sources import LiveFrame

    class _Src:
        def open(self):
            pass

        def read(self):
            return LiveFrame(np.zeros((4, 4, 3), np.uint8), 0, 0.0)

        def close(self):
            pass

        @property
        def describe(self):
            return "motif://fakehost/12345"

    monkeypatch.setattr(cli, "_build_live_source", lambda args, api_key=None: _Src())
    monkeypatch.setattr(
        cli,
        "_build_live_detect_fn",
        lambda args, params, holder: (
            lambda frame: FrameResult(frame.frame_number, frame.timestamp, [], [])
        ),
    )


def test_live_run_never_leaks_the_api_key(tmp_path, monkeypatch, capsys, caplog):
    """Drive _run_live end-to-end with a real, distinctive key and confirm
    it reaches neither the written pickle, stdout, nor the logs."""
    import pandas as pd

    from yoto.live import motif as motif_mod

    sentinel = "sentinel-key-do-not-leak"
    monkeypatch.setenv("MOTIF_API_KEY", sentinel)
    _stub_motifapi(monkeypatch)
    _stub_live_pipeline(monkeypatch)
    monkeypatch.setattr(
        motif_mod, "active_recording_filename", lambda api, serial: None
    )
    monkeypatch.chdir(tmp_path)

    args = cli.build_parser().parse_args(
        [
            "live",
            "motif://fakehost/12345",
            "--serve",
            "False",
            "--output-dir",
            str(tmp_path / "out"),
            "--max-frames",
            "3",
        ]
    )
    args.func(args)

    out = capsys.readouterr().out
    assert sentinel not in out
    for record in caplog.records:
        assert sentinel not in record.getMessage()

    pkl_dir = tmp_path / "out" / "tracking" / "raw_data"
    pkls = [
        p for p in pkl_dir.glob("*") if p.name.endswith("_apriltagDetect14.pkl.zst")
    ]
    assert len(pkls) == 1
    attrs = pd.read_pickle(pkls[0]).attrs
    assert sentinel not in repr(attrs)


def test_live_attach_mode_with_no_active_recording_runs_to_max_frames(
    tmp_path, monkeypatch, capsys
):
    """Regression: attach mode with no active recording must not install
    a stop hook that ends the session on the first status poll."""
    from yoto.live import motif as motif_mod

    monkeypatch.setenv("MOTIF_API_KEY", "irrelevant-key")
    _stub_motifapi(monkeypatch)
    _stub_live_pipeline(monkeypatch)
    monkeypatch.setattr(
        motif_mod, "active_recording_filename", lambda api, serial: None
    )
    monkeypatch.chdir(tmp_path)

    args = cli.build_parser().parse_args(
        [
            "live",
            "motif://fakehost/12345",
            "--serve",
            "False",
            "--save-tracking",
            "False",
            "--max-frames",
            "3",
        ]
    )
    args.func(args)

    out = capsys.readouterr().out
    assert "Recording finished" not in out
    assert "Processed 3 frame(s)" in out


def test_malformed_motif_source_exits_cleanly_with_a_readable_message(
    tmp_path, monkeypatch, capsys
):
    """A motif:// source missing the camera serial must not traceback."""
    monkeypatch.chdir(tmp_path)
    args = cli.build_parser().parse_args(
        ["live", "motif://onlyhost", "--serve", "False"]
    )

    import pytest

    with pytest.raises(SystemExit) as exc_info:
        args.func(args)
    assert exc_info.value.code == 1

    out = capsys.readouterr().out
    assert "Error:" in out
    assert "motif://onlyhost" in out


def test_motif_source_without_motifapi_exits_with_a_readable_message(
    tmp_path, monkeypatch, capsys
):
    """``import motifapi`` failing must surface as a readable CLI error,
    not an unguarded ImportError traceback."""
    import sys

    import pytest

    monkeypatch.setitem(sys.modules, "motifapi", None)
    monkeypatch.chdir(tmp_path)

    args = cli.build_parser().parse_args(
        [
            "live",
            "motif://fakehost/12345",
            "--serve",
            "False",
            "--save-tracking",
            "False",
        ]
    )
    with pytest.raises(SystemExit) as exc_info:
        args.func(args)
    assert exc_info.value.code == 1

    out = capsys.readouterr().out
    assert "Error:" in out
    assert "motifapi" in out


def test_recording_rollover_ends_the_session_and_says_so(tmp_path, monkeypatch, capsys):
    """Motif rolling a recording over to a new filename (not just to
    ``None``) must end the session, with a message distinguishing
    rollover from an outright finish."""
    from yoto.live import motif as motif_mod

    monkeypatch.setenv("MOTIF_API_KEY", "irrelevant-key")
    _stub_motifapi(monkeypatch)
    _stub_live_pipeline(monkeypatch)

    calls = {"n": 0}

    def _filenames(api, serial):
        calls["n"] += 1
        # First call is the attach-time snapshot; every poll after that
        # reports a different filename, simulating a rollover rather than
        # the recording simply ending (which would report None).
        return "video1.mp4" if calls["n"] == 1 else "video2.mp4"

    monkeypatch.setattr(motif_mod, "active_recording_filename", _filenames)
    monkeypatch.chdir(tmp_path)

    args = cli.build_parser().parse_args(
        [
            "live",
            "motif://fakehost/12345",
            "--serve",
            "False",
            "--save-tracking",
            "False",
            "--status-every",
            "1",
            "--max-frames",
            "10",
        ]
    )
    args.func(args)

    out = capsys.readouterr().out
    assert "rolled over to a new file" in out
    assert "Recording finished" not in out
    # Ended on the first status poll, well before max_frames.
    assert "Processed 1 frame(s)" in out


def test_started_recording_survives_a_startup_failure(tmp_path, monkeypatch, capsys):
    # Deliberate inversion of the A-era guarantee. The owner's priority is
    # video > live session > tracking data: the recording is the
    # irreplaceable artifact, Motif owns its lifetime, and its interface can
    # always stop it. So a tracking failure must NOT stop the recording.
    import pytest

    from yoto.exceptions import ModelLoadError
    from yoto.live import motif as motif_mod

    monkeypatch.setenv("MOTIF_API_KEY", "irrelevant-key")
    _stub_motifapi(monkeypatch)

    stopped: list[str] = []
    started: list[str] = []
    monkeypatch.setattr(
        motif_mod,
        "start_recording",
        lambda api, serial, codec, **kw: (
            started.append(serial),
            "rec123.mp4",
        )[1],
    )
    monkeypatch.setattr(
        motif_mod, "stop_recording", lambda api, serial: stopped.append(serial)
    )

    def _boom(args, params, holder):
        raise ModelLoadError("weights.pt", "boom")

    monkeypatch.setattr(cli, "_build_live_source", lambda args, api_key=None: None)
    monkeypatch.setattr(cli, "_build_live_detect_fn", _boom)
    monkeypatch.chdir(tmp_path)

    args = cli.build_parser().parse_args(
        [
            "live",
            "motif://fakehost/12345",
            "--serve",
            "False",
            "--start-recording",
            "True",
            "--save-tracking",
            "False",
        ]
    )
    with pytest.raises(SystemExit) as exc_info:
        args.func(args)
    assert exc_info.value.code == 1

    assert started == ["12345"]
    assert stopped == [], "a tracking failure must not stop the recording"
    out = capsys.readouterr().out
    assert "still running" in out and "rec123.mp4" in out


def test_ctrl_c_does_not_stop_the_recording(tmp_path, monkeypatch, capsys):
    # Not even a signal stops it. The owner: "only stop the recording if
    # the stop button is pressed, not even ctrlc."
    from yoto.live import motif as motif_mod

    monkeypatch.setenv("MOTIF_API_KEY", "irrelevant-key")
    _stub_motifapi(monkeypatch)

    stopped: list[str] = []
    monkeypatch.setattr(
        motif_mod,
        "start_recording",
        lambda api, serial, codec, **kw: "000000.mp4",
    )
    monkeypatch.setattr(
        motif_mod, "stop_recording", lambda api, serial: stopped.append(serial)
    )
    monkeypatch.setattr(
        cli, "_build_live_source_for", lambda args, source, api_key=None: _StubSrc()
    )
    monkeypatch.setattr(cli, "_build_live_detect_fn", lambda a, p, h: _stub_detect)
    monkeypatch.chdir(tmp_path)

    args = cli.build_parser().parse_args(
        [
            "live",
            "motif://fakehost/12345",
            "--serve",
            "False",
            "--start-recording",
            "True",
            "--max-frames",
            "2",
        ]
    )
    args.func(args)
    assert stopped == []


def test_exit_notice_names_the_still_running_recording(tmp_path, monkeypatch, capsys):
    # Because nothing stops it implicitly, the exit must say so or the
    # owner silently accumulates recordings.
    from yoto.live import motif as motif_mod

    monkeypatch.setenv("MOTIF_API_KEY", "irrelevant-key")
    _stub_motifapi(monkeypatch)

    monkeypatch.setattr(
        motif_mod,
        "start_recording",
        lambda api, serial, codec, **kw: "000123.mp4",
    )
    monkeypatch.setattr(motif_mod, "stop_recording", lambda api, serial: None)
    monkeypatch.setattr(
        cli, "_build_live_source_for", lambda args, source, api_key=None: _StubSrc()
    )
    monkeypatch.setattr(cli, "_build_live_detect_fn", lambda a, p, h: _stub_detect)
    monkeypatch.chdir(tmp_path)

    args = cli.build_parser().parse_args(
        [
            "live",
            "motif://fakehost/12345",
            "--serve",
            "False",
            "--start-recording",
            "True",
            "--max-frames",
            "2",
        ]
    )
    args.func(args)
    out = capsys.readouterr().out
    assert "000123.mp4" in out
    assert "still running" in out.lower()
    assert "Motif" in out or "Stop" in out


def test_live_monitor_only_writes_nothing(tmp_path, monkeypatch, capsys):
    """--save-tracking False must touch no disk and need no output dir."""
    import numpy as np

    from yoto.live.sources import LiveFrame

    class _Src:
        def open(self):
            pass

        def read(self):
            return LiveFrame(np.zeros((4, 4, 3), np.uint8), 0, 0.0)

        def close(self):
            pass

        @property
        def describe(self):
            return "stub"

    monkeypatch.setattr(cli, "_build_live_source", lambda args, api_key=None: _Src())
    monkeypatch.setattr(
        cli,
        "_build_live_detect_fn",
        lambda args, params, holder: (
            lambda frame: __import__(
                "yoto.live.sinks", fromlist=["FrameResult"]
            ).FrameResult(frame.frame_number, frame.timestamp, [], [])
        ),
    )
    monkeypatch.chdir(tmp_path)

    args = cli.build_parser().parse_args(
        [
            "live",
            "0",
            "--serve",
            "False",
            "--save-tracking",
            "False",
            "--max-frames",
            "3",
        ]
    )
    args.func(args)

    assert list(tmp_path.iterdir()) == []
    assert "3" in capsys.readouterr().out


def test_live_source_is_now_optional():
    args = cli.build_parser().parse_args(["live"])
    assert args.source is None
    assert args.serve is True


def test_live_serve_flag_defaults():
    args = cli.build_parser().parse_args(["live", "0"])
    assert args.serve is True
    assert args.host == "127.0.0.1"
    # None means "pick one": the port is resolved at serve time starting
    # at DEFAULT_LIVE_PORT, so a docs server already holding a port does
    # not stop the operator getting a view.
    assert args.port is None
    assert args.open is True
    assert args.view_scale == 4
    assert args.view_quality == 85
    assert args.probe_webcams is True


def test_serve_false_without_a_source_exits_1(capsys):
    import pytest

    args = cli.build_parser().parse_args(["live", "--serve", "False"])
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "no source" in out.lower() or "nothing to do" in out.lower()


def test_serve_false_with_a_source_stays_headless(monkeypatch, tmp_path, capsys):
    # --serve False must not start a server at all.
    import yoto.live.server as server_mod

    def boom(*a, **k):
        raise AssertionError("run_server must not be called")

    monkeypatch.setattr(server_mod, "run_server", boom)
    monkeypatch.setattr(
        cli, "_build_live_source_for", lambda args, source, api_key=None: _StubSrc()
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda args, params, holder: _stub_detect
    )
    args = cli.build_parser().parse_args(
        [
            "live",
            "0",
            "--serve",
            "False",
            "--save-tracking",
            "False",
            "--max-frames",
            "2",
        ]
    )
    args.func(args)
    assert "Processed 2 frame(s)" in capsys.readouterr().out


def _fake_session_manager(status):
    """Build a stub ``SessionManager`` replacement returning *status*.

    ``start``/``wait`` are no-ops so the served branch never enters a real,
    unbounded ``manager.wait()`` — the standing rule for served-path tests.
    """

    class _FakeManager:
        def __init__(self, args, view=None, params=None, alert=None):
            pass

        def start(self, spec):
            pass

        def wait(self, stop_event):
            pass

        def status(self):
            return status

    return _FakeManager


def test_served_path_prints_a_summary_after_the_session(monkeypatch, capsys):
    import yoto.live.manager as manager_mod
    import yoto.live.server as server_mod

    status = manager_mod.SessionStatus(
        running=False,
        source="0",
        started_utc="2026-01-01T00:00:00+00:00",
        output_pkl=None,
        last_error=None,
        processed=5,
        dropped=1,
        failed=0,
        read_errors=0,
        sink_errors=0,
        elapsed=2.0,
        tag_count=3,
        capture_fps=3.0,
        processed_fps=2.5,
        stalled=False,
    )
    monkeypatch.setattr(manager_mod, "SessionManager", _fake_session_manager(status))
    monkeypatch.setattr(server_mod, "build_app", lambda *a, **k: object())
    monkeypatch.setattr(server_mod, "run_server", lambda *a, **k: None)

    args = cli.build_parser().parse_args(["live", "0"])
    args.func(args)

    out = capsys.readouterr().out
    assert "Processed 5 frame(s) in 2s" in out
    assert "3 unique tag ID(s)" in out


def test_served_path_with_no_session_prints_no_bogus_summary(monkeypatch, capsys):
    import yoto.live.manager as manager_mod
    import yoto.live.server as server_mod

    status = manager_mod.SessionStatus(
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
    monkeypatch.setattr(manager_mod, "SessionManager", _fake_session_manager(status))
    monkeypatch.setattr(server_mod, "build_app", lambda *a, **k: object())
    monkeypatch.setattr(server_mod, "run_server", lambda *a, **k: None)

    args = cli.build_parser().parse_args(["live"])
    args.func(args)

    out = capsys.readouterr().out
    assert "Processed 0 frame(s)" not in out
    assert "No session ran." in out


def _idle_status():
    import yoto.live.manager as manager_mod

    return manager_mod._IDLE


def _wait_recorder():
    """A stub manager that records how ``_run_live`` called ``wait``."""
    calls: list[dict] = []

    class _Recorder:
        def __init__(self, args, view=None, params=None, alert=None):
            self.on_output = None

        def start(self, spec):
            pass

        def wait(self, stop_event, **kwargs):
            calls.append(kwargs)

        def status(self):
            return _idle_status()

    return _Recorder, calls


def _patch_served(monkeypatch, manager_cls):
    import yoto.live.manager as manager_mod
    import yoto.live.server as server_mod

    monkeypatch.setattr(manager_mod, "SessionManager", manager_cls)
    monkeypatch.setattr(server_mod, "build_app", lambda *a, **k: object())
    monkeypatch.setattr(server_mod, "run_server", lambda *a, **k: None)


def test_bounded_cli_session_makes_the_served_path_exit(monkeypatch):
    recorder, calls = _wait_recorder()
    _patch_served(monkeypatch, recorder)
    args = cli.build_parser().parse_args(["live", "0", "--max-frames", "5"])
    args.func(args)
    assert calls == [{"until_session_ends": True}]


def test_max_duration_also_makes_the_served_path_exit(monkeypatch):
    recorder, calls = _wait_recorder()
    _patch_served(monkeypatch, recorder)
    args = cli.build_parser().parse_args(["live", "0", "--max-duration", "1.5"])
    args.func(args)
    assert calls == [{"until_session_ends": True}]


def test_unbounded_cli_session_keeps_the_server_alive(monkeypatch):
    # No bound: the server outliving the session is the point of the design.
    recorder, calls = _wait_recorder()
    _patch_served(monkeypatch, recorder)
    args = cli.build_parser().parse_args(["live", "0"])
    args.func(args)
    assert calls == [{}]  # plain wait: only a signal ends it


def test_the_picker_keeps_the_server_alive_even_with_a_bound(monkeypatch):
    # A bound applies to the CLI session that was asked for; with no
    # source there is nothing to bound, and the picker must keep serving.
    recorder, calls = _wait_recorder()
    _patch_served(monkeypatch, recorder)
    args = cli.build_parser().parse_args(["live", "--max-frames", "5"])
    args.func(args)
    assert calls == [{}]  # plain wait: only a signal ends it


def test_a_bounded_served_run_actually_terminates(monkeypatch, capsys):
    # End to end with the real SessionManager: a bounded run must give the
    # port back instead of blocking until a signal, or the next invocation
    # dies on bind. SIGALRM turns a regression into a failure, not a hang.
    import signal

    import yoto.live.server as server_mod

    monkeypatch.setattr(server_mod, "run_server", lambda *a, **k: None)
    monkeypatch.setattr(
        cli, "_build_live_source_for", lambda args, source, api_key=None: _StubSrc()
    )
    monkeypatch.setattr(
        cli, "_build_live_detect_fn", lambda args, params, holder: _stub_detect
    )
    args = cli.build_parser().parse_args(
        [
            "live",
            "0",
            "--save-tracking",
            "False",
            "--max-frames",
            "2",
            "--open",
            "False",
        ]
    )

    def _too_slow(signum, frame):
        raise AssertionError("yoto live did not exit after its bounded session")

    handlers = {
        sig: signal.getsignal(sig)
        for sig in (signal.SIGALRM, signal.SIGINT, signal.SIGTERM)
    }
    signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(30)
    try:
        args.func(args)
    finally:
        signal.alarm(0)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)

    out = capsys.readouterr().out
    assert "Processed 2 frame(s)" in out


def test_served_path_prints_where_the_data_goes(monkeypatch, capsys):
    # The headless path prints this; on the served path it used to reach
    # only the manager, so a terminal operator could not see it.
    class _Announcer:
        def __init__(self, args, view=None, params=None, alert=None):
            self.on_output = None

        def start(self, spec):
            self.on_output("/data/rec01/tracking/raw_data/000000.pkl.zst")

        def wait(self, stop_event, **kwargs):
            pass

        def status(self):
            return _idle_status()

    _patch_served(monkeypatch, _Announcer)
    args = cli.build_parser().parse_args(["live", "0"])
    args.func(args)
    assert "Tracking data → /data/rec01/tracking/raw_data/000000.pkl.zst" in (
        capsys.readouterr().out
    )


def test_detect_fn_reads_conf_per_frame(monkeypatch):
    """A tier-1 change must reach the very next predict call."""
    import numpy as np

    from yoto.live.sources import LiveFrame

    seen = []

    class _Boxes:
        xyxy = type(
            "_T",
            (),
            {
                "cpu": lambda self: type(
                    "_A", (), {"numpy": lambda s: np.zeros((0, 4))}
                )()
            },
        )()
        conf = type(
            "_T",
            (),
            {"cpu": lambda self: type("_A", (), {"numpy": lambda s: np.zeros((0,))})()},
        )()

    class _Model:
        def predict(self, **kw):
            seen.append(kw["conf"])
            return [type("_R", (), {"boxes": _Boxes()})()]

    monkeypatch.setattr(cli, "_load_live_model", lambda args: _Model())
    args = cli.build_parser().parse_args(["live", "0", "--save-tracking", "False"])
    params = cli._build_live_params(args)

    class _Holder:
        def current(self):
            return object()

    fn = cli._build_live_detect_fn(args, params, _Holder())
    frame = LiveFrame(np.zeros((8, 8, 3), np.uint8), 0, 0.0)
    fn(frame)
    params.update({"conf": 0.77})
    fn(frame)
    assert seen[0] != 0.77
    assert seen[1] == 0.77


def test_live_track_flags_reach_the_track_estimator():
    """Values picked with ``yoto replay`` must be applicable to a live run.

    ``_build_live_params`` was dead code for the ``track=`` kwarg: every
    session started at ``TRACK_DEFAULTS`` regardless of what ``replay``
    recommended.  A ``--track-*`` flag must now reach ``LiveParams``.
    """
    args = cli.build_parser().parse_args(
        ["live", "0", "--save-tracking", "False", "--track-horizon-s", "1.5"]
    )
    params = cli._build_live_params(args)
    assert params.track_config().horizon_s == 1.5


def test_params_survive_across_two_sessions(monkeypatch, tmp_path):
    """LiveParams is process-scoped: an edit outlives a session.

    C1's worst defect was the mirror image — a process-lifetime object
    whose per-session close() disabled it permanently.
    """
    from yoto.live.manager import SessionManager, SessionSpec

    monkeypatch.setattr(
        cli, "_build_live_source_for", lambda args, source, api_key=None: _StubSrc()
    )
    monkeypatch.setattr(cli, "_build_live_detect_fn", lambda a, p, h: _stub_detect)
    args = cli.build_parser().parse_args(["live", "0", "--save-tracking", "False"])
    manager = SessionManager(args)
    manager.params.update({"conf": 0.42})

    manager.start(SessionSpec(source="0", save_tracking=False))
    manager.stop()
    manager.start(SessionSpec(source="0", save_tracking=False))
    manager.stop()

    assert manager.params.snapshot().conf == 0.42


def _live_flag_help(flag: str) -> str:
    parser = cli.build_parser()
    subparsers = parser._subparsers._group_actions[0]  # type: ignore[union-attr]
    live = subparsers.choices["live"]
    for action in live._actions:
        if flag in action.option_strings:
            return action.help or ""
    raise AssertionError(f"{flag} is not a flag of 'yoto live'")


def test_start_recording_help_does_not_promise_to_stop_the_recording():
    """``--help`` is the operator's contract: a recording started this way
    outlives the session, so the help must not say it ends with it."""
    help_text = _live_flag_help("--start-recording").lower()
    assert "stop it when the session ends" not in help_text
    assert "never stopped" in help_text


def test_live_guide_flag_table_does_not_promise_to_stop_the_recording():
    from pathlib import Path

    guide = Path(__file__).resolve().parents[2] / "docs" / "guides" / "live.md"
    row = [
        line
        for line in guide.read_text().splitlines()
        if line.startswith("| `--start-recording BOOL`")
    ]
    assert len(row) == 1
    assert "start and stop" not in row[0].lower()
    assert "never stopped" in row[0].lower()


def test_the_live_view_does_not_default_to_the_docs_server_port():
    """8000 is ``mkdocs serve``, and the two get run side by side.

    Pinned because the collision is invisible until both are running:
    whichever starts second fails to bind, and on a shared port the
    operator's browser lands on the wrong one.
    """
    from yoto.live.server import DEFAULT_LIVE_PORT, PORT_SEARCH

    assert DEFAULT_LIVE_PORT != 8000
    assert 8000 not in range(DEFAULT_LIVE_PORT, DEFAULT_LIVE_PORT + PORT_SEARCH)


def test_an_explicit_port_is_taken_literally():
    # Falling forward from a port the operator named would send them to
    # a view they did not ask for; only the unspecified case searches.
    args = cli.build_parser().parse_args(["live", "0", "--port", "9123"])
    assert args.port == 9123


def test_live_parser_has_alert_flags_with_defaults():
    from yoto import cli
    from yoto.constants import (
        LIVE_ALERT_DWELL_S,
        LIVE_ALERT_REARM,
        LIVE_ALERT_TOKEN_FILE,
    )

    args = cli.build_parser().parse_args(["live", "0"])
    assert args.alert is None  # off, unless --alert-file is given
    assert args.alert_file is None
    assert args.slack_token_file == LIVE_ALERT_TOKEN_FILE
    assert args.alert_dwell is None  # unset: the controller default applies
    assert LIVE_ALERT_DWELL_S == 2.0 and LIVE_ALERT_REARM == "manual"


def test_alert_controller_from_flags(tmp_path):
    from yoto import cli

    args = cli.build_parser().parse_args(
        [
            "live",
            "0",
            "--slack-token-file",
            str(tmp_path / "missing.txt"),
            "--alert-channel",
            "#ants",
            "--alert-dwell",
            "3.5",
            "--alert-ids",
            "12, 67",
            "--alert-rearm",
            "auto",
        ]
    )
    alert = cli._build_alert_controller(args)
    s = alert.describe()["settings"]
    assert s["enabled"] is False
    assert s["channel"] == "#ants" and s["dwell_s"] == 3.5 and s["rearm"] == "auto"
    assert "12" in s["ids"] and "67" in s["ids"]


def test_alert_file_then_flags_win(tmp_path):
    import json

    from yoto import cli

    f = tmp_path / "zone.json"
    f.write_text(
        json.dumps(
            {
                "version": 1,
                "image_size": [100, 100],
                "zone": {"shape": "rect", "points": [[0, 0], [10, 10]]},
                "settings": {"dwell_s": 9.0, "channel": "#file"},
            }
        )
    )
    args = cli.build_parser().parse_args(
        [
            "live",
            "0",
            "--slack-token-file",
            str(tmp_path / "missing.txt"),
            "--alert-file",
            str(f),
            "--alert-channel",
            "#flag",
        ]
    )
    d = cli._build_alert_controller(args).describe()
    assert d["zone"]["shape"] == "rect"
    assert d["settings"]["dwell_s"] == 9.0
    assert d["settings"]["channel"] == "#flag"
    # A file given on the command line means "alert with this": on.
    assert d["settings"]["enabled"] is True


def test_bad_alert_flag_is_a_clean_error(tmp_path, capsys):
    from yoto import cli

    args = cli.build_parser().parse_args(
        ["live", "0", "--alert-ids", "12, x", "--slack-token-file", str(tmp_path / "t")]
    )
    with pytest.raises(SystemExit):
        cli._build_alert_controller(args)
    assert "x" in capsys.readouterr().out


def test_an_enabled_alert_says_so_and_names_a_token_problem(tmp_path, capsys):
    from yoto import cli

    args = cli.build_parser().parse_args(
        [
            "live",
            "0",
            "--alert",
            "True",
            "--alert-channel",
            "#ants",
            "--slack-token-file",
            str(tmp_path / "missing.txt"),
        ]
    )
    cli._build_alert_controller(args).shutdown()
    out = capsys.readouterr().out
    assert "Zone alert on" in out and "#ants" in out
    assert "Slack:" in out and "token" in out


def test_params_file_sets_every_knob_including_family_and_weights(tmp_path):
    import json

    f = tmp_path / "p.json"
    f.write_text(
        json.dumps(
            {
                "version": 1,
                "params": {
                    "conf": 0.42,
                    "tag_family": "tag36h11",
                    "max_tag_id": 300,
                    "yolo_weights": "/w/other.pt",
                    "max_offset_ratio": None,
                },
            }
        )
    )
    args = cli.build_parser().parse_args(
        ["live", "0", "--conf", "0.1", "--params-file", str(f)]
    )
    params = cli._build_live_params(args)
    assert params.snapshot().conf == 0.42  # the file wins over the flag
    assert params.tag_family == "tag36h11"
    assert params.snapshot().max_tag_id == 300
    assert params.snapshot().max_offset_ratio == float("inf")
    assert args.yoloweights == "/w/other.pt"
    assert params.values()["yolo_weights"] == "/w/other.pt"
    # A start-up file is the session's starting point, not a mid-run edit.
    params.begin_session()
    assert params.change_log() == [] and params.changed_midrun is False


def test_a_bad_params_file_stops_live_before_a_camera_opens(tmp_path, capsys):
    f = tmp_path / "p.json"
    f.write_text('{"conf": 9}')
    args = cli.build_parser().parse_args(
        ["live", "0", "--serve", "False", "--params-file", str(f)]
    )
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 1
    assert "Error: parameters:" in capsys.readouterr().out


# -- tag classifier ------------------------------------------------------------


def test_live_tag_classifier_flags():
    from yoto import cli

    args = cli.build_parser().parse_args(["live", "0"])
    assert args.tag_classifier is None and args.tag_classifier_tta is None
    assert args.nb_tags is None
    args = cli.build_parser().parse_args(
        [
            "live",
            "0",
            "--tag-classifier",
            "m.pt",
            "--tag-classifier-tta",
            "False",
            "--nb-tags",
            "40",
        ]
    )
    assert args.tag_classifier == "m.pt" and args.tag_classifier_tta is False
    assert args.nb_tags == 40


class _FakeClf:
    family = "tag36ARTag"
    threshold = 0.66
    path = "m.pt"
    on_gpu = False


def test_live_refuses_family_mismatch():
    from yoto import cli

    msg = cli._live_classifier_problem(_FakeClf(), "tag36h11")
    assert msg is not None and "tag36ARTag" in msg and "tag36h11" in msg
    assert cli._live_classifier_problem(_FakeClf(), "tag36ARTag") is None


def test_live_detect_fn_classifies_every_box(monkeypatch):
    """The detect closure runs the classifier on the frame's yolo rows."""
    import numpy as np

    from yoto import cli
    from yoto.live.sources import LiveFrame

    calls = {}

    class Clf(_FakeClf):
        n_logits = 37

        def classify(self, image, rows):
            calls["n"] = len(rows)
            for r in rows:
                r["clf_tag_id"] = 3
            return np.zeros((len(rows), 37), np.float16)

        def record_agreement(self, rows, cutoff):
            calls["cutoff"] = cutoff

    class Boxes:
        xyxy = type(
            "T",
            (),
            {
                "cpu": lambda s: type(
                    "N",
                    (),
                    {"numpy": lambda s: np.array([[10.0, 10.0, 30.0, 30.0]] * 2)},
                )()
            },
        )()
        conf = type(
            "T",
            (),
            {
                "cpu": lambda s: type(
                    "N", (), {"numpy": lambda s: np.array([0.9, 0.8])}
                )()
            },
        )()

    class Model:
        def predict(self, **kw):
            return [type("R", (), {"boxes": Boxes()})()]

    args = cli.build_parser().parse_args(["live", "0", "--save-yolo", "False"])
    args.live_classifier = Clf()
    params = cli._build_live_params(args)
    monkeypatch.setattr(cli, "_load_live_model", lambda a: Model())

    class Holder:
        def current(self):
            return None

    monkeypatch.setattr(
        "yoto.detection._process_frame_cpu",
        lambda *a, **k: (
            [],
            [],
            [
                {
                    "frame": 0,
                    "box_x1": 10.0,
                    "box_y1": 10.0,
                    "box_x2": 30.0,
                    "box_y2": 30.0,
                    "decoded": False,
                    "save_yolo": k.get("save_yolo"),
                }
                for _ in range(2)
            ],
        ),
    )
    detect = cli._build_live_detect_fn(args, params, Holder())
    res = detect(LiveFrame(np.zeros((40, 40, 3), np.uint8), 0, 0.0))
    assert calls["n"] == 2 and res.clf_logits.shape == (2, 37)
    assert all(r["save_yolo"] for r in res.yolo_rows)  # boxes forced on
    assert calls["cutoff"] == params.snapshot().clf_min_conf
    assert detect.classifier is args.live_classifier


def test_removed_track_flags_are_accepted_and_ignored(capsys):
    from yoto import cli

    args = cli.build_parser().parse_args(
        ["live", "0", "--track-fill-multiplier", "3", "--track-window", "4"]
    )
    params = cli._build_live_params(args)
    out = capsys.readouterr().out
    assert "--track-fill-multiplier is no longer used" in out
    assert "--track-window is no longer used" in out
    assert "track_window" not in params.values()


# -- yoto live-hub ----------------------------------------------------------


def test_live_hub_splits_its_own_options_from_the_cameras():
    hub_args, child = cli._parse_live_hub(
        ["--port", "8091", "--yoloweights", "/w/best.pt", "--api-key-file", "/k"]
    )
    assert hub_args.port == 8091 and hub_args.host == "127.0.0.1"
    assert hub_args.api_key_file == "/k"
    # every camera gets the model and the key file, never the hub's port
    assert child == ["--yoloweights", "/w/best.pt", "--api-key-file", "/k"]


def test_live_hub_rejects_an_option_yoto_live_does_not_know(capsys):
    with pytest.raises(SystemExit):
        cli._parse_live_hub(["--no-such-flag", "1"])


def test_live_hub_refuses_options_it_sets_itself(capsys):
    with pytest.raises(SystemExit):
        cli._parse_live_hub(["--serve", "True"])
