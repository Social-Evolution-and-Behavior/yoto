"""Route tests for the live GUI server."""

from __future__ import annotations

import numpy as np
import pytest

from yoto.live.sinks import FrameResult
from yoto.live.sources import LiveFrame
from yoto.live.view import ViewSink

TestClient = pytest.importorskip("starlette.testclient").TestClient


def _live_params():
    from yoto.live.params import LiveParams

    return LiveParams(
        {"decimate": 1.5, "blur": 0.2, "use_unsharp": True},
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=237,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="/tmp/w.pt",
    )


class _FakeManager:
    def __init__(self, running=False):
        from yoto.live.manager import _IDLE

        self._status = _IDLE._replace(running=running)
        self.started = []
        self.stopped = 0
        self.raise_on_start = None
        self.stop_returns = True
        self.params = _live_params()
        self.rebuild_requests = 0
        self.restarted: list[str] = []
        self.recording_names: list[str | None] = []
        self.recording_saves: list[bool] = []
        self.recording_dirs: list[str | None] = []
        self.recording_stopped = 0
        self.raise_on_recording = None
        self.detector = {"rebuilding": False, "errors": 0, "last_error": None}
        # Part of the manager's public surface: the routes that need a
        # starting folder read it rather than the CLI namespace.
        self.default_output_dir = None

    def start(self, spec):
        if self.raise_on_start is not None:
            raise self.raise_on_start
        self.started.append(spec)
        self._status = self._status._replace(running=True, source=spec.source)

    def stop(self, timeout=10.0):
        self.stopped += 1
        self._status = self._status._replace(running=False)
        return self.stop_returns

    def status(self):
        return self._status

    def active_webcam_index(self):
        return None

    def request_detector_rebuild(self):
        self.rebuild_requests += 1

    def detector_state(self):
        return dict(self.detector)

    def restart_with_recording(
        self,
        codec,
        *,
        name=None,
        save_tracking=True,
        output_dir=None,
        duration=None,
    ):
        if self.raise_on_recording is not None:
            raise self.raise_on_recording
        self.restarted.append(codec)
        self.recording_names.append(name)
        self.recording_saves.append(save_tracking)
        self.recording_dirs.append(output_dir)

    def stop_recording_only(self):
        if self.raise_on_recording is not None:
            raise self.raise_on_recording
        self.recording_stopped += 1


def _client(manager=None, view=None):
    from yoto.live import server

    manager = manager or _FakeManager()
    view = view or ViewSink()
    app = server.build_app(manager, view, probe_webcams=False)
    return TestClient(app), manager, view


def test_index_serves_the_page():
    client, _, _ = _client()
    r = client.get("/")
    assert r.status_code == 200
    assert "yoto" in r.text.lower()


def test_status_reports_the_manager_state():
    client, _, _ = _client(_FakeManager(running=True))
    body = client.get("/api/status").json()
    assert body["running"] is True
    assert "capture_fps" in body and "processed_fps" in body
    assert "dropped" in body and "tag_count" in body


def test_start_forwards_the_spec():
    client, manager, _ = _client()
    r = client.post(
        "/api/session/start",
        json={"source": "0", "save_tracking": False},
    )
    assert r.status_code == 200
    assert manager.started[0].source == "0"
    assert manager.started[0].save_tracking is False


def test_start_while_running_returns_409():
    manager = _FakeManager()
    manager.raise_on_start = RuntimeError("A live session is already running")
    client, _, _ = _client(manager)
    r = client.post("/api/session/start", json={"source": "0"})
    assert r.status_code == 409
    assert "already running" in r.json()["detail"]


def test_start_with_a_bad_source_returns_400():
    from yoto.exceptions import LiveSessionError

    manager = _FakeManager()
    manager.raise_on_start = LiveSessionError("Malformed source 'motif://x'")
    client, _, _ = _client(manager)
    r = client.post("/api/session/start", json={"source": "motif://x"})
    assert r.status_code == 400
    assert "Malformed source" in r.json()["detail"]


def test_start_without_a_source_returns_422():
    client, _, _ = _client()
    assert client.post("/api/session/start", json={}).status_code == 422


def test_stop_calls_the_manager():
    client, manager, _ = _client()
    r = client.post("/api/session/stop")
    assert r.status_code == 200
    assert manager.stopped == 1
    assert r.json()["finished"] is True


def test_stop_reports_finished_false_on_timeout():
    # The worker did not wind down within the timeout; a sink's output may
    # still be being written, and the browser must be able to tell.
    manager = _FakeManager()
    manager.stop_returns = False
    client, _, _ = _client(manager)
    r = client.post("/api/session/stop")
    assert r.status_code == 200
    assert r.json()["finished"] is False


def test_sources_returns_the_discovery_payload(monkeypatch):
    from yoto.live import server
    from yoto.live.discovery import DiscoveredSource

    monkeypatch.setattr(
        server,
        "discover_sources",
        lambda **kw: [
            DiscoveredSource("webcam", "0", "Webcam 0", "local device", True)
        ],
    )
    client, _, _ = _client()
    body = client.get("/api/sources").json()
    assert body["sources"][0]["spec"] == "0"
    assert body["sources"][0]["reachable"] is True


def test_sources_is_cached_until_rescan(monkeypatch):
    from yoto.live import server
    from yoto.live.discovery import DiscoveredSource

    calls = {"n": 0}

    def fake(**kw):
        calls["n"] += 1
        return [DiscoveredSource("webcam", "0", "Webcam 0", "", True)]

    monkeypatch.setattr(server, "discover_sources", fake)
    client, _, _ = _client()
    client.get("/api/sources")
    client.get("/api/sources")
    assert calls["n"] == 1  # cached: discovery opens devices, do it once
    client.post("/api/sources/rescan")
    assert calls["n"] == 2


def test_view_settings_round_trip():
    client, _, view = _client()
    assert client.get("/api/view").json()["scale"] == view.scale
    r = client.put("/api/view", json={"scale": 2, "quality": 60})
    assert r.status_code == 200
    assert view.scale == 2
    assert view.quality == 60


def test_view_settings_reject_nonsense():
    client, _, _ = _client()
    assert client.put("/api/view", json={"scale": 0}).status_code == 422
    assert client.put("/api/view", json={"quality": 500}).status_code == 422


def test_snapshot_returns_png_bytes():
    view = ViewSink()
    client, _, _ = _client(view=view)

    import threading
    import time

    def feed():
        # A tight loop with no yield point reliably runs to completion
        # (and drops every frame, since no waiter is registered yet)
        # before the TestClient's portal thread even starts dispatching
        # the request. A small per-frame sleep keeps the feed alive long
        # enough to overlap with the snapshot waiter registering, without
        # depending on timing luck the way a single long sleep would.
        for _ in range(200):
            view.handle_frame(
                LiveFrame(np.zeros((16, 16, 3), np.uint8), 1, 0.0),
                FrameResult(1, 0.0, [], []),
            )
            time.sleep(0.002)

    threading.Thread(target=feed, daemon=True).start()
    r = client.get("/api/snapshot.png")
    assert r.status_code == 200
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert r.headers["content-type"] == "image/png"


def test_snapshot_returns_503_when_no_frames_arrive():
    client, _, _ = _client()
    r = client.get("/api/snapshot.png?timeout=0.05")
    assert r.status_code == 503


def test_run_server_does_not_steal_our_signal_handlers():
    # The live CLI's SIGINT path stops the session, flushes the pickle and
    # stops a recording it started. Uvicorn must not replace it; serving
    # off the main thread is what guarantees that.
    import signal
    import socket

    from yoto.live import server as server_mod

    def _sentinel(signum, frame):
        pass

    previous = signal.signal(signal.SIGINT, _sentinel)
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            free_port = probe.getsockname()[1]
        client, manager, view = _client()
        thread = server_mod.run_server(
            client.app, "127.0.0.1", free_port, open_browser=False
        )
        assert thread.is_alive()
        assert signal.getsignal(signal.SIGINT) is _sentinel
    finally:
        signal.signal(signal.SIGINT, previous)


def test_run_server_raises_oserror_for_a_port_in_use():
    # Binding in the caller's thread is what makes this catchable; binding
    # inside the worker would hang the CLI instead.
    import socket

    from yoto.live import server as server_mod

    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        port = held.getsockname()[1]
        client, _, _ = _client()
        with pytest.raises(OSError):
            server_mod.run_server(client.app, "127.0.0.1", port, open_browser=False)


def test_page_wires_every_route_it_needs():
    client, _, _ = _client()
    html = client.get("/").text
    js = client.get("/static/app.js").text
    # The controls the spec requires must actually be present.
    for marker in ("video.mjpg", "api/status", "api/sources", "api/view"):
        assert marker in js, f"{marker} missing from app.js"
    for element in (
        "source-list",
        "start-btn",
        "stop-btn",
        "video-toggle",
        "scale-select",
        "quality-range",
        "snapshot-btn",
        "counters",
    ):
        assert element in html, f"{element} missing from index.html"


def test_static_assets_are_served():
    client, _, _ = _client()
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_video_toggle_clears_the_stream_source():
    # Toggling video off must detach the <img>, not just hide it: closing
    # the MJPEG response is what stops the copying and encoding.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    assert 'removeAttribute("src")' in js or 'img.src = ""' in js


def _video_endpoint(app):
    return next(r for r in app.routes if getattr(r, "path", "") == "/video.mjpg")


def test_video_response_releases_the_subscriber_count_deterministically():
    # The stream generator's finally is not enough: on a client disconnect
    # starlette cancels the streaming task without closing the sync
    # generator, so the release would wait for cyclic GC and an unwatched
    # session would keep copying full frames. The response's background
    # task releases it as soon as the response is done, cancelled or not.
    import anyio

    client, _, view = _client()
    response = _video_endpoint(client.app).endpoint()
    assert view.subscribers == 1
    assert response.background is not None
    anyio.run(response.background)
    assert view.subscribers == 0
    # Both paths release the same handle; doing it twice must not push the
    # count negative and silently disable retention for everyone else.
    anyio.run(response.background)
    assert view.subscribers == 0


def test_page_starts_the_stream_for_a_session_already_running():
    # #video-toggle ships checked, so a page loaded against a running
    # session (the default --open True path, or any reload) must start the
    # stream itself rather than waiting for the user to toggle it twice.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    status_fn = js.split("async function refreshStatus", 1)[1].split("\n}", 1)[0]
    assert "st.running" in status_fn
    assert "video-toggle" in status_fn
    assert "setVideo(true)" in status_fn


def test_get_params_reports_tiers_and_editability():
    client, manager, _ = _client()
    body = client.get("/api/params").json()
    assert body["locked"] is False
    assert body["params"]["conf"]["tier"] == 1
    assert body["params"]["decimate"]["tier"] == 2
    assert body["params"]["tag_family"]["editable"] is True
    assert body["params"]["yolo_weights"]["editable"] is False


def test_put_params_applies_a_tier1_change():
    client, manager, _ = _client()
    r = client.put("/api/params", json={"conf": 0.3})
    assert r.status_code == 200
    assert manager.params.snapshot().conf == 0.3


def test_put_params_requests_a_rebuild_for_a_tier2_change():
    client, manager, _ = _client()
    r = client.put("/api/params", json={"decimate": 2.0})
    assert r.status_code == 200
    assert manager.rebuild_requests == 1


def test_put_params_out_of_range_is_422():
    client, _, _ = _client()
    r = client.put("/api/params", json={"conf": 5.0})
    assert r.status_code == 422
    assert "conf" in r.json()["detail"]


def test_put_params_tier3_is_422_naming_restart():
    client, _, _ = _client()
    r = client.put("/api/params", json={"yolo_weights": "/tmp/x.pt"})
    assert r.status_code == 422
    assert "restart" in r.json()["detail"]


def test_put_tag_family_switches_the_decoder():
    client, manager, _ = _client()
    r = client.put("/api/params", json={"tag_family": "tag25h9"})
    assert r.status_code == 200
    assert manager.params.tag_family == "tag25h9"
    assert manager.rebuild_requests == 1
    r = client.put("/api/params", json={"tag_family": "nope"})
    assert r.status_code == 422


def test_put_params_while_locked_is_409():
    client, manager, _ = _client()
    manager.params.lock()
    r = client.put("/api/params", json={"conf": 0.3})
    assert r.status_code == 409
    assert manager.params.snapshot().conf != 0.3


def test_unlock_requires_acknowledgement():
    client, manager, _ = _client()
    manager.params.lock()
    # 400, distinct from the 409 a locked PUT returns, so a programmatic
    # client can tell an unacknowledged unlock from a locked parameter.
    assert client.post("/api/params/unlock", json={}).status_code == 400
    r = client.post("/api/params/unlock", json={"acknowledged": True})
    assert r.status_code == 200
    assert manager.params.locked is False


def test_locked_and_unacknowledged_have_different_status_codes():
    """One exception, two meanings: a non-browser client must be able to
    tell "locked, unlock first" from "your unlock lacked the
    acknowledgement" without parsing the message.
    """
    client, manager, _ = _client()
    manager.params.lock()
    locked = client.put("/api/params", json={"conf": 0.3}).status_code
    unacknowledged = client.post(
        "/api/params/unlock", json={"acknowledged": False}
    ).status_code
    assert locked == 409
    assert unacknowledged == 400


def test_recording_start_calls_the_manager():
    client, manager, _ = _client()
    r = client.post("/api/recording/start", json={"codec": "highres-hq-fast"})
    assert r.status_code == 200
    assert manager.restarted == ["highres-hq-fast"]


def test_recording_stop_calls_the_manager():
    client, manager, _ = _client()
    assert client.post("/api/recording/stop").status_code == 200
    assert manager.recording_stopped == 1


def test_recording_routes_are_400_without_a_motif_source():
    from yoto.exceptions import LiveSessionError

    manager = _FakeManager()
    manager.raise_on_recording = LiveSessionError("needs a motif:// source")
    client, _, _ = _client(manager)
    r = client.post("/api/recording/start", json={"codec": "x"})
    assert r.status_code == 400
    assert "motif://" in r.json()["detail"]
    # Stop Recording with no Motif source is the same operator mistake and
    # must explain itself too, not 500.
    r = client.post("/api/recording/stop")
    assert r.status_code == 400
    assert "motif://" in r.json()["detail"]


def test_recording_routes_are_409_when_the_control_lock_is_busy():
    manager = _FakeManager()
    manager.raise_on_recording = RuntimeError("recording control is busy")
    client, _, _ = _client(manager)
    r = client.post("/api/recording/start", json={"codec": "x"})
    assert r.status_code == 409
    assert "busy" in r.json()["detail"]
    r = client.post("/api/recording/stop")
    assert r.status_code == 409
    assert "busy" in r.json()["detail"]


def test_get_params_reports_the_detector_rebuild_state():
    # A tier-2 value the AprilTag library rejects is stored and reported
    # while the old decoder keeps running; this is the only place the
    # operator can see that the value on screen is not the value in use.
    client, manager, _ = _client()
    manager.detector = {
        "rebuilding": False,
        "errors": 1,
        "last_error": "apriltag rejected these parameters",
    }
    body = client.get("/api/params").json()
    assert body["rebuild"]["errors"] == 1
    assert body["rebuild"]["rebuilding"] is False
    assert "apriltag rejected" in body["rebuild"]["last_error"]


def test_get_params_reports_an_idle_rebuild_state_with_no_session():
    client, _, _ = _client()
    body = client.get("/api/params").json()
    assert body["rebuild"] == {
        "rebuilding": False,
        "errors": 0,
        "last_error": None,
    }


def test_recording_routes_explain_an_upstream_motif_failure():
    # ``motifapi.MotifError`` derives from ``Exception``, so without a
    # catch-all the browser gets a bare 500 with no message on the one
    # control that decides whether a recording is still running. An
    # upstream Motif failure is reported as 502 (bad gateway) — it is a
    # realistic stand-in, so its ``__module__`` genuinely starts with
    # ``motifapi`` and exercises the 502 branch rather than the 400 one.
    import motifapi

    manager = _FakeManager()
    manager.raise_on_recording = motifapi.MotifError("motif not running or reachable")
    client, _, _ = _client(manager)
    r = client.post("/api/recording/start", json={"codec": "x"})
    assert r.status_code == 502
    assert "not running or reachable" in r.json()["detail"]
    r = client.post("/api/recording/stop")
    assert r.status_code == 502
    assert "not running or reachable" in r.json()["detail"]


def test_recording_routes_report_a_non_motif_failure_as_400():
    # A bug in our own code (or any non-Motif, non-``RuntimeError``
    # exception) must not be mistaken for an upstream Motif failure.
    manager = _FakeManager()
    manager.raise_on_recording = ValueError("boom")
    client, _, _ = _client(manager)
    r = client.post("/api/recording/start", json={"codec": "x"})
    assert r.status_code == 400
    r = client.post("/api/recording/stop")
    assert r.status_code == 400


def test_put_params_stamps_frame_zero_of_a_running_session():
    # ``--status-every 0`` never fires a status callback, so ``processed``
    # stays 0 for the whole run: treating 0 as "no session" would drop the
    # mid-run provenance from the pickle for every edit of that run.
    manager = _FakeManager(running=True)
    manager._status = manager._status._replace(processed=0)
    client, _, _ = _client(manager)
    assert client.put("/api/params", json={"conf": 0.3}).status_code == 200
    log = manager.params.change_log()
    assert log[-1]["frame"] == 0
    assert manager.params.changed_midrun is True


def test_put_params_between_sessions_is_not_a_midrun_change():
    # The previous session's final frame count is still in ``status()``;
    # an idle edit is the next run's starting configuration, not a mid-run
    # retune of a run already finalised.
    manager = _FakeManager(running=False)
    manager._status = manager._status._replace(processed=50000)
    client, _, _ = _client(manager)
    assert client.put("/api/params", json={"conf": 0.3}).status_code == 200
    log = manager.params.change_log()
    assert log[-1]["frame"] is None
    assert manager.params.changed_midrun is False


def test_put_params_applies_nothing_from_a_rejected_batch():
    client, manager, _ = _client()
    before = manager.params.snapshot()
    r = client.put("/api/params", json={"conf": 0.3, "tag_family": "nope"})
    assert r.status_code == 422
    assert manager.params.snapshot().conf == before.conf
    assert manager.params.change_log() == []
    assert manager.rebuild_requests == 0
    r = client.put("/api/params", json={"decimate": 2.0, "conf": 5.0})
    assert r.status_code == 422
    assert manager.params.snapshot().apriltag_params["decimate"] == (
        before.apriltag_params["decimate"]
    )
    assert manager.params.change_log() == []
    assert manager.rebuild_requests == 0


def test_put_params_rejects_a_boolean_for_a_numeric_knob():
    client, manager, _ = _client()
    r = client.put("/api/params", json={"conf": True})
    assert r.status_code == 422
    assert manager.params.snapshot().conf == 0.1


def test_page_has_the_parameter_and_recording_controls():
    client, _, _ = _client()
    html = client.get("/").text
    js = client.get("/static/app.js").text
    for element in (
        "params-panel",
        "params-lock-banner",
        "unlock-btn",
        "record-start-btn",
        "record-stop-btn",
        "codec-input",
    ):
        assert element in html, f"{element} missing from index.html"
    for marker in (
        "api/params",
        "api/params/unlock",
        "api/recording/start",
        "api/recording/stop",
    ):
        assert marker in js, f"{marker} missing from app.js"


def test_params_panel_is_generated_from_the_api_not_hardcoded():
    # The UI is built from GET /api/params so a new knob needs no new UI
    # code. If the knobs were hardcoded, their names would appear in the JS.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    for hardcoded in ("decode_sharpening", "bilateral_sigma_color"):
        assert (
            hardcoded not in js
        ), f"{hardcoded} is hardcoded in app.js; render from /api/params"


def test_rebuild_indicator_is_driven_by_the_status_poll():
    # The element exists in index.html; without this wiring it would never
    # be shown and a 0.4 s rebuild would look like a freeze.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    assert "detector_rebuilding" in js


def test_tier2_controls_send_on_release_not_on_input():
    # A tier-2 change costs a 425 ms detector rebuild; sending on every
    # input event would fight the debounce with a request per pixel.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    assert '"change"' in js
    # '"change"' alone is vacuous: it already had three hits (the video
    # toggle, the scale select, the quality range) before this panel
    # existed, so it would pass even if every parameter bound on "input".
    # This is the assertion that actually guards the rebuild cost.
    assert 'addEventListener("input"' not in js


def test_every_param_carries_the_metadata_the_renderer_needs():
    # Behavioural counterpart to the string-grep tests above: this is what
    # would have caught a "str" kind rendering as an empty number input,
    # and it will catch a future parameter whose kind the panel cannot
    # render.
    client, _, _ = _client()
    body = client.get("/api/params").json()
    handled_kinds = {"float", "int", "bool", "str", "list"}
    assert body["params"], "no parameters reported"
    for name, definition in body["params"].items():
        for key in ("tier", "kind", "range", "value", "editable"):
            assert key in definition, f"{name} is missing {key!r}"
        assert definition["kind"] in handled_kinds, (
            f"{name} has kind {definition['kind']!r}, which the panel " "cannot render"
        )
        # The renderer groups by tier; a tier outside the handled set used
        # to throw out of loadParams and leave the whole panel blank.
        assert definition["tier"] in {1, 2, 3}, (
            f"{name} has tier {definition['tier']!r}, which the panel has "
            "no group for"
        )


def test_str_params_are_reported_editable_false_and_rendered_as_text():
    # tag_family and yolo_weights are "str" kind; correction 1 of the
    # brief: they must render as a text input (disabled), not a number
    # input, which would show them empty.
    client, _, _ = _client()
    body = client.get("/api/params").json()
    assert body["params"]["yolo_weights"]["kind"] == "str"
    assert body["params"]["yolo_weights"]["editable"] is False
    js = client.get("/static/app.js").text
    assert '"text"' in js
    # readOnly, never disabled: a disabled input cannot be focused,
    # selected or scrolled, so a long weights path would be unreadable.
    assert "readOnly" in js
    assert "input.disabled = !def.editable" in js


def test_still_recording_indicator_element_and_wiring_present():
    client, _, _ = _client()
    html = client.get("/").text
    js = client.get("/static/app.js").text
    assert "still-recording" in html
    assert "still_recording" in js


def test_rebuild_error_is_surfaced_in_the_page():
    client, _, _ = _client()
    html = client.get("/").text
    js = client.get("/static/app.js").text
    assert "rebuild-error" in html
    # Pinned on the new wiring, not on the bare string "last_error", which
    # ``st.last_error`` in refreshStatus already satisfied before this
    # panel existed.
    assert 'el("rebuild-error")' in js
    assert "body.rebuild.last_error" in js


def test_describe_reports_the_odd_constraint_and_it_survives_a_put():
    # Without ``odd`` in the payload the panel cannot pick a step that
    # avoids landing on an even value the validator always rejects, so an
    # arrow click on an odd-only int is a guaranteed 422.
    client, manager, _ = _client()
    body = client.get("/api/params").json()
    assert body["params"]["adapt_block"]["odd"] is True
    assert body["params"]["clahe_grid"]["odd"] is False
    js = client.get("/static/app.js").text
    assert "def.odd" in js, "app.js ignores the odd constraint"
    r = client.put("/api/params", json={"adapt_block": 31})
    assert r.status_code == 200
    assert r.json()["params"]["adapt_block"] == {
        **body["params"]["adapt_block"],
        "value": 31,
    }
    assert manager.params.describe()["params"]["adapt_block"]["odd"] is True
    # ``applyParams`` only touches the rebuild banner when the body carries
    # a ``rebuild`` key, which is what stops a PUT response from clearing a
    # live rebuild error.  Nothing else pins that absence.
    assert "rebuild" not in r.json()


def test_every_odd_parameter_starts_from_an_odd_bound():
    # The panel steps odd-only ints by 2, which lands on odd values only
    # because the browser steps from ``min``.  An odd parameter with an even
    # lower bound would make every arrow click produce an even value the
    # validator always rejects, bricking that field.
    from yoto.live.params import PARAM_SPEC

    for name, spec in PARAM_SPEC.items():
        if spec.odd:
            assert spec.lo is not None and spec.lo % 2 == 1, (
                f"{name} is odd-only but its lower bound {spec.lo} is even; "
                "the panel's step-by-2 would land on even values"
            )


def test_panel_is_patched_in_place_not_rebuilt_every_poll():
    # Rebuilding the rows on every poll made the post-rejection resync a
    # no-op whenever the offending field kept focus (so a value the server
    # refused stayed on screen), froze every other field behind one parked
    # cursor, and churned one input and one closure per parameter per
    # second.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    assert "host.innerHTML" not in js, "the params panel is still rebuilt"
    assert "paramInputs" in js
    assert "document.activeElement" in js


def test_an_unusable_number_field_is_restored_instead_of_submitted():
    # ``Number("")`` is 0 and 0 is in range for most knobs, so an emptied
    # ``conf`` would be accepted with a 200 and YOLO would return every
    # box; nothing may be sent for an empty or invalid field.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    assert "function usableNumber" in js
    assert 'input.value !== ""' in js
    assert "v.badInput" in js
    assert "v.rangeOverflow" in js and "v.rangeUnderflow" in js
    # A step mismatch must NOT block a submit: `step` sizes the arrows,
    # and a preset can legitimately hold 0.125 under a 0.01 step. The
    # server still validates ranges and odd-only values.
    assert "stepMismatch" not in js


def test_view_route_round_trips_the_overlay_toggles():
    # Display-only switches, so they must reach the view sink and come
    # back on the next read — the page reflects them from the response.
    client, _, view = _client()
    body = client.get("/api/view").json()
    assert body["show_yolo"] is False and body["show_quads"] is False
    assert body["show_ids"] is True
    r = client.put("/api/view", json={"show_yolo": True, "show_ids": False})
    assert r.status_code == 200
    assert view.show_yolo is True and view.show_ids is False
    assert view.show_quads is False, "an untouched layer must not change"
    assert r.json()["show_yolo"] is True
    assert client.get("/api/view").json()["show_ids"] is False


def test_silence_ids_is_a_live_knob_the_panel_can_render():
    # The knob for a tag that fell off an ant mid-run. It has to be
    # tier 1 (no restart) and its kind has to be one the panel renders.
    client, manager, _ = _client()
    definition = client.get("/api/params").json()["params"]["silence_ids"]
    assert definition["tier"] == 1 and definition["editable"] is True
    assert definition["kind"] == "list"
    r = client.put("/api/params", json={"silence_ids": [45, 12, 12]})
    assert r.status_code == 200
    # De-duplicated and sorted, so the change log records a real change
    # rather than a reordering.
    assert r.json()["params"]["silence_ids"]["value"] == [12, 45]
    assert list(manager.params.snapshot().silence_ids) == [12, 45]


def test_silence_ids_rejects_things_that_are_not_tag_ids():
    client, manager, _ = _client()
    for bad in ([-1], [1.5], ["12"], [True], "12", 12):
        r = client.put("/api/params", json={"silence_ids": bad})
        assert r.status_code == 422, f"{bad!r} was accepted"
    assert manager.params.snapshot().silence_ids is None


def test_number_fields_do_not_step_by_one_across_a_zero_to_one_range():
    # `step="any"` makes both the arrows and the mouse wheel move a value
    # by 1, which is the whole scale for conf — one stray wheel tick
    # retuned a live run to 1.0 and killed decoding.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    assert "function numberStep" in js
    assert "input.step = numberStep(def)" in js
    assert 'input.step = def.kind === "int" ? (def.odd ? 2 : 1) : "any"' not in js


def test_number_fields_drop_focus_on_wheel():
    # Scrolling the panel must not retune whatever the cursor passes over.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    assert 'addEventListener("wheel"' in js and "input.blur()" in js


def test_recording_start_forwards_the_name_and_the_tracking_choice():
    # "Start recording" is about the video; whether tracking is saved
    # alongside it is a separate checkbox read at that moment.
    client, manager, _ = _client()
    seen = {}

    def restart(
        codec, *, name=None, save_tracking=True, output_dir=None, duration=None
    ):
        seen.update(codec=codec, name=name, save_tracking=save_tracking)

    manager.restart_with_recording = restart
    r = client.post(
        "/api/recording/start",
        json={"codec": "raw", "name": "df_2choice", "save_tracking": False},
    )
    assert r.status_code == 200
    assert seen == {"codec": "raw", "name": "df_2choice", "save_tracking": False}


def test_a_blank_recording_name_is_sent_as_no_name():
    # An untouched field must leave Motif's own default alone rather than
    # asking it to record to an empty name.
    client, manager, _ = _client()
    seen = {}
    manager.restart_with_recording = _capture_recording(seen)
    client.post("/api/recording/start", json={"codec": "raw", "name": "   "})
    assert seen["name"] is None


def test_start_no_longer_saves_tracking_by_default():
    # Start means "open the camera and let me tune it". Saving is a
    # property of a recording, so an omitted flag must not write a pickle.
    client, manager, _ = _client()
    r = client.post("/api/session/start", json={"source": "0"})
    assert r.status_code == 200
    assert manager.started[0].save_tracking is False


def test_the_page_offers_the_name_and_tracking_controls_with_recording():
    # The checkbox belongs with the recording buttons, not with Start.
    client, _, _ = _client()
    html = client.get("/").text
    js = client.get("/static/app.js").text
    recording_panel = html.split("<h2>Recording</h2>")[1]
    assert 'id="recording-name"' in recording_panel
    assert 'id="save-toggle"' in recording_panel
    assert 'el("recording-name").value' in js
    assert 'save_tracking: el("save-toggle").checked' in js


def test_folders_lists_only_subfolders(tmp_path):
    # The picker needs somewhere to go, not a file listing: data files in
    # the folder are nobody's business to enumerate over an unauthenticated
    # local server.
    (tmp_path / "recordings").mkdir()
    (tmp_path / "scratch").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    client, _, _ = _client()
    body = client.get("/api/folders", params={"path": str(tmp_path)}).json()
    assert body["dirs"] == ["recordings", "scratch"]
    assert body["path"] == str(tmp_path)
    assert body["parent"] == str(tmp_path.parent)
    assert body["writable"] is True


def test_folders_reports_an_unwritable_folder_rather_than_refusing(tmp_path):
    # Better to learn while choosing than when the first flush fails mid
    # recording.
    import os

    locked = tmp_path / "readonly"
    locked.mkdir()
    os.chmod(locked, 0o500)
    try:
        client, _, _ = _client()
        body = client.get("/api/folders", params={"path": str(locked)}).json()
        assert body["writable"] is False
        assert body["dirs"] == []
    finally:
        os.chmod(locked, 0o700)


def test_folders_explains_a_bad_path(tmp_path):
    client, _, _ = _client()
    missing = client.get("/api/folders", params={"path": str(tmp_path / "nope")})
    assert missing.status_code == 404
    a_file = tmp_path / "f.txt"
    a_file.write_text("x")
    not_dir = client.get("/api/folders", params={"path": str(a_file)})
    assert not_dir.status_code == 400
    assert "Not a folder" in not_dir.json()["detail"]


def test_folders_falls_back_to_a_real_starting_point():
    # An empty path must land somewhere navigable rather than erroring:
    # the picker opens with no path at all.
    client, _, _ = _client()
    body = client.get("/api/folders").json()
    assert body["path"].startswith("/")
    assert "dirs" in body


def test_the_tracking_folder_lives_with_the_recording_controls():
    # It decides where the tracking data goes, so it belongs beside the
    # checkbox that decides whether there is any.
    client, _, _ = _client()
    html = client.get("/").text
    js = client.get("/static/app.js").text
    camera_panel, recording_panel = (
        html.split("<h2>Camera</h2>")[1].split("<h2>")[0],
        html.split("<h2>Recording</h2>")[1],
    )
    assert 'id="output-dir"' not in camera_panel
    assert 'id="output-dir"' in recording_panel
    assert "Tracking data folder" in recording_panel
    assert 'id="browse-btn"' in recording_panel
    assert "/api/folders" in js


def test_recording_start_forwards_the_chosen_folder():
    client, manager, _ = _client()
    seen = {}
    manager.restart_with_recording = _capture_recording(seen)
    client.post(
        "/api/recording/start", json={"codec": "raw", "output_dir": " /shared/out "}
    )
    assert seen["output_dir"] == "/shared/out"
    client.post("/api/recording/start", json={"codec": "raw", "output_dir": "  "})
    assert seen["output_dir"] is None


def test_a_failed_folder_listing_is_reported_at_the_picker():
    # The page-wide error line sits far above the button, so a failed
    # listing there reads as "the button did nothing" — which is exactly
    # how a stale server (new page, old routes) presented itself.
    client, _, _ = _client()
    js = client.get("/static/app.js").text
    assert "Could not list folders" in js
    assert "function browseTo" in js


def test_asset_urls_change_when_the_asset_changes(tmp_path, monkeypatch):
    # A tab rendering current HTML while running a cached script is the
    # worst failure this page has: the markup has a control and the stale
    # script has no handler for it, so the control does nothing and says
    # nothing. A URL that changes with the file cannot be served stale.
    import os
    import re

    from yoto.live import server

    client, _, _ = _client()
    first = re.findall(r"/static/app\.js\?v=(\d+)", client.get("/").text)
    assert first, "app.js is referenced without a version stamp"

    js = server._STATIC / "app.js"
    original = os.stat(js)
    os.utime(js, (original.st_atime, original.st_mtime + 60))
    try:
        second = re.findall(r"/static/app\.js\?v=(\d+)", client.get("/").text)
        assert second and second != first, "the stamp did not follow the file"
    finally:
        os.utime(js, (original.st_atime, original.st_mtime))


def test_page_assets_are_served_uncached():
    client, _, _ = _client()
    for path in ("/", "/static/app.js"):
        header = client.get(path).headers.get("cache-control", "")
        assert "no-store" in header, f"{path} is cacheable: {header!r}"


def _capture_recording(seen: dict):
    """Stand in for ``restart_with_recording``, recording its arguments.

    Takes ``**kwargs`` on purpose: the real method has gained three
    arguments in as many changes, and a stub with a fixed signature
    turns a route defect into a TypeError the route then reports as a
    400 — a passing test for broken behaviour.
    """

    def restart(codec, **kwargs):
        seen.update(codec=codec, **kwargs)

    return restart


def _loopback_client(manager=None):
    """A client the server will treat as sitting at the yoto machine."""
    from yoto.live import server

    manager = manager or _FakeManager()
    app = server.build_app(manager, ViewSink(), probe_webcams=False)
    return TestClient(app, client=("127.0.0.1", 45678)), manager


def test_the_folder_dialog_returns_what_the_desktop_chose(monkeypatch):
    from yoto.live import folder_dialog

    monkeypatch.setattr(folder_dialog, "choose_folder", lambda initial=None: "/picked")
    client, _ = _loopback_client()
    body = client.post("/api/folders/dialog", json={}).json()
    assert body == {"path": "/picked", "cancelled": False}


def test_a_cancelled_dialog_says_so_rather_than_failing(monkeypatch):
    from yoto.live import folder_dialog

    monkeypatch.setattr(folder_dialog, "choose_folder", lambda initial=None: None)
    client, _ = _loopback_client()
    body = client.post("/api/folders/dialog", json={}).json()
    assert body["cancelled"] is True and body["path"] is None


def test_no_desktop_tells_the_page_to_list_folders_itself(monkeypatch):
    from yoto.live import folder_dialog

    def unavailable(initial=None):
        raise RuntimeError("This machine has no desktop to show a folder dialog on.")

    monkeypatch.setattr(folder_dialog, "choose_folder", unavailable)
    client, _ = _loopback_client()
    r = client.post("/api/folders/dialog", json={})
    assert r.status_code == 409
    assert "no desktop" in r.json()["detail"]


def test_a_remote_browser_is_not_offered_a_dialog_it_cannot_see(monkeypatch):
    # The window opens on the server's screen. Opening one for a browser
    # on another machine would block a request on a dialog nobody is
    # looking at, so the page is told to list folders instead.
    from yoto.live import folder_dialog

    opened = []
    monkeypatch.setattr(
        folder_dialog,
        "choose_folder",
        lambda initial=None: opened.append(initial) or "/picked",
    )
    client, _, _ = _client()  # the default TestClient host is not loopback
    r = client.post("/api/folders/dialog", json={})
    assert r.status_code == 409
    assert "not the one you are browsing from" in r.json()["detail"]
    assert opened == [], "a dialog was opened for a remote browser"


def test_the_dialog_opens_where_the_field_points(monkeypatch):
    from yoto.live import folder_dialog

    seen = {}
    monkeypatch.setattr(
        folder_dialog,
        "choose_folder",
        lambda initial=None: seen.setdefault("initial", initial) or "/picked",
    )
    client, _ = _loopback_client()
    client.post("/api/folders/dialog", json={"path": "/media/data"})
    assert seen["initial"] == "/media/data"


def test_a_recording_duration_reaches_motif_as_seconds():
    # Set in hh:mm:ss because that is how an experiment is planned, and
    # enforced by Motif because yoto never stops a recording itself.
    client, manager, _ = _client()
    seen = {}
    manager.restart_with_recording = _capture_recording(seen)
    client.post("/api/recording/start", json={"codec": "raw", "duration": "01:30:00"})
    assert seen["duration"] == 5400
    client.post("/api/recording/start", json={"codec": "raw", "duration": "  "})
    assert seen["duration"] is None


def test_a_mistyped_duration_is_refused_before_anything_records():
    client, manager, _ = _client()
    r = client.post(
        "/api/recording/start", json={"codec": "raw", "duration": "1:99:00"}
    )
    assert r.status_code == 422
    assert "hh:mm:ss" in r.json()["detail"]
    assert manager.restarted == [], "a recording started despite a bad duration"


def test_the_page_offers_a_duration_field():
    client, _, _ = _client()
    recording_panel = client.get("/").text.split("<h2>Recording</h2>")[1]
    assert 'id="recording-duration"' in recording_panel
    assert "hh:mm:ss" in recording_panel
    js = client.get("/static/app.js").text
    assert 'duration: el("recording-duration").value.trim() || null' in js


def test_the_browser_start_never_starts_a_recording_of_its_own():
    # The page has a Start Recording control. Inheriting
    # --start-recording here would make Start begin a recording nobody
    # asked that button for — including the monitor view restored after
    # Stop Recording.
    client, manager, _ = _client()
    client.post("/api/session/start", json={"source": "0"})
    assert manager.started[0].start_recording is False


def test_the_ir_preset_applies_in_full():
    # A preset applied in part is worse than one refused: the operator
    # would believe they were in IR mode with some of the enhancement
    # chain still on daylight settings.
    from yoto.apriltag_presets import load_preset

    client, manager, _ = _client()
    r = client.post("/api/params/preset", json={"name": "ir"})
    assert r.status_code == 200, r.json()
    body = r.json()
    expected = {k for k in load_preset("ir") if not k.startswith("_")}
    assert set(body["applied"]) == expected, "the preset was applied in part"
    for key, value in load_preset("ir").items():
        if key.startswith("_"):
            continue
        assert body["params"][key]["value"] == value, key
    assert manager.rebuild_requests == 1, "tier-2 keys changed but no rebuild"


def test_a_preset_naming_an_unknown_parameter_is_refused_whole():
    client, manager, _ = _client()
    before = manager.params.snapshot().conf
    from yoto.live import server

    original = server.load_preset if hasattr(server, "load_preset") else None
    assert original is None  # imported inside the route, so patch the source
    import yoto.apriltag_presets as presets

    saved = presets.load_preset
    presets.load_preset = lambda name: {"conf": 0.9, "no_such_knob": 1}
    try:
        r = client.post("/api/params/preset", json={"name": "made-up"})
    finally:
        presets.load_preset = saved
    assert r.status_code == 422
    assert "no_such_knob" in r.json()["detail"]
    assert manager.params.snapshot().conf == before, "applied part of a bad preset"


def test_a_preset_cannot_be_applied_to_a_locked_session():
    client, manager, _ = _client()
    manager.params.lock()
    r = client.post("/api/params/preset", json={"name": "ir"})
    assert r.status_code == 409


def test_the_page_offers_a_button_for_every_preset():
    client, _, _ = _client()
    html = client.get("/").text
    js = client.get("/static/app.js").text
    assert 'id="preset-buttons"' in html
    assert "/api/params/presets" in js and "/api/params/preset" in js
    # Rendered from the list, not hardcoded, so a new preset needs no
    # page change.
    assert '"ir"' not in js, "the preset name is hardcoded in the page"


def test_default_mode_undoes_ir_mode_completely():
    # Leaving IR mode must not leave part of the chain in IR: the keys
    # the shipped pipeline never mentions are exactly the ones that used
    # to survive a reset.
    client, _, _ = _client()
    before = client.get("/api/params").json()["params"]
    client.post("/api/params/preset", json={"name": "ir"})
    after_ir = client.get("/api/params").json()["params"]
    assert after_ir["tone_map"]["value"] == "sqrt"
    assert after_ir["upscale"]["value"] == 1.5

    r = client.post("/api/params/preset", json={"name": "default"})
    assert r.status_code == 200
    after = r.json()["params"]
    assert after["tone_map"]["value"] == "none"
    assert after["upscale"]["value"] == 1.0
    # And the YOLO settings the operator chose are where they were.
    for name in ("conf", "iou", "pad_ratio", "max_tag_id"):
        assert after[name]["value"] == before[name]["value"], name


def test_default_is_offered_first_and_is_not_a_file():
    client, _, _ = _client()
    assert client.get("/api/params/presets").json()["presets"][0] == "default"


class _StubAlert:
    """Duck-typed AlertController: records calls, refuses what it is told to."""

    def __init__(self):
        self.calls = []
        self.zone = None

    def describe(self):
        return {"state": "armed", "calls": len(self.calls)}

    def update(self, changes):
        if "dwell_s" in changes and changes["dwell_s"] < 0:
            raise ValueError("dwell_s must be positive")
        self.calls.append(("update", changes))

    def set_zone(self, zone):
        if zone is not None and zone.get("shape") == "blob":
            raise ValueError("unknown shape 'blob'")
        self.calls.append(("zone", zone))

    def rearm(self):
        self.calls.append(("rearm",))

    def save(self, path):
        self.calls.append(("save", path))

    def load(self, path):
        if path.endswith("other.json"):
            raise ValueError("drawn on a 100x100 image, this camera is 200x200")
        self.calls.append(("load", path))


def _alert_client():
    from yoto.live import server

    alert = _StubAlert()
    app = server.build_app(_FakeManager(), ViewSink(), probe_webcams=False, alert=alert)
    return TestClient(app), alert


def test_alert_endpoints_reach_the_controller():
    client, alert = _alert_client()
    assert client.get("/api/alert").json()["state"] == "armed"
    assert client.put("/api/alert", json={"dwell_s": 3.0}).status_code == 200
    zone = {"shape": "rect", "points": [[0, 0], [10, 10]]}
    assert client.put("/api/alert/zone", json={"zone": zone}).status_code == 200
    assert client.put("/api/alert/zone", json={"zone": None}).status_code == 200
    assert client.post("/api/alert/rearm").status_code == 200
    assert client.post("/api/alert/save", json={"path": "/x/a.json"}).status_code == 200
    assert client.post("/api/alert/load", json={"path": "/x/a.json"}).status_code == 200
    assert alert.calls == [
        ("update", {"dwell_s": 3.0}),
        ("zone", zone),
        ("zone", None),
        ("rearm",),
        ("save", "/x/a.json"),
        ("load", "/x/a.json"),
    ]


def test_alert_refusals_are_400_with_the_reason():
    client, _ = _alert_client()
    r = client.put("/api/alert/zone", json={"zone": {"shape": "blob", "points": []}})
    assert r.status_code == 400 and "blob" in r.json()["detail"]
    r = client.post("/api/alert/load", json={"path": "/x/other.json"})
    assert r.status_code == 400 and "100x100" in r.json()["detail"]
    r = client.put("/api/alert", json={"dwell_s": -1})
    assert r.status_code == 400


def test_alert_endpoints_404_without_a_controller():
    client, _, _ = _client()
    assert client.get("/api/alert").status_code == 404


def test_params_file_save_then_load_round_trips(tmp_path):
    client, manager, _ = _client()
    client.put("/api/params", json={"conf": 0.3, "tag_family": "tag25h9"})
    path = str(tmp_path / "p.json")
    r = client.post("/api/params/save", json={"path": path})
    assert r.status_code == 200 and r.json()["saved"] == path
    client.put("/api/params", json={"conf": 0.5, "tag_family": "tag36ARTag"})
    before = manager.rebuild_requests
    r = client.post("/api/params/load", json={"path": path})
    assert r.status_code == 200, r.text
    assert r.json()["notes"] == []
    assert manager.params.snapshot().conf == 0.3
    assert manager.params.tag_family == "tag25h9"
    assert manager.rebuild_requests == before + 1


def test_params_file_load_errors_map_to_statuses(tmp_path):
    client, manager, _ = _client()
    r = client.post("/api/params/load", json={"path": str(tmp_path / "none.json")})
    assert r.status_code == 400
    bad = tmp_path / "bad.json"
    bad.write_text('{"conf": 5.0}')
    r = client.post("/api/params/load", json={"path": str(bad)})
    assert r.status_code == 422
    good = tmp_path / "good.json"
    good.write_text('{"conf": 0.2}')
    manager.params.lock()
    r = client.post("/api/params/load", json={"path": str(good)})
    assert r.status_code == 409


def test_the_file_dialog_passes_mode_and_answers_with_the_path(monkeypatch):
    from yoto.live import folder_dialog

    calls = []

    def choose(initial, *, save, title):
        calls.append((initial, save, title))
        return "/picked.json"

    monkeypatch.setattr(folder_dialog, "choose_file", choose)
    client, _ = _loopback_client()
    body = client.post(
        "/api/files/dialog", json={"path": "/a.json", "mode": "open", "title": "T"}
    ).json()
    assert body == {"path": "/picked.json", "cancelled": False}
    assert calls == [("/a.json", False, "T")]


def test_the_file_dialog_refuses_a_remote_browser():
    client, _, _ = _client()
    r = client.post("/api/files/dialog", json={"mode": "save"})
    assert r.status_code == 409 and "type the path" in r.json()["detail"]


# -- tag classifier and number of tags ----------------------------------------


class _TagManager(_FakeManager):
    def __init__(self, running=True, admitted=(126,)):
        super().__init__(running=running)
        self.admitted = set(admitted)
        self._status = self._status._replace(
            classifier={
                "n": 2000,
                "same": 0.998,
                "other": 0.0013,
                "cutoff": 0.509,
                "family_ok": True,
                "device": "GPU",
            },
            tags={
                "seen": 26,
                "nb_tags": 40,
                "missing": [12],
                "admitted": [{"tag_id": 126, "reads": 52}],
            },
        )

    def remove_admitted(self, tag_id):
        if not self._status.running:
            return None
        if tag_id in self.admitted:
            self.admitted.discard(tag_id)
            return True
        return False


def test_status_carries_classifier_and_tags():
    client, _, _ = _client(_TagManager())
    body = client.get("/api/status").json()
    assert body["classifier"]["other"] == 0.0013
    assert body["tags"]["seen"] == 26 and body["tags"]["missing"] == [12]


def test_remove_admitted_tag():
    client, manager, _ = _client(_TagManager())
    r = client.post("/api/track/admitted/remove", json={"tag_id": 126})
    assert r.status_code == 200 and 126 not in manager.admitted
    r = client.post("/api/track/admitted/remove", json={"tag_id": 5})
    assert r.status_code == 404
    idle, _m, _v = _client(_TagManager(running=False))
    assert (
        idle.post("/api/track/admitted/remove", json={"tag_id": 126}).status_code == 409
    )


# -- tracking area, several alert zones, hub mode ---------------------------


def _real_alert_client(**kw):
    from yoto.live import server
    from yoto.live.alert import AlertController

    alert = AlertController("/nonexistent")
    view = ViewSink()
    app = server.build_app(_FakeManager(), view, probe_webcams=False, alert=alert, **kw)
    return TestClient(app), alert, view


AREA = {"shape": "rect", "points": [[0, 0], [100, 100]]}
ZA = {"shape": "rect", "points": [[10, 10], [20, 20]]}
ZB = {"shape": "rect", "points": [[50, 50], [60, 60]]}


def test_area_and_zones_routes(tmp_path):
    client, alert, _ = _real_alert_client()
    assert (
        client.put("/api/area/zone", json={"zone": AREA}).json()["track_zone"] == AREA
    )
    body = client.put("/api/alert/zones", json={"zones": [ZA, ZB]}).json()
    assert body["zones"] == [ZA, ZB]
    out = {"shape": "rect", "points": [[90, 90], [200, 200]]}
    r = client.put("/api/alert/zones", json={"zones": [ZA, out]})
    assert r.status_code == 400 and "inside the tracking area" in r.json()["detail"]
    p = str(tmp_path / "area.json")
    assert client.post("/api/area/save", json={"path": p}).status_code == 200
    client.put("/api/alert/zones", json={"zones": []})
    client.put("/api/area/zone", json={"zone": None})
    assert client.post("/api/area/load", json={"path": p}).json()["track_zone"] == AREA


def test_delete_one_alert_zone_route():
    client, alert, _ = _real_alert_client()
    client.put("/api/alert/zones", json={"zones": [ZA, ZB]})
    assert client.delete("/api/alert/zones/0").json()["zones"] == [ZB]
    r = client.delete("/api/alert/zones/3")
    assert r.status_code == 400 and "no alert zone 3" in r.json()["detail"]


def test_old_single_zone_route_still_works():
    client, _, _ = _real_alert_client()
    assert client.put("/api/alert/zone", json={"zone": ZA}).json()["zones"] == [ZA]


def test_view_highlight_zone_set_and_cleared():
    client, _, view = _real_alert_client()
    client.put("/api/view", json={"highlight_zone": 1})
    assert view.highlight_zone == 1
    client.put("/api/view", json={"scale": 2})
    assert view.highlight_zone == 1  # not named: unchanged
    client.put("/api/view", json={"highlight_zone": None})
    assert view.highlight_zone is None


def test_status_says_when_started_by_the_hub():
    client, _, _ = _real_alert_client(hub_child=True, camera="CAM7")
    st = client.get("/api/status").json()
    assert st["hub_child"] is True and st["camera"] == "CAM7"
    alone, _, _ = _real_alert_client()
    assert alone.get("/api/status").json()["hub_child"] is False


def test_logo_is_served():
    client, _, _ = _real_alert_client()
    r = client.get("/logo.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_logo_falls_back_to_docs_assets_in_a_source_checkout():
    from yoto.live import server

    # No copy in the package: the one logo lives in docs/assets.
    assert not (server._STATIC / "yoto-logo.png").exists()
    assert server.logo_path().name == "YOTO-LOGO.png"
    assert server.logo_path().is_file()
