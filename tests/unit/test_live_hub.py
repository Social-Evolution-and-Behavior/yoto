"""The hub's process manager, driven against a fake ``yoto live`` child."""

from __future__ import annotations

import socket
import sys
import time

import pytest

from yoto.live.hub import Hub, free_port

#: A stand-in for ``yoto live --serve``: answers the few routes the hub
#: uses and remembers whether a recording runs.
FAKE_CHILD = r"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

port = int(sys.argv[sys.argv.index("--port") + 1])
state = {"rec": None, "calls": []}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, code=200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/status":
            return self._send({"running": True, "still_recording": state["rec"],
                               "processed_fps": 8.5, "capture_fps": 8.6,
                               "calls": state["calls"]})
        self._send({"detail": "no"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        state["calls"].append([self.path, body])
        if self.path == "/api/recording/start":
            state["rec"] = body.get("name") or "rec"
        elif self.path == "/api/recording/stop":
            state["rec"] = None
        elif self.path == "/api/params/load" and body.get("path") == "/bad":
            return self._send({"detail": "cannot read /bad"}, 400)
        self._send({"ok": True})

HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


@pytest.fixture
def hub(tmp_path):
    script = tmp_path / "fake_child.py"
    script.write_text(FAKE_CHILD)
    h = Hub(
        ["--yoloweights", "/w/best.pt", "--api-key-file", "/k/keys"],
        log_dir=tmp_path / "logs",
        launcher=[sys.executable, str(script)],
    )
    yield h
    h.shutdown(stop_recordings=True)


def _ready(hub, serial, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if hub.state(serial) == "running":
            return
        time.sleep(0.05)
    raise AssertionError(f"{serial} never answered: {hub.state(serial)}")


def test_free_port_skips_a_taken_one():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        taken = s.getsockname()[1]
        assert free_port(taken, taken + 5) != taken


def test_connect_spawns_on_a_free_port(hub):
    child = hub.connect("motif://localhost/CAM1")
    _ready(hub, "CAM1")
    assert child.serial == "CAM1" and child.port >= 8100
    assert hub.call("CAM1", "GET", "/api/status")["processed_fps"] == 8.5
    with pytest.raises(ValueError, match="already connected"):
        hub.connect("motif://localhost/CAM1")


def test_the_child_command_names_key_files_never_keys(hub):
    cmd = hub.command("motif://localhost/CAM1", 8123)
    assert cmd[-2:] == ["--api-key-file", "/k/keys"]
    assert "--hub-child" in cmd and cmd[cmd.index("--port") + 1] == "8123"
    # yoto live takes its source as the positional argument
    assert cmd[len(hub.launcher)] == "motif://localhost/CAM1"
    assert "--source" not in cmd
    # the command must parse with yoto live's own parser
    from yoto import cli

    args = cli.build_parser().parse_args(["live", *cmd[len(hub.launcher) :]])
    assert args.serve is True and args.hub_child is True and args.port == 8123


def test_a_dead_child_is_reported_stopped_and_can_reconnect(hub):
    hub.connect("motif://localhost/CAM1")
    _ready(hub, "CAM1")
    hub.children()["CAM1"].proc.kill()
    hub.children()["CAM1"].proc.wait(5)
    assert hub.state("CAM1") == "stopped"
    hub.connect("motif://localhost/CAM1")
    _ready(hub, "CAM1")


def test_disconnect_refuses_while_recording_unless_forced(hub):
    hub.connect("motif://localhost/CAM1")
    _ready(hub, "CAM1")
    hub.call("CAM1", "POST", "/api/recording/start", {"name": "x"})
    with pytest.raises(ValueError, match="recording"):
        hub.disconnect("CAM1")
    hub.disconnect("CAM1", force=True)
    assert "CAM1" not in hub.children()


def test_broadcast_collects_each_answer_and_error(hub):
    for cam in ("CAM1", "CAM2"):
        hub.connect(f"motif://localhost/{cam}")
        _ready(hub, cam)
    out = hub.broadcast("POST", "/api/params/load", {"path": "/p.json"})
    assert out == {"CAM1": {"ok": True}, "CAM2": {"ok": True}}
    out = hub.broadcast("POST", "/api/params/load", {"path": "/bad"})
    assert out["CAM1"] == {"error": "cannot read /bad"}


def test_shutdown_leaves_recording_cameras_running(hub):
    for cam in ("CAM1", "CAM2"):
        hub.connect(f"motif://localhost/{cam}")
        _ready(hub, cam)
    hub.call("CAM2", "POST", "/api/recording/start", {"name": "x"})
    proc2 = hub.children()["CAM2"].proc
    proc1 = hub.children()["CAM1"].proc
    left = hub.shutdown()
    assert left == ["CAM2"]
    assert proc1.wait(5) is not None
    assert proc2.poll() is None, "a recording camera was stopped"
    proc2.kill()
    proc2.wait(5)


def test_an_unanswering_camera_counts_as_recording(hub, monkeypatch):
    # A recording camera too busy to answer within the timeout must never
    # be stopped by the hub exiting or by a plain Disconnect.
    hub.connect("motif://localhost/CAM1")
    _ready(hub, "CAM1")
    proc = hub.children()["CAM1"].proc

    def slow(*a, **k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(hub, "call", slow)
    with pytest.raises(ValueError, match="not answering"):
        hub.disconnect("CAM1")
    assert hub.shutdown() == ["CAM1"]
    assert proc.poll() is None
    monkeypatch.undo()


def test_force_disconnect_keeps_the_camera_if_its_recording_will_not_stop(
    hub, monkeypatch
):
    hub.connect("motif://localhost/CAM1")
    _ready(hub, "CAM1")
    hub.call("CAM1", "POST", "/api/recording/start", {"name": "x"})
    real = hub.call

    def failing(serial, method, path, body=None):
        if path == "/api/recording/stop":
            raise ValueError("motif refused")
        return real(serial, method, path, body)

    monkeypatch.setattr(hub, "call", failing)
    with pytest.raises(ValueError, match="motif refused"):
        hub.disconnect("CAM1", force=True)
    assert "CAM1" in hub.children()
    monkeypatch.undo()


def test_ports_are_probed_on_the_host_children_bind(tmp_path):
    h = Hub([], log_dir=tmp_path, host="0.0.0.0")
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", 8100))
        s.listen()
        assert h.pick_port() != 8100
