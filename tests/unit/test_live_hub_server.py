"""The hub's web API, with a fake hub and fake discovery."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from yoto.live import hub_server
from yoto.live.discovery import DiscoveredSource

_STATIC = Path(hub_server.__file__).parent / "static"


class FakeChild:
    def __init__(self, serial, port):
        self.serial, self.port = serial, port
        self.url = f"http://127.0.0.1:{port}"


class FakeHub:
    def __init__(self):
        self.kids = {}
        self.calls = []
        self.rec = set()

    def children(self):
        return dict(self.kids)

    def connect(self, source):
        serial = source.rsplit("/", 1)[-1]
        if serial in self.kids:
            raise ValueError(f"camera {serial} is already connected")
        self.kids[serial] = FakeChild(serial, 8100 + len(self.kids))
        return self.kids[serial]

    def disconnect(self, serial, force=False):
        if serial in self.rec and not force:
            raise ValueError(f"camera {serial} is recording: stop it first")
        del self.kids[serial]

    def alive(self, serial):
        return serial in self.kids

    def state(self, serial):
        return "running" if serial in self.kids else "stopped"

    def call(self, serial, method, path, body=None):
        self.calls.append((serial, method, path, body))
        if path == "/api/status":
            return {
                "running": True,
                "capture_fps": 10.0,
                "processed_fps": 9.0 if serial == "B" else 10.0,
                "dropped": 3,
                "stalled": False,
                "tag_count": 24,
                "still_recording": "x" if serial in self.rec else None,
                "output_pkl": "/rec/x.pkl",
            }
        if path == "/api/alert":
            return {"state": "armed", "zones": [{}]}
        return {"ok": True}

    def broadcast(self, method, path, body=None):
        out = {}
        for s in sorted(self.kids):
            if path == "/api/recording/start":
                self.rec.add(s)
            if path == "/api/recording/stop":
                self.rec.discard(s)
            out[s] = self.call(s, method, path, body)
        return out


def _discover():
    return [
        DiscoveredSource("motif", "motif://localhost/A", "localhost / A", "", True),
        DiscoveredSource("motif", "motif://localhost/B", "localhost / B", "", True),
        DiscoveredSource("webcam", "webcam://0", "cam 0", "", True),
    ]


def _client(**kw):
    hub = FakeHub()
    app = hub_server.build_hub_app(hub, discover=_discover, **kw)
    return TestClient(app), hub


def test_cameras_lists_motif_serials_only():
    client, hub = _client()
    hub.connect("motif://localhost/A")
    cams = client.get("/api/cameras").json()["cameras"]
    assert [(c["serial"], c["connected"]) for c in cams] == [("A", True), ("B", False)]
    assert cams[0]["port"] == 8100


def test_connect_and_disconnect_routes():
    client, hub = _client()
    assert client.post("/api/cameras/B/connect").status_code == 200
    assert "B" in hub.kids
    assert client.post("/api/cameras/B/connect").status_code == 400
    hub.rec.add("B")
    r = client.post("/api/cameras/B/disconnect", json={})
    assert r.status_code == 409 and "recording" in r.json()["detail"]
    r = client.post("/api/cameras/B/disconnect", json={"force": True})
    assert r.status_code == 200
    assert "B" not in hub.kids
    assert client.post("/api/cameras/Z/connect").status_code == 404


def test_record_all_names_each_camera_folder_and_forwards_settings():
    client, hub = _client()
    hub.connect("motif://localhost/A")
    hub.connect("motif://localhost/B")
    r = client.post(
        "/api/record/start",
        json={
            "filename": "colonyA",
            "duration": "00:59:00",
            "codec": "hq-fast",
            "save_tracking": True,
        },
    )
    assert r.status_code == 200
    starts = [c for c in hub.calls if c[2] == "/api/recording/start"]
    assert [c[0] for c in starts] == ["A", "B"]
    for serial, _, _, body in starts:
        assert re.fullmatch(rf"colonyA_\d{{8}}_\d{{6}}_{serial}", body["name"])
        assert body["duration"] == "00:59:00" and body["codec"] == "hq-fast"
        assert body["save_tracking"] is True
    client.post("/api/record/stop")
    assert not hub.rec


def test_load_one_parameter_file_into_every_camera():
    client, hub = _client()
    hub.connect("motif://localhost/A")
    hub.connect("motif://localhost/B")
    out = client.post("/api/params/load_all", json={"path": "/p.json"}).json()
    assert set(out["results"]) == {"A", "B"}
    loads = [c for c in hub.calls if c[2] == "/api/params/load"]
    assert [c[3] for c in loads] == [{"path": "/p.json"}] * 2


def test_monitor_reports_each_camera_and_survives_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(hub_server, "_gpu", lambda: None)
    client, hub = _client()
    hub.connect("motif://localhost/A")
    hub.connect("motif://localhost/B")
    body = client.get("/api/monitor").json()
    assert body["gpu"] is None
    assert body["ram"]["total"] > 0 and body["disk"]["free"] > 0
    rows = {c["serial"]: c for c in body["cameras"]}
    assert rows["A"]["keeps_up"] is True and rows["B"]["keeps_up"] is False
    assert rows["A"]["tracking_fps"] == 10.0 and rows["A"]["dropped"] == 3


def test_tiles_get_each_camera_status_and_alert():
    client, hub = _client()
    hub.connect("motif://localhost/A")
    tile = client.get("/api/cameras").json()["cameras"][0]
    assert tile["status"]["tag_count"] == 24
    assert tile["alert"]["state"] == "armed"


def test_the_hub_page_and_logo():
    client, _ = _client()
    html = client.get("/").text
    assert re.search(r'<img[^>]*id="logo"[^>]*src="/logo.png"', html)
    r = client.get("/logo.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    for id_ in (
        "camlist",
        "rec",
        "fname",
        "mon",
        "tiles",
        "params-all-file",
        "params-all-btn",
        "duration",
        "codec",
        "track-toggle",
    ):
        assert f'id="{id_}"' in html, id_
    assert client.get("/static/hub.js").status_code == 200


# -- the page's script, run under node -------------------------------------


_PROBE = Path(__file__).resolve().parents[1] / "js" / "hub_probe.js"
_node = shutil.which("node")


def _hub_click(control, state="idle"):
    out = subprocess.run(
        [_node, str(_PROBE), str(_STATIC), control, state],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout)
    assert result["loadError"] is None and result["clickError"] is None, result
    assert result["missing"] == [], result["missing"]
    return result


@pytest.mark.skipif(_node is None, reason="node is not installed")
def test_hub_page_record_sends_the_form():
    reqs = _hub_click("rec")["requests"]
    start = [r for r in reqs if r["url"] == "/api/record/start"]
    assert start and start[0]["body"] == {
        "filename": "colonyA",
        "duration": None,
        "codec": "hq-fast",
        "save_tracking": True,
    }


@pytest.mark.skipif(_node is None, reason="node is not installed")
def test_hub_page_record_button_stops_when_recording():
    reqs = _hub_click("rec", "recording")["requests"]
    assert any(r["url"] == "/api/record/stop" for r in reqs)


@pytest.mark.skipif(_node is None, reason="node is not installed")
def test_hub_page_loads_one_parameter_file_for_all():
    reqs = _hub_click("params-all-btn")["requests"]
    loads = [r for r in reqs if r["url"] == "/api/params/load_all"]
    assert loads and loads[0]["body"] == {"path": "/p.json"}


@pytest.mark.skipif(_node is None, reason="node is not installed")
def test_hub_page_connect_button():
    reqs = _hub_click("connect:B")["requests"]
    assert reqs[0]["url"] == "/api/cameras/B/connect" and reqs[0]["method"] == "POST"


def test_one_status_call_per_camera_per_poll():
    # A camera that hangs must cost the poll one timeout, not three.
    client, hub = _client()
    hub.connect("motif://localhost/A")
    hub.calls.clear()
    cam = client.get("/api/cameras").json()["cameras"][0]
    assert [c[2] for c in hub.calls].count("/api/status") == 1
    assert cam["state"] == "running"


def test_a_camera_that_does_not_answer_shows_starting():
    client, hub = _client()
    hub.connect("motif://localhost/A")

    def dead(*a, **k):
        raise TimeoutError("timed out")

    hub.call = dead
    cam = client.get("/api/cameras").json()["cameras"][0]
    assert cam["state"] == "starting" and cam["status"] is None


def test_a_refused_recording_stop_is_a_400_not_a_404():
    client, hub = _client()
    hub.connect("motif://localhost/A")

    def refuse(serial, force=False):
        raise ValueError("motif refused")

    hub.disconnect = refuse
    r = client.post("/api/cameras/A/disconnect", json={"force": True})
    assert r.status_code == 400 and "motif refused" in r.json()["detail"]
