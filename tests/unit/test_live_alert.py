"""Tests for the alert controller and sink (fake estimator and sender)."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from yoto.live.alert import AlertController
from yoto.live.sinks import FrameResult
from yoto.live.track import Position

ZONE = {"shape": "rect", "points": [[0, 0], [100, 100]]}


class FakeSender:
    def __init__(self):
        self.sent = []
        self.started = 0
        self.reloaded = 0
        self.closed = 0
        self.pending = 0

    def start(self):
        self.started += 1

    def reload_token(self):
        self.reloaded += 1

    def send(self, channel, text):
        self.sent.append((channel, text))
        return True

    def status(self):
        return {"state": "ok", "pending": self.pending}

    def close(self, timeout=3.0):
        self.closed += 1


class FakeEstimator:
    def __init__(self, positions=None):
        self.pos = positions if positions is not None else {}

    def positions(self, now):
        if isinstance(self.pos, Exception):
            raise self.pos
        return self.pos


def frame(w=640, h=480):
    return types.SimpleNamespace(image=np.zeros((h, w, 3), np.uint8))


def result(n, t, yolo=None):
    return FrameResult(n, t, [], yolo or [])


def make(tmp_path, **kw):
    sender = FakeSender()
    c = AlertController(str(tmp_path / "tok"), sender=sender)
    c.update({"enabled": True, "channel": "#ants", "ids": "7", **kw})
    c.set_zone(ZONE)
    return c, sender


def run(sink, est, times, src="decoded"):
    est.pos = {"7": Position(50, 50, src, 0.0, True, 0.9)}
    for i, t in enumerate(times):
        r = result(i, t)
        sink.handle_frame(frame(), r)
        sink.handle(r)


def test_sink_fires_once_and_queues_message(tmp_path):
    c, sender = make(tmp_path)
    est = FakeEstimator()
    csv = tmp_path / "a.csv"
    sink = c.begin_session(replay=False, csv_path=str(csv), recording="cam0")
    sink.estimator = est
    run(sink, est, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    assert len(sender.sent) == 1
    ch, text = sender.sent[0]
    assert ch == "#ants"
    assert text.startswith("Tag 7 has been in the zone for 2.0 s — cam0 — frame 4")
    assert text.endswith("(tag read)")
    d = c.describe()
    json.dumps(d)
    assert d["state"] == "fired"
    assert d["events"][-1]["event"] == "fire"
    assert d["events"][-1]["tag"] == "7"
    assert d["image_size"] == [640, 480]
    c.end_session()
    rows = csv.read_text().splitlines()
    assert rows[0] == "utc,frame,event,tag,seconds,source,slack_queued"
    assert len(rows) == 2 and ",fire,7," in rows[1]


def test_replay_message_is_marked_and_uses_frame_time(tmp_path):
    c, sender = make(tmp_path)
    est = FakeEstimator()
    sink = c.begin_session(replay=True, csv_path=None, recording="clip.mp4")
    sink.estimator = est
    run(sink, est, [3600.0, 3600.5, 3601.0, 3601.5, 3602.0], src="yolo")
    text = sender.sent[0][1]
    assert text.startswith("[REPLAY] Tag 7")
    assert "t=01:00:02" in text and "(YOLO fill)" in text and "clip.mp4" in text
    assert c.describe()["replay"] is True


def test_disabled_alert_does_nothing(tmp_path):
    c, sender = make(tmp_path)
    c.update({"enabled": False})
    est = FakeEstimator()
    sink = c.begin_session(replay=False, csv_path=None, recording=None)
    sink.estimator = est
    run(sink, est, [0.0, 1.0, 2.0, 3.0, 4.0])
    assert sender.sent == []
    assert c.describe()["image_size"] == [640, 480]
    assert c.describe()["state"] == "off"


def test_no_channel_records_outcome(tmp_path):
    # Enabling without a channel is refused; this pins the fallback for a
    # channel that is somehow empty anyway (e.g. set before validation).
    c, sender = make(tmp_path)
    c._settings = c._settings._replace(channel="")
    est = FakeEstimator()
    sink = c.begin_session(replay=False, csv_path=None, recording=None)
    sink.estimator = est
    run(sink, est, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    assert sender.sent == []
    assert c.describe()["events"][-1]["slack"] == "no channel"


def test_save_then_load_round_trip(tmp_path):
    c, _ = make(tmp_path, ids="3, 5-6")
    c.note_image_size([640, 480])
    p = tmp_path / "z.json"
    c.save(str(p))
    text = p.read_text()
    assert "xoxb" not in text and "token" not in text
    data = json.loads(text)
    assert data["version"] == 1 and data["image_size"] == [640, 480]
    c2, _ = make(tmp_path)
    c2.set_zone(None)
    c2.update({"ids": "", "channel": "#other"})
    c2.load(str(p))
    d = c2.describe()
    assert d["zone"] == ZONE
    assert c2.zone is not None and c2.zone.shape == "rect"
    assert d["settings"]["channel"] == "#ants"
    assert d["settings"]["ids"] == "3,5,6"
    assert d["image_size"] == [640, 480]


def test_load_refuses_other_image_size(tmp_path):
    c, _ = make(tmp_path)
    c.note_image_size([640, 480])
    p = tmp_path / "z.json"
    c.save(str(p))
    d = json.loads(p.read_text())
    d["image_size"] = [1920, 1080]
    d["zone"] = {"shape": "rect", "points": [[1, 1], [2, 2]]}
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        c.load(str(p))
    assert c.describe()["zone"] == ZONE


def test_sink_handle_never_raises_and_self_disables_after_50_errors(tmp_path):
    c, sender = make(tmp_path)
    est = FakeEstimator(RuntimeError("boom"))
    sink = c.begin_session(replay=False, csv_path=None, recording=None)
    sink.estimator = est
    for i in range(60):
        sink.handle(result(i, i * 0.1))
    assert c.describe()["state"] == "disabled"
    assert sender.sent == []


def test_update_rejects_bad_ids_and_keeps_old_settings(tmp_path):
    c, _ = make(tmp_path)
    with pytest.raises(ValueError):
        c.update({"ids": "abc", "dwell_s": 5})
    s = c.describe()["settings"]
    assert s["ids"] == "7" and s["dwell_s"] == 2.0


def test_enable_starts_then_reloads_and_rearms(tmp_path):
    sender = FakeSender()
    c = AlertController(str(tmp_path / "tok"), sender=sender)
    c.update({"enabled": True, "channel": "#a"})
    assert sender.started == 1 and sender.reloaded == 0
    c.update({"enabled": False})
    c.update({"enabled": True})
    assert sender.started == 1 and sender.reloaded == 1


def test_image_size_change_clears_zone_and_end_session_drains(tmp_path):
    c, sender = make(tmp_path)
    est = FakeEstimator()
    sink = c.begin_session(replay=False, csv_path=None, recording=None)
    sink.estimator = est
    sink.handle_frame(frame(), result(0, 0.0))
    c.end_session()
    sink2 = c.begin_session(replay=False, csv_path=None, recording=None)
    sink2.handle_frame(frame(320, 240), result(0, 0.0))
    d = c.describe()
    assert d["zone"] is None and d["image_size"] == [320, 240]
    assert d["events"][-1]["event"] == "notice"
    assert d["events"][-1]["message"] == "zone cleared: image size changed"
    assert c.zone is None
    c.end_session()
    assert sender.closed == 0
    c.shutdown()
    assert sender.closed == 1


def test_save_and_load_expand_home(tmp_path, monkeypatch):
    from yoto.live.alert import AlertController

    monkeypatch.setenv("HOME", str(tmp_path))
    c = AlertController(str(tmp_path / "token"), sender=FakeSender())
    c.set_zone({"shape": "rect", "points": [[0, 0], [5, 5]]})
    c.save("~/zone.json")
    assert (tmp_path / "zone.json").exists()
    c.load("~/zone.json")


def test_enabling_without_a_channel_is_refused():
    from yoto.live.alert import AlertController

    c = AlertController("/nonexistent", sender=FakeSender())
    assert c.describe()["settings"]["channel"] == "#yoto-alerts"
    c.update({"channel": ""})
    with pytest.raises(ValueError, match="channel"):
        c.update({"enabled": True})
    c.update({"enabled": True, "channel": "#a"})
    assert c.describe()["settings"]["enabled"] is True


def test_a_new_session_rearms_and_rechecks_the_token(tmp_path):
    from yoto.live.alert import AlertController

    sender = FakeSender()
    c = AlertController(str(tmp_path / "token"), sender=sender)
    c.update({"enabled": True, "channel": "#a"})
    c._dwell.armed = False  # as after a fire in the previous session
    reloads = sender.reloaded
    c.begin_session(replay=False, csv_path=None, recording="r").close()
    assert c.describe()["state"] == "armed"
    assert sender.reloaded == reloads + 1


def test_sink_close_is_idempotent(tmp_path):
    from yoto.live.alert import AlertController

    c = AlertController(str(tmp_path / "token"), sender=FakeSender())
    sink = c.begin_session(replay=False, csv_path=None, recording="r")
    calls = []
    c.end_session = lambda: calls.append(1)  # type: ignore[method-assign]
    sink.close()
    sink.close()
    assert calls == [1]


def test_rows_without_coordinates_are_ignored():
    from yoto.live.alert import _box_conf
    from yoto.live.zone import Zone

    zone = Zone.from_dict({"shape": "rect", "points": [[0, 0], [5, 5]]})
    assert _box_conf({"confidence": 0.9}, zone) is None


def test_slack_text_classifier(tmp_path):
    c, sender = make(tmp_path)
    est = FakeEstimator()
    csv = tmp_path / "c.csv"
    sink = c.begin_session(replay=False, csv_path=str(csv), recording="cam0")
    sink.estimator = est
    run(sink, est, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5], src="classified")
    assert sender.sent[0][1].endswith("(read by classifier)")
    c.end_session()
    assert ",classified," in csv.read_text().splitlines()[1]


# -- tracking area and several alert zones ---------------------------------

AREA = {"shape": "rect", "points": [[0, 0], [400, 400]]}
Z2 = {"shape": "rect", "points": [[200, 200], [300, 300]]}


def test_zones_any_part_counts(tmp_path):
    c, sender = make(tmp_path)
    c.set_zones([ZONE, Z2])
    sink = c.begin_session(replay=False, csv_path=None, recording="r", estimator=None)
    est = FakeEstimator({"7": Position(250, 250, "decoded", 0.0, True, 0.9)})
    sink.estimator = est
    for i, t in enumerate([0.0, 0.5, 1.0, 1.5, 2.0, 2.5]):
        r = result(i, t)
        sink.handle_frame(frame(), r)
        sink.handle(r)
    assert len(sender.sent) == 1
    assert [z["points"] for z in c.describe()["zones"]] == [
        ZONE["points"],
        Z2["points"],
    ]


def test_area_refuses_zone_outside(tmp_path):
    c, _ = make(tmp_path)
    c.set_zones([Z2])
    with pytest.raises(ValueError, match="clear or redraw"):
        c.set_track_zone({"shape": "rect", "points": [[0, 0], [150, 150]]})
    c.set_track_zone(AREA)
    with pytest.raises(ValueError, match="inside the tracking area"):
        c.set_zones([Z2, {"shape": "rect", "points": [[350, 350], [500, 500]]}])
    assert c.describe()["track_zone"] == AREA
    c.set_track_zone(None)
    assert len(c.describe()["zones"]) == 1


def test_remove_one_zone(tmp_path):
    c, _ = make(tmp_path)
    c.set_zones([ZONE, Z2])
    c.remove_zone(0)
    assert c.describe()["zones"] == [Z2]
    with pytest.raises(ValueError, match="no alert zone 5"):
        c.remove_zone(5)
    c.remove_zone(0)
    assert c.describe()["zones"] == [] and c.zones is None


def test_zones_file_and_legacy_zone_file(tmp_path):
    c, _ = make(tmp_path)
    c.set_zones([ZONE, Z2])
    p = tmp_path / "z.json"
    c.save(str(p))
    assert len(json.loads(p.read_text())["zones"]) == 2
    c2, _ = make(tmp_path)
    c2.load(str(p))
    assert c2.describe()["zones"] == [ZONE, Z2]
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"version": 1, "zone": Z2, "settings": {}}))
    c2.load(str(old))
    assert c2.describe()["zones"] == [Z2]


def test_track_area_file_round_trip_and_lehnsherr_format(tmp_path):
    c, _ = make(tmp_path)
    c.note_image_size([640, 480])
    c.set_track_zone(AREA)
    p = tmp_path / "roi.json"
    c.save_track_zone(str(p))
    data = json.loads(p.read_text())
    assert data["kind"] == "tracking area" and data["zone"] == AREA
    c2, _ = make(tmp_path)
    c2.set_zones(None)
    c2.load_track_zone(str(p))
    assert c2.describe()["track_zone"] == AREA
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": 1, "zone": AREA}))
    with pytest.raises(ValueError, match="not a tracking area"):
        c2.load_track_zone(str(bad))


def test_image_size_change_clears_area_too(tmp_path):
    c, _ = make(tmp_path)
    c.note_image_size([640, 480])
    c.set_track_zone(AREA)
    c.note_image_size([800, 600])
    assert c.track_zone is None and c.zones is None
