"""Tests for the live parameter file (save every knob, load it back)."""

from __future__ import annotations

import json
import math

import pytest

from yoto.exceptions import ParamValidationError
from yoto.live.paramfile import read_params_file, save_params_file
from yoto.live.params import PARAM_SPEC, LiveParams


def _params(**kw):
    base = dict(
        conf=0.1,
        iou=0.4,
        pad_ratio=0.34,
        max_offset_ratio=0.6,
        max_tag_id=239,
        silence_ids=None,
        tag_family="tag36ARTag",
        yolo_weights="/w/a.pt",
    )
    base.update(kw)
    return LiveParams({"decimate": 1.5, "blur": 0.2, "use_unsharp": True}, **base)


def test_save_writes_every_parameter(tmp_path):
    p = _params()
    p.update({"tag_family": "tag25h9", "conf": 0.3, "silence_ids": [4, 2]})
    path = save_params_file(p, str(tmp_path / "sub" / "p.json"))
    data = json.loads(open(path).read())
    assert data["version"] == 1 and "saved_utc" in data
    from yoto.detection import _build_apriltag_params_simple

    full = _params(**{})
    full._apriltag = dict(_build_apriltag_params_simple())
    assert set(full.values()) == set(PARAM_SPEC)
    assert None not in [
        v for k, v in data["params"].items() if k not in ("max_offset_ratio", "nb_tags")
    ]
    assert data["params"]["tag_family"] == "tag25h9"
    assert data["params"]["conf"] == 0.3
    assert data["params"]["silence_ids"] == [2, 4]
    assert data["params"]["yolo_weights"] == "/w/a.pt"


def test_a_saved_file_round_trips_into_a_fresh_session(tmp_path):
    p = _params(max_offset_ratio=math.inf)
    p.update({"tag_family": "tag36h11", "max_tag_id": 500, "decimate": 2.0})
    path = save_params_file(p, str(tmp_path / "p.json"))

    q = _params()
    rebuild, notes = q.load_values(read_params_file(path))
    assert rebuild is True
    assert q.values() == {**p.values(), "yolo_weights": "/w/a.pt"}
    # A ceiling saved with the family is kept, not reset to the default.
    assert q.snapshot().max_tag_id == 500
    assert q.snapshot().max_offset_ratio == math.inf
    assert notes == []


def test_different_weights_are_named_not_applied(tmp_path):
    p = _params(yolo_weights="/w/b.pt")
    p.update({"conf": 0.5})
    path = save_params_file(p, str(tmp_path / "p.json"))
    q = _params()
    _, notes = q.load_values(read_params_file(path))
    assert q.snapshot().conf == 0.5
    assert q.values()["yolo_weights"] == "/w/a.pt"
    assert len(notes) == 1 and "/w/b.pt" in notes[0]


def test_an_unknown_or_bad_value_refuses_the_whole_file():
    q = _params()
    with pytest.raises(ParamValidationError):
        q.load_values({"conf": 0.5, "nonsense": 1})
    with pytest.raises(ParamValidationError):
        q.load_values({"conf": 0.5, "tag_family": "tag99"})
    assert q.snapshot().conf == 0.1 and q.tag_family == "tag36ARTag"


def test_a_flat_preset_file_reads_too(tmp_path):
    f = tmp_path / "ir.json"
    f.write_text(json.dumps({"_description": "x", "decimate": 2.0, "blur": 1.0}))
    assert read_params_file(str(f)) == {"decimate": 2.0, "blur": 1.0}
    f.write_text(json.dumps({"score": 0.9, "params": {"decimate": 3.0}}))
    assert read_params_file(str(f)) == {"decimate": 3.0}


def test_a_bad_or_newer_file_is_refused(tmp_path):
    f = tmp_path / "p.json"
    f.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        read_params_file(str(f))
    f.write_text("[1, 2]")
    with pytest.raises(ValueError):
        read_params_file(str(f))
    f.write_text(json.dumps({"version": 99, "params": {}}))
    with pytest.raises(ValueError, match="newer"):
        read_params_file(str(f))


def test_home_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    save_params_file(_params(), "~/p.json")
    assert (tmp_path / "p.json").exists()
    assert read_params_file("~/p.json")["tag_family"] == "tag36ARTag"
