"""Tests for the Motif client helpers used by ``yoto live``."""

from __future__ import annotations

import os

import pytest

from yoto.exceptions import LiveSessionError
from yoto.live import motif

# --------------------------------------------------------------------------
# resolve_api_key
# --------------------------------------------------------------------------


def test_resolve_api_key_prefers_env(monkeypatch, tmp_path):
    key_file = tmp_path / "config.txt"
    key_file.write_text("os-motif05 fromfile\n")
    monkeypatch.setenv("MOTIF_API_KEY", "fromenv")
    assert motif.resolve_api_key("os-motif05", str(key_file)) == "fromenv"


def test_resolve_api_key_reads_matching_host(monkeypatch, tmp_path):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    key_file = tmp_path / "config.txt"
    key_file.write_text("os-motif01 aaa\nos-motif05 bbb\n")
    assert motif.resolve_api_key("os-motif05", str(key_file)) == "bbb"


def test_resolve_api_key_unknown_host_lists_paths_tried(monkeypatch, tmp_path):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    key_file = tmp_path / "config.txt"
    key_file.write_text("os-motif01 aaa\n")
    with pytest.raises(LiveSessionError) as exc:
        motif.resolve_api_key("os-motif99", str(key_file))
    assert str(key_file) in str(exc.value)
    # The error must not leak a key that *was* found for another host.
    assert "aaa" not in str(exc.value)


# --------------------------------------------------------------------------
# recording helpers
# --------------------------------------------------------------------------


class _StubApi:
    """Minimal stand-in for motifapi.MotifApi."""

    def __init__(self, filenames):
        # filenames is consumed one entry per camera/<serial> call
        self._filenames = list(filenames)
        self.calls = []

    def call(self, endpoint, **kwargs):
        self.calls.append((endpoint, kwargs))
        if endpoint.endswith("/recording/start"):
            return {}
        if endpoint.endswith("/recording/stop"):
            return {}
        fn = self._filenames.pop(0) if self._filenames else None
        return {"camera_info": {"filename": fn}}


def test_active_recording_filename_returns_none_when_idle():
    api = _StubApi([None])
    assert motif.active_recording_filename(api, "S1") is None


def test_active_recording_filename_returns_path():
    api = _StubApi(["/data/rec01/000000.mp4"])
    assert motif.active_recording_filename(api, "S1") == "/data/rec01/000000.mp4"


def test_start_recording_polls_until_filename_appears():
    api = _StubApi([None, None, "/data/rec01/000000.mp4"])
    out = motif.start_recording(api, "S1", "highres-hq-fast", timeout=5.0, poll=0.0)
    assert out == "/data/rec01/000000.mp4"
    assert api.calls[0][0] == "camera/S1/recording/start"
    assert api.calls[0][1] == {"codec": "highres-hq-fast"}


def test_start_recording_times_out():
    api = _StubApi([None] * 50)
    with pytest.raises(LiveSessionError, match="did not start"):
        motif.start_recording(api, "S1", "codec", timeout=0.0, poll=0.0)


def test_stop_recording_posts_stop():
    api = _StubApi([])
    motif.stop_recording(api, "S1")
    assert api.calls == [("camera/S1/recording/stop", {})]


# --------------------------------------------------------------------------
# resolve_output_dirs
# --------------------------------------------------------------------------


def test_resolve_output_dirs_from_recording_filename(tmp_path):
    rec = tmp_path / "rec01" / "000000.mp4"
    rec.parent.mkdir(parents=True)
    rec.write_bytes(b"")
    paths = motif.resolve_output_dirs(str(rec), None, save_tracking=True)
    assert paths is not None
    assert paths.raw_dir == os.path.join(str(rec.parent), "tracking", "raw_data")
    assert paths.parts_dir.startswith(
        os.path.join(str(rec.parent), "tracking", "logs", "yoto-live-")
    )
    assert paths.stem == "000000"


def test_resolve_output_dirs_prefers_explicit_output_dir(tmp_path):
    paths = motif.resolve_output_dirs(None, str(tmp_path), save_tracking=True)
    assert paths is not None
    assert paths.raw_dir == os.path.join(str(tmp_path), "tracking", "raw_data")
    assert paths.stem  # a timestamped stem, since there is no video name


def test_resolve_output_dirs_errors_with_nothing_to_go_on():
    with pytest.raises(LiveSessionError, match="--output-dir"):
        motif.resolve_output_dirs(None, None, save_tracking=True)


def test_resolve_output_dirs_returns_none_when_not_saving():
    assert motif.resolve_output_dirs(None, None, save_tracking=False) is None


def test_start_recording_passes_a_name_through_to_motif():
    # `api.call(..., filename=...)` is how Motif is told what to call the
    # recording; a name typed in the browser has to arrive as that key.
    from yoto.live.motif import start_recording

    calls = []

    class _Api:
        def call(self, endpoint, **kwargs):
            calls.append((endpoint, kwargs))
            return {"camera_info": {"filename": "/rec/df_2choice.mp4"}}

    name = start_recording(_Api(), "40285542", "highres-hq-fast", filename="df_2choice")
    assert name == "/rec/df_2choice.mp4"
    endpoint, kwargs = calls[0]
    assert endpoint == "camera/40285542/recording/start"
    assert kwargs == {"codec": "highres-hq-fast", "filename": "df_2choice"}


def test_start_recording_omits_an_empty_name():
    # Sending filename="" would ask Motif to record to an empty name
    # rather than letting it use its own default.
    from yoto.live.motif import start_recording

    calls = []

    class _Api:
        def call(self, endpoint, **kwargs):
            calls.append(kwargs)
            return {"camera_info": {"filename": "/rec/000000.mp4"}}

    for blank in (None, ""):
        calls.clear()
        start_recording(_Api(), "s", "codec", filename=blank)
        assert calls[0] == {"codec": "codec"}, f"{blank!r} was sent to Motif"


def test_an_output_dir_makes_a_folder_named_after_the_recording():
    # Running on another machine: the recording's own directory may not be
    # writable, and several recordings sent to one chosen folder must not
    # land on top of each other.
    from yoto.live.motif import resolve_output_dirs

    paths = resolve_output_dirs(
        "/mnt/motif/2026-09-15_14-00-00/000000.mp4",
        "/shared/out",
        save_tracking=True,
    )
    assert paths is not None
    assert paths.stem == "000000"
    assert paths.raw_dir.startswith("/shared/out/000000/")
    assert "tracking" in paths.raw_dir


def test_without_an_output_dir_tracking_stays_beside_the_recording():
    # The standard layout offline `detect` would have produced.
    from yoto.live.motif import resolve_output_dirs

    paths = resolve_output_dirs(
        "/mnt/motif/2026-09-15_14-00-00/000000.mp4", None, save_tracking=True
    )
    assert paths is not None
    assert paths.raw_dir.startswith("/mnt/motif/2026-09-15_14-00-00/tracking/")


# --------------------------------------------------------------------------
# The local Motif's own key (recnode-apikey), with no key file
# --------------------------------------------------------------------------


def test_local_host_key_comes_from_recnode_apikey(monkeypatch, tmp_path):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    monkeypatch.setattr(motif, "DEFAULT_KEY_FILES", ())
    monkeypatch.setattr(motif, "local_api_key", lambda: "localkey")
    for host in ("localhost", "127.0.0.1"):
        assert motif.resolve_api_key(host, str(tmp_path / "none.txt")) == "localkey"


def test_remote_host_never_uses_the_local_key(monkeypatch, tmp_path):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    monkeypatch.setattr(motif, "DEFAULT_KEY_FILES", ())
    monkeypatch.setattr(motif, "local_api_key", lambda: "localkey")
    with pytest.raises(LiveSessionError) as exc:
        motif.resolve_api_key("os-motif99", str(tmp_path / "none.txt"))
    assert "localkey" not in str(exc.value)


def test_a_key_file_still_wins_for_the_local_host(monkeypatch, tmp_path):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    monkeypatch.setattr(motif, "local_api_key", lambda: "localkey")
    key_file = tmp_path / "config.txt"
    key_file.write_text("localhost fromfile\n")
    assert motif.resolve_api_key("localhost", str(key_file)) == "fromfile"


def test_local_api_key_runs_the_command(monkeypatch):
    import subprocess

    monkeypatch.setattr(motif.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(
        motif.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="abc123\n"),
    )
    assert motif.local_api_key() == "abc123"
    monkeypatch.setattr(motif.shutil, "which", lambda name: None)
    assert motif.local_api_key() is None
