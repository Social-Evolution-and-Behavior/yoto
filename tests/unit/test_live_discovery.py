"""Tests for live camera discovery."""

from __future__ import annotations

from yoto.live import discovery


def test_motif_hosts_reads_host_names_from_the_key_file(tmp_path, monkeypatch):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    monkeypatch.setattr(discovery, "DEFAULT_KEY_FILES", ())
    key_file = tmp_path / "config.txt"
    key_file.write_text("os-motif01 aaa\nos-motif05 bbb\n\n# note\n")
    assert discovery.motif_hosts(str(key_file)) == ["os-motif01", "os-motif05"]


def test_motif_hosts_returns_empty_when_no_file(tmp_path, monkeypatch):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    monkeypatch.setattr(discovery, "DEFAULT_KEY_FILES", ())
    monkeypatch.setattr(discovery, "local_motif_available", lambda: False)
    assert discovery.motif_hosts(str(tmp_path / "missing.txt")) == []


def test_motif_hosts_unions_across_files_deduped_and_ordered(tmp_path, monkeypatch):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    file1 = tmp_path / "file1.txt"
    file2 = tmp_path / "file2.txt"
    file1.write_text("os-motif01 aaa\nos-motif02 bbb\n")
    file2.write_text("os-motif03 ccc\nos-motif02 ddd\n")
    monkeypatch.setattr(discovery, "DEFAULT_KEY_FILES", (str(file2),))
    # Pass file1 explicitly; should union with DEFAULT_KEY_FILES, deduplicate by
    # first occurrence.
    assert discovery.motif_hosts(str(file1)) == [
        "os-motif01",
        "os-motif02",
        "os-motif03",
    ]


def test_discovery_lists_motif_cameras(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "DEFAULT_KEY_FILES", ())
    key_file = tmp_path / "config.txt"
    key_file.write_text("os-motif05 bbb\n")
    monkeypatch.setenv("MOTIF_API_KEY", "bbb")

    def fake_cameras(host, api_key, timeout):
        assert api_key == "bbb"
        return ["40264042", "40264043"]

    monkeypatch.setattr(discovery, "_motif_cameras", fake_cameras)
    monkeypatch.setattr(discovery, "_host_reachable", lambda h, t: True)
    out = discovery.discover_sources(api_key_file=str(key_file), probe_webcams=False)
    specs = [s.spec for s in out]
    assert "motif://os-motif05/40264042" in specs
    assert "motif://os-motif05/40264043" in specs
    assert all(s.reachable for s in out)


def test_unreachable_host_via_tcp_preflight_is_listed_not_dropped(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(discovery, "DEFAULT_KEY_FILES", ())
    key_file = tmp_path / "config.txt"
    key_file.write_text("os-motif09 ccc\n")
    monkeypatch.setenv("MOTIF_API_KEY", "ccc")

    def boom(host, api_key, timeout):
        raise AssertionError("must not reach _motif_cameras if host unreachable")

    monkeypatch.setattr(discovery, "_host_reachable", lambda h, t: False)
    monkeypatch.setattr(discovery, "_motif_cameras", boom)
    out = discovery.discover_sources(api_key_file=str(key_file), probe_webcams=False)
    # Host is unreachable so it's listed with reachable=False and never reaches
    # _motif_cameras.
    assert len(out) == 1
    assert out[0].kind == "motif"
    assert out[0].reachable is False
    assert "did not answer" in out[0].detail


def test_unreachable_motif_host_is_listed_not_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "DEFAULT_KEY_FILES", ())
    key_file = tmp_path / "config.txt"
    key_file.write_text("os-motif09 ccc\n")
    monkeypatch.setenv("MOTIF_API_KEY", "ccc")

    def boom(host, api_key, timeout):
        raise OSError("host unreachable")

    monkeypatch.setattr(discovery, "_host_reachable", lambda h, t: True)
    monkeypatch.setattr(discovery, "_motif_cameras", boom)
    out = discovery.discover_sources(api_key_file=str(key_file), probe_webcams=False)
    # A host that is merely switched off is information the user wants.
    assert len(out) == 1
    assert out[0].kind == "motif"
    assert out[0].reachable is False
    assert "unreachable" in out[0].detail


def test_discovery_never_returns_the_api_key(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "DEFAULT_KEY_FILES", ())
    key_file = tmp_path / "config.txt"
    key_file.write_text("os-motif05 supersecretkey\n")
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    monkeypatch.setattr(
        discovery, "_motif_cameras", lambda host, api_key, timeout: ["1"]
    )
    monkeypatch.setattr(discovery, "_host_reachable", lambda h, t: True)
    out = discovery.discover_sources(api_key_file=str(key_file), probe_webcams=False)
    assert "supersecretkey" not in repr(out)


def test_webcam_probe_lists_indices_that_open(monkeypatch):
    monkeypatch.setattr(discovery, "motif_hosts", lambda f: [])
    monkeypatch.setattr(discovery, "_webcam_opens", lambda i: i in (0, 2))
    out = discovery.discover_sources(probe_webcams=True, max_webcam_index=3)
    assert [s.spec for s in out] == ["0", "2"]
    assert all(s.kind == "webcam" for s in out)


def test_webcam_probe_skips_indices_in_use(monkeypatch):
    monkeypatch.setattr(discovery, "motif_hosts", lambda f: [])
    probed = []

    def opens(i):
        probed.append(i)
        return True

    monkeypatch.setattr(discovery, "_webcam_opens", opens)
    out = discovery.discover_sources(
        probe_webcams=True, max_webcam_index=2, skip_indices=frozenset({1})
    )
    # Probing opens the device; never touch one a session is using.
    assert 1 not in probed
    assert [s.spec for s in out] == ["0", "2"]


def test_webcam_probe_failure_omits_only_that_index(monkeypatch):
    monkeypatch.setattr(discovery, "motif_hosts", lambda f: [])

    def opens(i):
        if i == 1:
            raise RuntimeError("driver blew up")
        return True

    monkeypatch.setattr(discovery, "_webcam_opens", opens)
    out = discovery.discover_sources(probe_webcams=True, max_webcam_index=2)
    assert [s.spec for s in out] == ["0", "2"]


def test_probe_webcams_false_skips_probing_entirely(monkeypatch):
    monkeypatch.setattr(discovery, "motif_hosts", lambda f: [])

    def boom(i):
        raise AssertionError("must not probe")

    monkeypatch.setattr(discovery, "_webcam_opens", boom)
    assert discovery.discover_sources(probe_webcams=False) == []


def test_local_motif_is_discovered_without_a_key_file(tmp_path, monkeypatch):
    monkeypatch.delenv("MOTIF_API_KEY", raising=False)
    monkeypatch.setattr(discovery, "DEFAULT_KEY_FILES", ())
    monkeypatch.setattr(discovery, "local_motif_available", lambda: True)
    assert discovery.motif_hosts(str(tmp_path / "missing.txt")) == ["localhost"]
    key_file = tmp_path / "config.txt"
    key_file.write_text("127.0.0.1 aaa\n")
    assert discovery.motif_hosts(str(key_file)) == ["127.0.0.1"]


def test_webcam_probe_skips_missing_video_devices(monkeypatch):
    opened = []
    monkeypatch.setattr(discovery.sys, "platform", "linux")
    monkeypatch.setattr(discovery.os.path, "exists", lambda p: p == "/dev/video1")

    class Cap:
        def __init__(self, i):
            opened.append(i)

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(discovery.cv2, "VideoCapture", Cap)
    assert [discovery._webcam_opens(i) for i in range(3)] == [False] * 3
    assert opened == [1], "a missing /dev/videoN must not be opened"
