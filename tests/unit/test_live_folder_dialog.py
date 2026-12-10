"""Tests for the desktop folder dialog the server opens for the page."""

from __future__ import annotations

import subprocess

import pytest

from yoto.live import folder_dialog as fd


def test_no_desktop_means_no_dialog(monkeypatch):
    # A headless tracking box must say so, not hang waiting for a window
    # nobody can see.
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert fd.dialog_available() is False
    with pytest.raises(RuntimeError, match="no desktop"):
        fd.choose_folder()


def test_a_chosen_folder_comes_back(monkeypatch, tmp_path):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(fd.shutil, "which", lambda name: "/usr/bin/zenity")
    monkeypatch.setattr(
        fd.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, f"{tmp_path}\n", ""),
    )
    assert fd.choose_folder() == str(tmp_path)


def test_cancelling_is_not_an_error(monkeypatch):
    # Both tools report a cancel as an empty selection, and zenity also
    # exits non-zero — which must not read as a failure.
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(fd.shutil, "which", lambda name: "/usr/bin/zenity")
    monkeypatch.setattr(
        fd.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, "\n", ""),
    )
    assert fd.choose_folder() is None


def test_a_dialog_left_open_gives_up(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(fd.shutil, "which", lambda name: "/usr/bin/zenity")

    def timeout(*a, **kw):
        raise subprocess.TimeoutExpired(a[0], fd.DIALOG_TIMEOUT)

    monkeypatch.setattr(fd.subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="left open too long"):
        fd.choose_folder()


def test_only_one_dialog_at_a_time(monkeypatch, tmp_path):
    # An impatient double-click must not stack windows on the desktop,
    # each holding a request thread.
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(fd.shutil, "which", lambda name: "/usr/bin/zenity")
    second: list[str] = []

    def run_while_open(*a, **kw):
        try:
            fd.choose_folder()
        except RuntimeError as exc:
            second.append(str(exc))
        return subprocess.CompletedProcess(a[0], 0, f"{tmp_path}\n", "")

    monkeypatch.setattr(fd.subprocess, "run", run_while_open)
    assert fd.choose_folder() == str(tmp_path)
    assert second and "already open" in second[0]


def test_a_path_that_is_not_a_folder_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(fd.shutil, "which", lambda name: "/usr/bin/zenity")
    a_file = tmp_path / "f.txt"
    a_file.write_text("x")
    monkeypatch.setattr(
        fd.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, f"{a_file}\n", ""),
    )
    with pytest.raises(RuntimeError, match="not a folder"):
        fd.choose_folder()


def _zenity_returning(monkeypatch, out, seen):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(fd.shutil, "which", lambda name: "/usr/bin/zenity")

    def run(argv, **kw):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, out, "")

    monkeypatch.setattr(fd.subprocess, "run", run)


def test_a_save_dialog_asks_before_overwriting_and_adds_json(monkeypatch):
    seen: list = []
    _zenity_returning(monkeypatch, "/home/me/rig_a\n", seen)
    assert fd.choose_file("/home/me/old.json", save=True) == "/home/me/rig_a.json"
    argv = seen[0]
    assert "--save" in argv and "--confirm-overwrite" in argv
    assert "--filename=/home/me/old.json" in argv


def test_an_open_dialog_returns_the_file_as_chosen(monkeypatch):
    seen: list = []
    _zenity_returning(monkeypatch, "/home/me/ir.txt\n", seen)
    assert fd.choose_file(None, save=False) == "/home/me/ir.txt"
    assert "--save" not in seen[0]


def test_a_cancelled_file_dialog_is_none(monkeypatch):
    _zenity_returning(monkeypatch, "\n", [])
    assert fd.choose_file(None, save=True) is None


def test_no_desktop_means_no_file_dialog(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(RuntimeError, match="no desktop"):
        fd.choose_file(None, save=True)
