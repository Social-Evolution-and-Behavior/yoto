"""Tests for the rolling live status block on the terminal."""

from __future__ import annotations

import io
import sys

from yoto.live import console
from yoto.live.console import StatusTail

UP = "\033["


class _Tty(io.StringIO):
    def isatty(self):
        return True


def _tty(monkeypatch):
    # Called inside each test: pytest re-installs its own capture between
    # a fixture's setup and the test, which would undo a fixture's swap.
    out, err = _Tty(), _Tty()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    console.watch_terminal()
    return out


def _screen(text: str) -> list[str]:
    """Replay the cursor codes: move up N rows and clear below."""
    rows: list[str] = []
    i = 0
    buf = ""
    while i < len(text):
        if text.startswith("\033[", i):
            end = text.index("F", i)
            n = int(text[i + 2 : end])
            assert text.startswith("\033[J", end + 1)
            if buf:
                rows.append(buf)
                buf = ""
            del rows[len(rows) - n :]
            i = end + 4
            continue
        if text[i] == "\n":
            rows.append(buf)
            buf = ""
        else:
            buf += text[i]
        i += 1
    return rows


def test_only_the_last_five_lines_stay_on_screen(monkeypatch):
    tty = _tty(monkeypatch)
    tail = StatusTail(5)
    for n in range(12):
        tail(f"frame {n}")
    assert _screen(tty.getvalue()) == [f"frame {n}" for n in range(7, 12)]


def test_other_output_is_never_erased(monkeypatch):
    tty = _tty(monkeypatch)
    tail = StatusTail(5)
    for n in range(3):
        tail(f"frame {n}")
    print("Recording rolled over")
    for n in range(3, 9):
        tail(f"frame {n}")
    screen = _screen(tty.getvalue())
    assert "Recording rolled over" in screen
    after = screen[screen.index("Recording rolled over") + 1 :]
    assert after == [f"frame {n}" for n in range(4, 9)]


def test_zero_or_a_file_prints_every_line(monkeypatch):
    out = io.StringIO()  # not a terminal
    monkeypatch.setattr(sys, "stdout", out)
    tail = StatusTail(5)
    for n in range(8):
        tail(f"frame {n}")
    assert out.getvalue().splitlines() == [f"frame {n}" for n in range(8)]
    assert UP not in out.getvalue()


def test_zero_keeps_every_line_on_a_terminal(monkeypatch):
    tty = _tty(monkeypatch)
    tail = StatusTail(0)
    for n in range(8):
        tail(f"frame {n}")
    assert UP not in tty.getvalue()
    assert len(tty.getvalue().splitlines()) == 8


def test_a_wrapped_line_is_counted_as_its_rows(monkeypatch):
    tty = _tty(monkeypatch)
    monkeypatch.setattr(
        console.shutil,
        "get_terminal_size",
        lambda fallback: type("S", (), {"columns": 10})(),
    )
    tail = StatusTail(2)
    tail("x" * 25)  # three rows at 10 columns
    tail("short")
    assert tty.getvalue().count("\033[3F") == 1
