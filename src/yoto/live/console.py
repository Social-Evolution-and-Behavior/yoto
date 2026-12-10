"""Keep only the last few live status lines on the terminal.

A day-long session prints a status line every few seconds, which buried
everything else in the terminal.  The block is redrawn in place, the way
``yoto train optimize`` redraws its trial list: move the cursor up over the
previous block, clear to the end of the screen, print the new one.

Other output (a warning, a log message, "recording rolled over") must never
be erased by that cursor move.  :func:`watch_terminal` wraps stdout and
stderr so every other write is counted; when anything was written since the
last redraw, the block starts again below it instead of moving up.
Output that is not a terminal (redirected to a file) gets every line, as
before, since cursor codes would only garble a log file.
"""

from __future__ import annotations

import shutil
import sys
import threading
from collections import deque
from typing import Any, TextIO

from yoto.constants import LIVE_STATUS_TAIL_LINES

#: Writes to stdout/stderr that did not come from a :class:`StatusTail`.
_foreign_writes = 0
_lock = threading.Lock()


class _Counting:
    """A stream that counts writes and passes everything else through."""

    def __init__(self, inner: TextIO) -> None:
        self._inner = inner

    def write(self, text: str) -> int:
        global _foreign_writes
        if text:
            with _lock:
                _foreign_writes += 1
        return self._inner.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def watch_terminal() -> None:
    """Count writes to stdout and stderr.  Safe to call twice.

    Call it before logging is configured, so the log handler writes through
    the counting stream rather than holding the raw one.
    """
    if not isinstance(sys.stdout, _Counting):
        sys.stdout = _Counting(sys.stdout)  # type: ignore[assignment]
    if not isinstance(sys.stderr, _Counting):
        sys.stderr = _Counting(sys.stderr)  # type: ignore[assignment]


def _raw(stream: Any) -> Any:
    return stream._inner if isinstance(stream, _Counting) else stream


class StatusTail:
    """A callable that shows the last *keep* lines it was given.

    ``keep=0`` prints every line, the old behaviour.
    """

    def __init__(self, keep: int = LIVE_STATUS_TAIL_LINES) -> None:
        self.keep = keep
        self._lines: deque[str] = deque(maxlen=max(keep, 1))
        self._rows = 0  # terminal rows the current block occupies
        self._seen = -1  # foreign-write count when the block was drawn

    def __call__(self, line: str) -> None:
        out = _raw(sys.stdout)
        tty = getattr(out, "isatty", lambda: False)()
        if self.keep <= 0 or not tty:
            print(line, file=sys.stdout, flush=True)
            return
        with _lock:
            if self._rows and self._seen == _foreign_writes:
                out.write(f"\033[{self._rows}F\033[J")
            else:
                # Something else was printed below the old block: leave it
                # all on screen and start a new block underneath.
                self._lines.clear()
            self._lines.append(line)
            out.write("\n".join(self._lines) + "\n")
            out.flush()
            cols = max(shutil.get_terminal_size((100, 40)).columns, 1)
            # A long line wraps, so count visual rows, not lines.
            self._rows = sum(max(1, -(-len(x) // cols)) for x in self._lines)
            self._seen = _foreign_writes
