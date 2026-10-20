"""Durations as ``hh:mm:ss``, which is how an experiment is planned.

A recording length is something an operator states in hours and minutes,
not seconds, so that is the form both the CLI and the browser accept —
and the form the page prints back.
"""

from __future__ import annotations

import re

_PART = re.compile(r"^\d+$")


def parse_hms(text: str) -> int:
    """``"01:30:00"`` or ``"90:00"`` to whole seconds.

    Two parts are minutes and seconds, three are hours, minutes and
    seconds.  The leading field is unbounded — ``"90:00"`` is ninety
    minutes, and a two-day recording is a real thing to ask for — while
    a field that has a larger one to its left must be in range, so
    ``"01:90:00"`` is a typo rather than two and a half hours.

    Raises :class:`ValueError` on anything else, with the accepted forms
    in the message: this is read by someone mistyping into a browser.
    """
    parts = text.strip().split(":")
    if len(parts) not in (2, 3) or not all(_PART.match(p) for p in parts):
        raise ValueError(
            f"{text!r} is not a duration; use hh:mm:ss or mm:ss, "
            "for example 01:30:00 or 90:00"
        )
    values = [int(p) for p in parts]
    if any(v > 59 for v in values[1:]):
        raise ValueError(
            f"{text!r} has a minutes or seconds field over 59; "
            "use hh:mm:ss or mm:ss, for example 01:30:00"
        )
    total = values[-1] + values[-2] * 60 + (values[0] * 3600 if len(values) == 3 else 0)
    if total <= 0:
        raise ValueError("a duration of zero would record nothing")
    return total


def format_hms(seconds: float) -> str:
    """Whole seconds as ``hh:mm:ss``, hours unwrapped.

    A multi-day run reads ``52:10:04`` rather than starting again at
    ``04:10:04``.
    """
    whole = max(0, int(seconds))
    return f"{whole // 3600:02d}:{whole % 3600 // 60:02d}:{whole % 60:02d}"
