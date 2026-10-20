"""Real-time tracking: ``yoto live``.

Importing this package must not require ``motifapi`` — it is not on
PyPI and is only needed when a ``motif://`` source is actually opened.
"""

from __future__ import annotations

from yoto.live.sinks import DetectionSink, FrameResult, PickleSink
from yoto.live.session import LiveStats, run_live_session
from yoto.live.sources import FrameSource, LiveFrame, parse_source

__all__ = [
    "DetectionSink",
    "FrameResult",
    "FrameSource",
    "LiveFrame",
    "LiveStats",
    "PickleSink",
    "parse_source",
    "run_live_session",
]
