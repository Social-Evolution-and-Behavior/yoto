"""Replay a recorded session through the track estimator, and score it.

For every gap in a tag's track, the estimator predicts forward while the
frames *after* the gap — which the live system never sees — serve as
ground truth.  That is how the estimator's parameters get real defaults
rather than guessed ones: the horizon at which error stays acceptable,
the window that minimises it, and a maximum speed taken from the
observed distribution of real ant speeds.

It also measures what YOLO-fill puts at risk: how often a filled box is
the wrong ant.  When a tag re-decodes after a gap its true position is
known, so a fill that placed it somewhere else is provably wrong — and
the rate of that, per fill radius and per chain length, is what says
whether the fill bounds are generous or reckless for a given colony
density.
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any, NamedTuple

import pandas as pd

from yoto.constants import COL_CENTER_X, COL_CENTER_Y, COL_FRAME
from yoto.live.sinks import FrameResult
from yoto.live.track import TRACK_DEFAULTS, TrackConfig, TrackEstimator

#: Maps each ``TrackConfig`` field to its CLI flag's ``argparse`` dest and
#: the provenance key ``yoto live`` stamps into ``df.attrs`` for it (see
#: ``yoto.cli._live_attrs``).  Order matches ``TrackConfig`` for readability
#: only; resolution below is per-field and order-independent.
_TRACK_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("horizon_s", "track_horizon_s", "yoto_track_horizon_s"),
    ("window", "track_window", "yoto_track_window"),
    ("max_speed", "track_max_speed", "yoto_track_max_speed"),
    ("fill", "track_fill", "yoto_track_fill"),
    ("fill_multiplier", "track_fill_multiplier", "yoto_track_fill_multiplier"),
    ("fill_max_chain", "track_fill_max_chain", "yoto_track_fill_max_chain"),
    ("fill_max_drift", "track_fill_max_drift", "yoto_track_fill_max_drift"),
    ("no_interpolation", "no_interpolation", "yoto_track_no_interpolation"),
)

logger = logging.getLogger(__name__)


class ReplayRow(NamedTuple):
    """One measurable case: an inferred position a later decode disproved."""

    frame: int
    tag_id: str
    source: str
    age_s: float
    pred_x: float
    pred_y: float
    true_x: float
    true_y: float
    error_px: float


def _rows_for(df: pd.DataFrame, frame: int) -> list[dict[str, Any]]:
    """Every row of *df* indexed at *frame*, as plain dicts."""
    if frame not in df.index:
        return []
    block = df.loc[[frame]]
    out: list[dict[str, Any]] = []
    for record in block.to_dict("records"):
        record[COL_FRAME] = frame
        out.append(record)
    return out


def replay(
    raw: pd.DataFrame,
    yolo: pd.DataFrame,
    frames: pd.DataFrame,
    config: TrackConfig,
) -> list[ReplayRow]:
    """Score *config* against a recorded session.

    Each frame is offered to the estimator *after* its own answer for
    that frame has been read, so nothing the estimator reports has seen
    the decode that scores it.  Only ``yolo`` and ``predicted`` answers
    are scored: a ``decoded`` answer is the truth itself, and scoring it
    would dilute the summary with a column of zeroes.
    """
    estimator = TrackEstimator(lambda: config)
    out: list[ReplayRow] = []

    for frame in sorted(int(f) for f in frames.index):
        timestamp = float(frames.loc[frame, "timestamp"])
        detection_rows = _rows_for(raw, frame)

        guessed = estimator.positions(timestamp)
        truth = {
            str(int(row["tag_id"])): (
                float(row[COL_CENTER_X]),
                float(row[COL_CENTER_Y]),
            )
            for row in detection_rows
            if row.get("tag_id") is not None
        }
        for key, pos in guessed.items():
            if pos.source == "decoded" or key not in truth:
                continue
            tx, ty = truth[key]
            error = ((pos.x - tx) ** 2 + (pos.y - ty) ** 2) ** 0.5
            out.append(
                ReplayRow(
                    frame=frame,
                    tag_id=key,
                    source=pos.source,
                    age_s=pos.age_s,
                    pred_x=pos.x,
                    pred_y=pos.y,
                    true_x=tx,
                    true_y=ty,
                    error_px=error,
                )
            )

        estimator.handle(
            FrameResult(frame, timestamp, detection_rows, _rows_for(yolo, frame))
        )

    return out


def _percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of an already-sorted *values*."""
    if not values:
        return float("nan")
    index = min(len(values) - 1, max(0, int(round(fraction * (len(values) - 1)))))
    return values[index]


def summarise(rows: list[ReplayRow], mm_per_px: float | None = None) -> str:
    """A short table of error per source, for reading in a terminal."""
    if not rows:
        return (
            "Nothing to measure: every tag decoded on every frame, or the "
            "estimator never had a position a later decode could disprove."
        )

    lines = [
        f"{'source':<11}{'n':>7}{'median':>10}{'p90':>10}{'p99':>10}{'worst':>10}",
        "-" * 58,
    ]
    for source in ("yolo", "predicted"):
        errors = sorted(r.error_px for r in rows if r.source == source)
        if not errors:
            continue
        lines.append(
            f"{source:<11}{len(errors):>7}"
            f"{_percentile(errors, 0.5):>10.1f}"
            f"{_percentile(errors, 0.9):>10.1f}"
            f"{_percentile(errors, 0.99):>10.1f}"
            f"{errors[-1]:>10.1f}"
        )
    lines.append("")
    lines.append("Error in pixels, against the decode that reopened each gap.")
    if mm_per_px:
        every = sorted(r.error_px for r in rows)
        lines.append(
            f"Median error {_percentile(every, 0.5) * mm_per_px:.2f} mm, "
            f"p99 {_percentile(every, 0.99) * mm_per_px:.2f} mm "
            f"(at {mm_per_px:g} mm/px)."
        )
    return "\n".join(lines)


def _resolve_track_config(
    args: argparse.Namespace, attrs: dict[str, Any]
) -> tuple[TrackConfig, dict[str, str]]:
    """Resolve each track knob: an explicit flag, then the recording's own
    provenance (``df.attrs``, stamped by the ``yoto live`` session that
    produced it), then :data:`TRACK_DEFAULTS`.

    This is what makes a prediction the loop acted on reproducible: a
    session that ran with non-default knobs left them in the pickle, and
    replaying it with no flags at all recomputes with those same knobs
    rather than silently falling back to the defaults.

    Returns the resolved config and, per field, which of the three
    sources supplied it — used only to print a one-line summary of where
    the run's configuration came from.
    """
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for field, arg_name, attrs_key in _TRACK_FIELDS:
        arg_value = getattr(args, arg_name, None)
        if arg_value is not None:
            values[field] = arg_value
            sources[field] = "flag"
        elif attrs_key in attrs:
            values[field] = attrs[attrs_key]
            sources[field] = "recording"
        else:
            values[field] = getattr(TRACK_DEFAULTS, field)
            sources[field] = "default"
    return TrackConfig(**values), sources


def _describe_track_provenance(sources: dict[str, str]) -> str:
    """A one-line summary of where each track knob's value came from."""
    by_source: dict[str, list[str]] = {"flag": [], "recording": [], "default": []}
    for field, source in sources.items():
        by_source[source].append(field)
    labels = {
        "flag": "from --track-* flags",
        "recording": "from the recording",
        "default": "default",
    }
    parts = [
        f"{len(fields)} {labels[source]}"
        for source, fields in by_source.items()
        if fields
    ]
    return "Track config: " + ", ".join(parts) + "."


def run_replay(args: argparse.Namespace) -> None:
    """The ``yoto replay`` entry point."""
    from yoto.io import find_pickle, strip_pickle_ext

    raw_path = find_pickle(strip_pickle_ext(args.pickle))
    if raw_path is None:
        raise SystemExit(f"No pickle found at {args.pickle}")
    stem = strip_pickle_ext(raw_path)

    yolo_path = find_pickle(stem + "_yolo")
    frames_path = find_pickle(stem + "_frames")
    if frames_path is None:
        raise SystemExit(
            f"No frame-time table beside {os.path.basename(raw_path)}.  Replay "
            "needs one: extrapolation is a function of elapsed time, and a "
            "live session drops frames, so frame numbers alone do not give "
            "the gap between processed frames.  Sessions recorded before "
            "the table existed cannot be replayed."
        )

    raw = pd.read_pickle(raw_path)
    yolo = (
        pd.read_pickle(yolo_path)
        if yolo_path is not None
        else pd.DataFrame().rename_axis(COL_FRAME)
    )
    frames = pd.read_pickle(frames_path)

    attrs: dict[str, Any] = dict(getattr(raw, "attrs", {}) or {})
    config, sources = _resolve_track_config(args, attrs)
    print(_describe_track_provenance(sources))

    rows = replay(raw, yolo, frames, config)
    print(summarise(rows, mm_per_px=args.mm_per_px))

    if args.csv:
        pd.DataFrame([r._asdict() for r in rows]).to_csv(args.csv, index=False)
        print(f"\nPer-prediction rows: {args.csv}")
