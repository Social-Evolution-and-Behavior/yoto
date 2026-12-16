"""Sinks that consume per-frame live detection results.

``PickleSink`` is the persistence path.  A multi-day session cannot hold
every row in memory, so rows are flushed to numbered part files and
concatenated into the canonical pickle when the session ends.  Parts are
written to a temp name and then renamed, so a reader never observes a
partial file, and a killed session loses at most one flush interval.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, NamedTuple, Protocol

import numpy as np
import pandas as pd

from yoto.constants import (
    COL_BOX_X1,
    COL_BOX_X2,
    COL_BOX_Y1,
    COL_BOX_Y2,
    COL_CENTER_X,
    COL_CENTER_Y,
    COL_FRAME,
    CORNER_COLS,
    PICKLE_EXT,
)

logger = logging.getLogger(__name__)

#: Cap on each in-memory buffer so a flush that keeps failing (e.g. a full
#: disk) cannot grow memory without bound across a multi-day run. Once a
#: flush is failing, the rows are already unwritable for as long as the
#: underlying failure persists, so this trades the oldest unwritten rows
#: for a bounded footprint rather than an ever-growing one.
_DEFAULT_MAX_BUFFERED_ROWS: int = 200_000

#: Columns of the main long-format pickle, in offline-detect order.
MAIN_COLUMNS: list[str] = ["tag_id", COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS]

#: Columns of the ``_yolo`` sidecar, in offline-detect order.
YOLO_COLUMNS: list[str] = [
    COL_BOX_X1,
    COL_BOX_Y1,
    COL_BOX_X2,
    COL_BOX_Y2,
    COL_CENTER_X,
    COL_CENTER_Y,
    "confidence",
    "decoded",
    "tag_id",
]

#: Columns of the ``_frames`` companion table.  One row per *processed*
#: frame — live drops frames, so the frame numbers alone do not give the
#: gap between them, and extrapolation is a function of elapsed time.
FRAME_COLUMNS: list[str] = ["timestamp"]


class FrameResult(NamedTuple):
    """Detection output for one live frame."""

    frame_number: int
    timestamp: float
    detection_rows: list[dict[str, Any]]
    yolo_rows: list[dict[str, Any]]
    #: The tag classifier's logits, one row per ``yolo_rows`` entry, or
    #: ``None`` when no classifier runs.
    clf_logits: Any = None


def row_center(row: dict[str, Any]) -> tuple[float, float] | None:
    """A detection or YOLO row's centre, or ``None`` if it has none."""
    if COL_CENTER_X in row and COL_CENTER_Y in row:
        return float(row[COL_CENTER_X]), float(row[COL_CENTER_Y])
    if all(c in row for c in (COL_BOX_X1, COL_BOX_Y1, COL_BOX_X2, COL_BOX_Y2)):
        return (
            0.5 * (float(row[COL_BOX_X1]) + float(row[COL_BOX_X2])),
            0.5 * (float(row[COL_BOX_Y1]) + float(row[COL_BOX_Y2])),
        )
    return None


class AreaFilter:
    """Wraps a sink so it sees only the rows inside the tracking area.

    Live tracking and the alert use it; the pickle sink does not, so the
    saved data keeps every detection for ``yoto clean``.  ``area`` is read
    on every frame, so a redrawn area applies from the next frame.
    """

    def __init__(self, inner: Any, area: Any) -> None:
        self._inner = inner
        self._area = area

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def handle(self, result: FrameResult) -> None:
        area = self._area()
        if area is not None:
            result = _inside_area(result, area)
        self._inner.handle(result)


def _inside_area(result: FrameResult, area: Any) -> FrameResult:
    def keep(row: dict[str, Any]) -> bool:
        c = row_center(row)
        return c is not None and area.contains(*c)

    yolo_keep = [keep(r) for r in result.yolo_rows]
    logits = result.clf_logits
    if logits is not None:
        # Rows and logits pair by index; if they do not line up, no
        # logits beat wrong ones.
        logits = (
            logits[np.asarray(yolo_keep, dtype=bool)]
            if len(logits) == len(yolo_keep)
            else None
        )
    return result._replace(
        detection_rows=[r for r in result.detection_rows if keep(r)],
        yolo_rows=[r for r, k in zip(result.yolo_rows, yolo_keep) if k],
        clf_logits=logits,
    )


class DetectionSink(Protocol):
    """A consumer of per-frame results.

    A sink may additionally define::

        def handle_frame(self, frame: LiveFrame, result: FrameResult) -> None

    which the session calls after :meth:`handle` for that sink only.  It
    exists for the browser view, which needs the pixels; sinks that
    persist data do not define it, so frames never reach the pickle path.
    """

    def handle(self, result: FrameResult) -> None:
        """Called once per processed frame.  Must not raise."""

    def close(self) -> None:
        """Finalise.  Must be safe to call twice."""


def _rows_to_frame(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    """Build a frame-indexed DataFrame, with the schema fixed when empty."""
    if rows:
        return pd.DataFrame(rows).set_index(COL_FRAME)
    return pd.DataFrame(columns=columns).rename_axis(COL_FRAME)


class PickleSink:
    """Persist live rows as a standard yoto raw pickle plus ``_yolo`` sidecar."""

    def __init__(
        self,
        parts_dir: str,
        raw_dir: str,
        stem: str,
        source_desc: str,
        *,
        flush_interval: float = 30.0,
        dataname: str = "_apriltagDetect14",
        attrs: dict[str, Any] | None = None,
        max_buffered_rows: int = _DEFAULT_MAX_BUFFERED_ROWS,
        clf: Any = None,
    ) -> None:
        self.parts_dir = parts_dir
        self.raw_dir = raw_dir
        self.stem = stem
        self.source_desc = source_desc
        self.flush_interval = flush_interval
        self.attrs = dict(attrs or {})
        self.max_buffered_rows = max_buffered_rows
        self.final_pkl = os.path.join(raw_dir, stem + dataname + PICKLE_EXT)
        self.frames_pkl = self.final_pkl[: -len(PICKLE_EXT)] + "_frames" + PICKLE_EXT

        os.makedirs(self.parts_dir, exist_ok=True)
        os.makedirs(self.raw_dir, exist_ok=True)

        self._detections: list[dict[str, Any]] = []
        self._yolo: list[dict[str, Any]] = []
        #: The tag classifier (path, family, n_ids, n_logits), or None.  With
        #: one, every _yolo row carries its classifier columns and its logits
        #: row, kept in step with ``_yolo`` and saved like detect's sidecar.
        self.clf = clf
        self._yolo_columns = list(YOLO_COLUMNS)
        if clf is not None:
            from yoto.live.classifier import CLF_ROW_COLUMNS

            self._yolo_columns += list(CLF_ROW_COLUMNS)
        self._logits: list[np.ndarray] = []
        self._frames: list[dict[str, Any]] = []
        self._part_index = 0
        self._last_flush = 0.0
        self._closed = False
        self._first_frame: int | None = None
        self._last_frame_number: int | None = None

    # -- internals ---------------------------------------------------------

    def _write_atomic(self, df: pd.DataFrame, path: str) -> None:
        """Write via a temp name then rename, so readers see whole files.

        The temp name keeps the full pickle extension (``part000.tmp.pkl.zst``)
        because pandas infers the compression codec from it — a bare
        ``.tmp`` suffix writes an uncompressed file that ``pd.read_pickle``
        then refuses to read back.
        """
        from yoto.detection import _write_pickle
        from yoto.io import strip_pickle_ext

        stem = strip_pickle_ext(path)
        tmp = f"{stem}.tmp{path[len(stem):]}"
        _write_pickle(df, tmp)
        os.replace(tmp, path)

    def _flush(self) -> None:
        """Append one part file pair and clear the buffers."""
        if not self._detections and not self._yolo and not self._frames:
            return
        index = self._part_index
        self._part_index += 1

        self._write_atomic(
            _rows_to_frame(self._detections, MAIN_COLUMNS),
            os.path.join(self.parts_dir, f"part{index:03d}{PICKLE_EXT}"),
        )
        # Clear immediately after this part's own write succeeds, rather than
        # after both writes: if the _yolo write below then fails, the main
        # rows must not be re-emitted (and re-flushed) into the next part —
        # that would duplicate them in the concatenated output.
        self._detections.clear()
        # Logits first, then the _yolo part, and both buffers cleared only
        # once both are on disk: a failure in between leaves the rows
        # buffered for the next part, and close() merges only the parts
        # that hold both files, so the two never drift apart.
        if self.clf is not None:
            self._write_logits_part(index)
        self._write_atomic(
            _rows_to_frame(self._yolo, self._yolo_columns),
            os.path.join(self.parts_dir, f"part{index:03d}_yolo{PICKLE_EXT}"),
        )
        self._yolo.clear()
        self._logits.clear()
        self._write_atomic(
            _rows_to_frame(self._frames, FRAME_COLUMNS),
            os.path.join(self.parts_dir, f"part{index:03d}_frames{PICKLE_EXT}"),
        )
        self._frames.clear()
        logger.debug("Flushed live part %03d", index)

    def _logits_array(self) -> np.ndarray:
        if not self._logits:
            return np.zeros((0, int(self.clf.n_logits)), np.float16)
        return np.concatenate(self._logits, 0)

    def _write_logits_part(self, index: int) -> None:
        path = os.path.join(self.parts_dir, f"part{index:03d}_clf_logits.npz")
        tmp = path[: -len(".npz")] + ".tmp.npz"
        np.savez(
            tmp,
            logits=self._logits_array(),
            frame=np.asarray([r[COL_FRAME] for r in self._yolo], np.int64),
        )
        os.replace(tmp, path)

    def _read_logit_parts(self) -> tuple[np.ndarray, np.ndarray]:
        logits: list[np.ndarray] = []
        frames: list[np.ndarray] = []
        for index in range(self._part_index):
            path = os.path.join(self.parts_dir, f"part{index:03d}_clf_logits.npz")
            yolo_part = os.path.join(
                self.parts_dir, f"part{index:03d}_yolo{PICKLE_EXT}"
            )
            # A logits part whose _yolo write failed was re-written, with
            # its rows, into a later part.
            if os.path.exists(path) and os.path.exists(yolo_part):
                with np.load(path) as z:
                    logits.append(z["logits"])
                    frames.append(z["frame"])
        if not logits:
            return np.zeros((0, int(self.clf.n_logits)), np.float16), np.zeros(
                0, np.int64
            )
        return np.concatenate(logits, 0), np.concatenate(frames, 0)

    def _read_parts(self, suffix: str, columns: list[str]) -> pd.DataFrame:
        """Concatenate every part file with *suffix*, in write order."""
        frames: list[pd.DataFrame] = []
        for index in range(self._part_index):
            path = os.path.join(self.parts_dir, f"part{index:03d}{suffix}{PICKLE_EXT}")
            if os.path.exists(path):
                frames.append(pd.read_pickle(path))
        if not frames:
            return _rows_to_frame([], columns)
        return pd.concat(frames)

    def _bound_buffer(
        self, buf: list[dict[str, Any]], name: str
    ) -> list[dict[str, Any]]:
        """Drop the oldest rows once *buf* exceeds ``max_buffered_rows``."""
        overflow = len(buf) - self.max_buffered_rows
        if overflow <= 0:
            return buf
        logger.warning(
            "Live %s buffer exceeded %d rows (flush repeatedly failing?); "
            "dropping %d oldest row(s) to bound memory use",
            name,
            self.max_buffered_rows,
            overflow,
        )
        return buf[overflow:]

    # -- protocol ----------------------------------------------------------

    def handle(self, result: FrameResult) -> None:
        if self._first_frame is None:
            self._first_frame = result.frame_number
        if (
            self._last_frame_number is None
            or result.frame_number > self._last_frame_number
        ):
            self._last_frame_number = result.frame_number

        offset = self._first_frame
        # The persisted pickle's frame axis is session-relative (see
        # close()), so the frame key is rewritten to camera_frame - offset
        # before buffering. Rows are copied rather than mutated in place:
        # other sinks receive the same FrameResult and must keep seeing the
        # camera's own (absolute) frame numbers.
        self._detections.extend(
            {**row, COL_FRAME: row[COL_FRAME] - offset} for row in result.detection_rows
        )
        self._yolo.extend(
            {**row, COL_FRAME: row[COL_FRAME] - offset} for row in result.yolo_rows
        )
        if self.clf is not None and result.yolo_rows:
            logits = result.clf_logits
            n = len(result.yolo_rows)
            if logits is None or len(logits) != n:
                # Never let one frame shift every later row: a missing or
                # misshapen block becomes NaN rows of the right length.
                logits = np.full((n, int(self.clf.n_logits)), np.nan, np.float16)
            self._logits.append(np.asarray(logits, np.float16))
        self._detections = self._bound_buffer(self._detections, "detection")
        before = len(self._yolo)
        self._yolo = self._bound_buffer(self._yolo, "yolo")
        if self.clf is not None and len(self._yolo) < before:
            self._logits = [self._logits_array()[before - len(self._yolo) :]]
        self._frames.append(
            {COL_FRAME: result.frame_number - offset, "timestamp": result.timestamp}
        )
        self._frames = self._bound_buffer(self._frames, "frames")

        now = time.monotonic()
        if self._last_flush == 0.0:
            self._last_flush = now
        if now - self._last_flush >= self.flush_interval:
            try:
                self._flush()
            finally:
                # Advance the clock even on failure: a stuck disk must be
                # retried on the normal interval, not on every subsequent
                # frame (which would spin on a doomed write on top of the
                # disk-full condition). The buffers are bounded above
                # regardless of whether this flush succeeded.
                self._last_flush = now

    def update_attrs(self, extra: dict[str, Any]) -> None:
        """Merge late-known values (frame counters) into the stamped attrs."""
        self.attrs.update(extra)

    def close(self) -> None:
        """Flush, concatenate every part, and write the canonical output."""
        if self._closed:
            return
        self._closed = True
        self._flush()

        from yoto.detection import _stamp_attrs

        # yoto_n_frames drives _ensure_wide's reindex onto range(n_frames) in
        # clean_tracking_data: without it, frames that were never detected
        # (the normal case — live detection is usually slower than the
        # camera) simply vanish from the index instead of becoming explicit
        # NaN gaps, so interpolation/jump-distance/miss-count limits are all
        # applied across the wrong number of frames.  Placed after
        # ``**self.attrs`` so a stray key there can never shadow it.
        #
        # The stored frame axis is session-relative (rebased in handle() to
        # camera_frame - first_frame_seen), not the camera's absolute
        # lifetime counter: attaching to a camera already millions of frames
        # in must not make clean() allocate a frame axis of that size.
        # yoto_frame_offset records what was subtracted, so the camera's own
        # numbering is always recoverable as `index + yoto_frame_offset`.
        if self._last_frame_number is not None:
            assert self._first_frame is not None
            n_frames = self._last_frame_number - self._first_frame + 1
            frame_offset = self._first_frame
        else:
            n_frames = 0
            frame_offset = 0
        extra = {
            "yoto_live_source": self.source_desc,
            **self.attrs,
            "yoto_n_frames": n_frames,
            "yoto_frame_offset": frame_offset,
        }

        main = self._read_parts("", MAIN_COLUMNS)
        _stamp_attrs(main, self.source_desc, pipeline="live", extra=extra)
        # yoto_video must be a real path, not an abspath-mangled source URL.
        # Prefer an actual recording filename if provided, else fall back to
        # the source description as an honest placeholder.
        main.attrs["yoto_video"] = (
            self.attrs.get("yoto_recording_filename") or self.source_desc
        )
        self._write_atomic(main, self.final_pkl)

        sidecar_path = self.final_pkl[: -len(PICKLE_EXT)] + "_yolo" + PICKLE_EXT
        sidecar = self._read_parts("_yolo", self._yolo_columns)
        _stamp_attrs(
            sidecar,
            self.source_desc,
            pipeline="live",
            extra={**extra, "yoto_kind": "yolo_boxes"},
        )
        # Same yoto_video correction for the sidecar.
        sidecar.attrs["yoto_video"] = (
            self.attrs.get("yoto_recording_filename") or self.source_desc
        )
        self._write_atomic(sidecar, sidecar_path)
        if self.clf is not None:
            self._write_clf_logits(sidecar)

        frames = self._read_parts("_frames", FRAME_COLUMNS)
        _stamp_attrs(
            frames,
            self.source_desc,
            pipeline="live",
            extra={**extra, "yoto_kind": "frame_times"},
        )
        frames.attrs["yoto_video"] = (
            self.attrs.get("yoto_recording_filename") or self.source_desc
        )
        self._write_atomic(frames, self.frames_pkl)

        logger.info("Live tracking written to %s", self.final_pkl)

    def _write_clf_logits(self, sidecar: pd.DataFrame) -> None:
        """Merge the logit parts into detect's ``_clf_logits.npz``."""
        from yoto.detection import _save_clf_logits

        logits, frame = self._read_logit_parts()
        if len(logits) != len(sidecar) or not np.array_equal(
            frame, sidecar.index.to_numpy(np.int64)
        ):
            logger.error(
                "classifier logits (%d rows) do not align with the _yolo "
                "sidecar (%d rows); the npz still carries its own frame column",
                len(logits),
                len(sidecar),
            )
        _save_clf_logits(
            [logits] if len(logits) else [],
            [frame] if len(logits) else [],
            [],
            self.final_pkl,
            self.clf.path,
            family=self.clf.family,
            n_ids=self.clf.n_ids,
        )
