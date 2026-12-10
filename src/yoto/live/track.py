"""A per-tag position estimate that survives a few frames of failed decoding.

A closed loop that reads raw decodes opens and closes its output every
time a tag flickers, so the smoothing belongs upstream of the loop, in
the position it reads.

Three sources, which are the live counterpart of the ``ass_type`` codes
``clean`` stamps offline: ``decoded`` is ``ORIGINAL``, ``yolo`` is
``YOLO_INFERRED``, and ``predicted`` has no offline analogue because
``clean`` interpolates using the frames *after* a gap, which live never
has.

Nothing here does I/O, and nothing here can end a session: every frame
is handled behind a blanket ``except``, and a frame that fails simply
ages every tag by one frame.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from collections import deque
from typing import Any, Callable, Deque, NamedTuple

import numpy as np

from yoto.constants import (
    COL_BOX_X1,
    COL_BOX_X2,
    COL_BOX_Y1,
    COL_BOX_Y2,
    COL_CENTER_X,
    COL_CENTER_Y,
    CORNER_COLS,
    ANCHOR_ALONE_SIDES,
    COL_CLF_BIT_MARGIN,
    COL_CLF_CONFIDENCE,
    COL_CLF_TAG_ID,
    DEFAULT_CLF_ADMIT_MAX_DOUBLE_FRAC,
    DEFAULT_CLF_ADMIT_MAX_SPEED_VIOL_FRAC,
    DEFAULT_CLF_MIN_MARGIN,
    DEFAULT_CLF_VERIFY_MAX_HAMMING,
    DEFAULT_MAX_SPEED_FRAC,
    HEADING_MIN_SAMPLES,
    LIVE_CLF_ADMIT_EVERY_S,
    LIVE_CLF_ADMIT_MIN_READS,
    LIVE_CLF_ADMIT_WINDOW_S,
    LIVE_CLF_MIN_CONF,
    LIVE_COLONY_MIN_DECODES,
    LIVE_HEADING_HISTORY,
    LIVE_HEADING_REFIT_S,
    LIVE_TAG_MISSING_S,
    MOTION_GATE_SIDES,
    MOTION_MAX_MISSES,
    MOTION_VMAX_SIDES,
)
from yoto.fill_motion import (
    _NEVER,
    MotionStepper,
    glue_offset,
    quad_angle,
    wrap_angle,
)

logger = logging.getLogger(__name__)

#: Recent frames kept to measure the frame interval.
_FRAME_RING: int = 32

#: Outsider classifier reads kept for admission scoring, at most.
_ADMIT_RING: int = 200_000

#: Longest frame span one glue-offset fit looks at.
_HEADING_SPAN: int = 100_000

#: How many recent tag sides the median radius is taken over.  Wide
#: enough to be stable across a few frames of one tag being clipped,
#: short enough to follow a zoom.
_SIDE_RING: int = 64

#: Frames sampled for the one-time frame-clock sanity check (F5): enough
#: to get a stable median interval without delaying the check noticeably.
_CLOCK_SAMPLE: int = 20

#: A plausible range for the median inter-frame interval, in seconds.
#: Outside it the clock is probably not in seconds at all (nanoseconds,
#: a device timebase, ...) rather than describing an unusual frame rate.
_CLOCK_SANE_RANGE: tuple[float, float] = (1e-4, 10.0)


class Position(NamedTuple):
    """Where a tag is, and how much of that was read rather than inferred."""

    x: float
    y: float
    #: ``"decoded"`` | ``"yolo"`` | ``"predicted"``
    source: str
    #: 0.0 for an observation on this frame; otherwise seconds since the
    #: last one.
    age_s: float
    #: Fill facts, only meaningful when ``source == "yolo"``: the tag had
    #: exactly one candidate box and that box exactly one candidate tag.
    unambiguous: bool = False
    #: The filling YOLO row's confidence (None if it carried none).
    box_conf: float | None = None


class TrackConfig(NamedTuple):
    """The estimator's knobs, read once per frame."""

    horizon_s: float
    max_speed: float
    fill: bool
    #: One switch for the whole estimate.  With this set, ``positions()``
    #: reports only what was decoded on the current frame: nothing is
    #: filled from a YOLO box and nothing is extrapolated.  It exists
    #: because turning the estimate off otherwise meant setting two
    #: unrelated knobs — ``fill`` false *and* ``horizon_s`` to zero — in
    #: two different widgets, which is a thing to get wrong rather than a
    #: thing to decide.
    no_interpolation: bool = False
    #: Use confident classifier reads of undecoded boxes as positions.
    clf_reads: bool = True
    #: Refuse a fill onto a box the classifier reads as another tag.
    clf_veto: bool = True
    #: Classifier confidence at or above which a read counts.
    clf_min_conf: float = LIVE_CLF_MIN_CONF
    #: How many tags the experiment holds; ``None`` = not given.
    nb_tags: int | None = None


#: Starting values.  Deliberately loose rather than tuned: ``yoto replay``
#: measures the real distribution for a given camera and colony, and the
#: defaults are tightened to it once measured.  A clamp below real ant
#: speeds would break honest tracks, which is worse than a clamp that
#: only catches misdecodes.
TRACK_DEFAULTS = TrackConfig(
    horizon_s=0.5,
    max_speed=500.0,
    fill=True,
    no_interpolation=False,
)


def _advance(
    xy: tuple[float, float],
    velocity: tuple[float, float] | None,
    elapsed: float,
    max_speed: float,
) -> tuple[float, float]:
    """*xy* moved along *velocity* for *elapsed* seconds, speed-clamped.

    The clamp exists to bound the absurd, not to model an ant: without
    it a single bad decode sets a velocity the horizon turns into a
    phantom tag on the far side of the arena.
    """
    if velocity is None or elapsed <= 0.0:
        return xy
    dx = velocity[0] * elapsed
    dy = velocity[1] * elapsed
    limit = max(0.0, max_speed) * elapsed
    dist = (dx * dx + dy * dy) ** 0.5
    if limit > 0.0 and dist > limit:
        scale = limit / dist
        dx *= scale
        dy *= scale
    return (xy[0] + dx, xy[1] + dy)


class TrackEstimator:
    """A :class:`~yoto.live.sinks.DetectionSink` that estimates positions.

    Registered **first** in the session's sink list, so the sinks that
    follow — the pickle and the browser view — see a frame the estimator
    has already consumed.

    The fill is ``clean``'s own motion fill run forward, one frame at a
    time (:class:`yoto.fill_motion.MotionStepper`): a fix to it reaches
    both.  What only live needs sits around it here: tags that appear
    mid-session, the tag side from recent quads, each ant's glue offset
    learned as the session runs, and predicted positions for a tag with
    no box.
    """

    def __init__(
        self,
        read_config: Callable[[], TrackConfig] | None = None,
        *,
        family_ok: Callable[[], bool] | None = None,
        codebook: Any = None,
    ) -> None:
        self._codebook = codebook
        self._read_config = read_config or (lambda: TRACK_DEFAULTS)
        #: Whether the classifier's tag family matches the session's; read
        #: every frame, so a family change from the page switches the
        #: classifier's reads and checks off at the next frame.
        self._family_ok = family_ok or (lambda: True)
        self._sides: Deque[float] = deque(maxlen=_SIDE_RING)
        self._now: float = 0.0
        #: What this frame produced, so ``positions()`` can report an
        #: observation as age 0 without re-deriving it.
        self._observed: dict[str, tuple[float, float, str]] = {}
        #: Per filled tag this frame: (unambiguous, box confidence).
        self._fill_info: dict[str, tuple[bool, float | None]] = {}
        self.frame_errors = 0
        self._clock_times: Deque[float] = deque(maxlen=_CLOCK_SAMPLE + 1)
        self._clock_checked = False
        #: Decodes a tag needs to be a colony member.  Below it a tag is
        #: reported on the frames it decodes and nothing more: no fill, no
        #: prediction, no classifier read — a one-off misdecode must not
        #: follow an ant through fills (and into a zone alert).
        self.colony_min_decodes = LIVE_COLONY_MIN_DECODES
        self._reset_tracks()

    def _reset_tracks(self) -> None:
        #: Tag key -> stepper column, and back.
        self._col: dict[str, int] = {}
        self._keys: list[str] = []
        self._stepper: MotionStepper | None = None
        #: Per column: last observation (decode or fill) position, time and
        #: frame, for predictions and for forgetting long-gone tags.
        self._obs: dict[int, tuple[float, float, float, int]] = {}
        #: Recent (frame, timestamp) pairs, for the frame interval.
        self._frame_times: Deque[tuple[int, float]] = deque(maxlen=_FRAME_RING)
        #: Per tag key: recent decodes ``(frame, x, y, tag angle)`` and the
        #: glue offset fitted from them (body heading = angle + offset).
        self._heading_ring: dict[str, Deque[tuple[int, float, float, float]]] = {}
        self._glue: dict[str, float] = {}
        #: When each tag's glue offset was last fitted; one fit per frame.
        self._refit_at: dict[str, float] = {}
        #: AprilTag decodes per tag key this session, and the keys with
        #: enough of them to be colony members (LIVE_COLONY_MIN_DECODES).
        self._decode_counts: dict[str, int] = {}
        self._decoded_keys: set[str] = set()
        #: Tag keys admitted from classifier reads (needs a number of tags).
        self._admitted_keys: set[str] = set()
        self.admitted: list[dict[str, Any]] = []
        #: Admitted ids the operator removed, and when: not re-admitted
        #: within LIVE_CLF_ADMIT_WINDOW_S.
        self._removed: dict[str, float] = {}
        #: Recent undecoded boxes the classifier reads as an id outside the
        #: colony: (frame, time, x, y, id, bit margin, logits row).
        self._outsider_reads: Deque[tuple[int, float, float, float, int, float, Any]]
        self._outsider_reads = deque(maxlen=_ADMIT_RING)
        self._last_admit: float | None = None
        #: Last time each tag key had a real position (decoded, read, filled).
        self._last_seen_t: dict[str, float] = {}

    # -- reading ------------------------------------------------------------

    @property
    def median_tag_side_px(self) -> float | None:
        """The fill's scale, from recent decoded corners.

        Measured tag size, not ant movement — the same rule ``clean``
        uses — so the gates follow the camera and the zoom without being
        configured.
        """
        if not self._sides:
            return None
        ordered = sorted(self._sides)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return 0.5 * (ordered[mid - 1] + ordered[mid])

    def set_codebook(self, codebook: Any) -> None:
        """The classifier's ``(n_ids, nbits)`` codebook, for admission."""
        self._codebook = codebook

    def tags_status(self, now: float | None = None) -> dict[str, Any]:
        """Tags seen against the number given, the missing and the admitted."""
        when = self._now if now is None else now
        cfg = self._config()
        missing = sorted(
            int(k)
            for k in self._decoded_keys | self._admitted_keys
            if when - self._last_seen_t.get(k, -math.inf) > LIVE_TAG_MISSING_S
        )
        return {
            "seen": len(self._decoded_keys | self._admitted_keys),
            "nb_tags": cfg.nb_tags,
            "missing": missing,
            "admitted": [dict(a) for a in self.admitted],
        }

    def remove_admitted(self, tag_id: int) -> bool:
        """Take an admitted id out of the colony; False if it was not admitted."""
        key = str(int(tag_id))
        if key not in self._admitted_keys:
            return False
        self._admitted_keys.discard(key)
        self.admitted = [a for a in self.admitted if a["tag_id"] != int(tag_id)]
        self._removed[key] = self._now
        logger.info("Admitted tag %s removed by the operator", key)
        return True

    @property
    def colony(self) -> set[int]:
        """Ids decoded this session, plus ids admitted from classifier reads."""
        return {int(k) for k in self._decoded_keys | self._admitted_keys}

    def _frame_dt(self) -> float | None:
        """Median seconds per frame number over the recent frames."""
        pairs = list(self._frame_times)
        rates = sorted(
            (t1 - t0) / (f1 - f0)
            for (f0, t0), (f1, t1) in zip(pairs, pairs[1:])
            if f1 > f0 and t1 > t0
        )
        if not rates:
            return None
        mid = len(rates) // 2
        return rates[mid] if len(rates) % 2 else 0.5 * (rates[mid - 1] + rates[mid])

    def positions(self, now: float | None = None) -> dict[str, Position]:
        """Every tag the estimator still has a position for.

        A tag with neither an observation nor a recent enough one to
        predict from is absent from the mapping, so the loop cannot act on
        a tag the estimator has given up on and "gone" needs no separate
        signal.
        """
        when = self._now if now is None else now
        cfg = self._config()
        out: dict[str, Position] = {}

        if cfg.no_interpolation:
            # Decoded positions only, and only for the frame just
            # handled: no fill, no extrapolation, and nothing that
            # outlives the frame it was read on.
            if now is not None and now > self._now:
                return {}
            return {
                key: Position(x, y, source, 0.0)
                for key, (x, y, source) in self._observed.items()
                if source == "decoded"
            }

        st = self._stepper
        fdt = self._frame_dt()
        # A tag below the colony floor has no column; it is reported on the
        # frames it decodes, and only then.
        since = max(0.0, when - self._now)
        if since <= cfg.horizon_s:
            for key, (x, y, source) in self._observed.items():
                if key not in self._col and source == "decoded":
                    out[key] = Position(x, y, "decoded", since)
        for key, j in self._col.items():
            seen = self._observed.get(key)
            if seen is not None:
                # An observation is only fresh as of the frame it came
                # from.  A caller asking about a later moment must not be
                # told every tag was just decoded.
                since = max(0.0, when - self._now)
                if since > cfg.horizon_s:
                    continue
                unambiguous, box_conf = (
                    self._fill_info.get(key, (False, None))
                    if seen[2] == "yolo"
                    else (False, None)
                )
                out[key] = Position(
                    seen[0], seen[1], seen[2], since, unambiguous, box_conf
                )
                continue
            obs = self._obs.get(j)
            if obs is None:
                continue
            x, y, t_obs, _f = obs
            age = when - t_obs
            if age > cfg.horizon_s:
                continue
            velocity = None
            if st is not None and fdt and np.isfinite(st.px[j]):
                velocity = (float(st.vx[j]) / fdt, float(st.vy[j]) / fdt)
            px, py = _advance((x, y), velocity, age, cfg.max_speed)
            out[key] = Position(px, py, "predicted", max(0.0, age))
        return out

    # -- sink protocol ------------------------------------------------------

    def handle(self, result: Any) -> None:
        """Consume one frame.  Must not raise."""
        try:
            self._handle(result)
        except Exception:
            self.frame_errors += 1
            # The governing priority puts the live session above the
            # estimate: a frame the estimator could not use ages every
            # tag by one frame, and nothing else happens.
            logger.debug("Track estimator failed on a frame", exc_info=True)

    def close(self) -> None:
        """Per-session teardown: forget every track."""
        self._sides.clear()
        self._observed.clear()
        self._fill_info.clear()
        self._now = 0.0
        self._clock_times.clear()
        self._clock_checked = False
        self._reset_tracks()

    # -- internals ----------------------------------------------------------

    def _config(self) -> TrackConfig:
        try:
            return self._read_config()
        except Exception:
            logger.debug("Track config read failed; using defaults", exc_info=True)
            return TRACK_DEFAULTS

    def _check_clock_units(self, now: float) -> None:
        """Warn once if the frame clock does not look like seconds.

        Every time-based knob here (``track_horizon_s``,
        ``track_max_speed``, ``age_s``) assumes ``result.timestamp`` is
        in seconds.  If the source hands back nanoseconds or a device
        timebase instead, the failure is silent and one-sided: every tag
        ages out on its first missed frame and extrapolation never runs.
        This is diagnostic only — it never raises, never ends the
        session, and fires at most once.
        """
        if self._clock_checked:
            return
        self._clock_times.append(now)
        if len(self._clock_times) <= _CLOCK_SAMPLE:
            return
        self._clock_checked = True
        times = list(self._clock_times)
        intervals = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
        if not intervals:
            return
        mid = len(intervals) // 2
        median = (
            intervals[mid]
            if len(intervals) % 2
            else 0.5 * (intervals[mid - 1] + intervals[mid])
        )
        lo, hi = _CLOCK_SANE_RANGE
        if not (lo <= median <= hi):
            logger.warning(
                "Frame timestamps look implausible for seconds (median "
                "interval %.6g over the last %d frames); the track "
                "estimator's time-based settings (track_horizon_s, "
                "track_max_speed, age_s) assume the frame clock is in "
                "seconds.",
                median,
                _CLOCK_SAMPLE,
            )

    def _column(self, key: str) -> int:
        j = self._col.get(key)
        if j is None:
            j = len(self._keys)
            self._col[key] = j
            self._keys.append(key)
            if self._stepper is not None:
                self._stepper.add_tags(1)
        return j

    def _forget(self, cols: list[int]) -> None:
        st = self._stepper
        for j in cols:
            self._obs.pop(j, None)
            if st is not None:
                st.px[j] = st.py[j] = np.nan
                st.vx[j] = st.vy[j] = 0.0
                st.hd[j] = np.nan
                st.last_seen[j] = _NEVER
                st.misses[j] = st.sightings[j] = 0
                st.step_px[j] = 0.0

    def _handle(self, result: Any) -> None:
        cfg = self._config()
        now = float(result.timestamp)
        frame = int(result.frame_number)
        self._check_clock_units(now)
        self._now = now
        self._observed = {}
        self._fill_info = {}
        if self._frame_times and frame <= self._frame_times[-1][0]:
            self._frame_times.clear()  # a new numbering: a new clock
        self._frame_times.append((frame, now))

        decodes: dict[str, tuple[float, float, float | None]] = {}
        for row in result.detection_rows:
            tag_id = row.get("tag_id")
            if tag_id is None:
                continue
            key = str(int(tag_id))
            x = float(row[COL_CENTER_X])
            y = float(row[COL_CENTER_Y])
            decodes[key] = (x, y, _tag_angle(row))
            count = self._decode_counts.get(key, 0) + 1
            self._decode_counts[key] = count
            if count >= self.colony_min_decodes:
                self._decoded_keys.add(key)
            side = _tag_side(row)
            if side is not None:
                self._sides.append(side)

        if cfg.no_interpolation:
            # Not merely unreported: no motion state may accumulate, or
            # switching the estimate back on mid-run would resume from
            # anchors laid down while it was off.
            for key, (x, y, _a) in decodes.items():
                self._observed[key] = (x, y, "decoded")
            self._stepper = None
            self._obs = {}
            return

        # Only colony members are tracked; the others are reported on the
        # frames they decode (below) and nothing more.
        colony = self._decoded_keys | self._admitted_keys
        tracked = {k: v for k, v in decodes.items() if k in colony}
        for key in tracked:
            self._column(key)
        side = self.median_tag_side_px
        if self._stepper is None:
            self._stepper = MotionStepper(len(self._keys), side or 1.0)
        st = self._stepper
        if side is not None:
            st.side = side
        m = len(self._keys)

        # Forget what live can no longer trust: a tag unseen for longer than
        # the motion fill would keep it (MOTION_MAX_MISSES frames, in time,
        # so a stalled feed counts too) must not start a fill, since a box
        # near where it was long ago is another ant.  Motion terms only:
        # the horizon governs predicted positions, nothing else.
        fdt = self._frame_dt()
        keep_s = MOTION_MAX_MISSES * fdt if fdt else math.inf
        stale = [
            j for j, (_x, _y, t_obs, _f) in self._obs.items() if now - t_obs > keep_s
        ]
        if stale:
            self._forget(stale)

        dec_x = np.full(m, np.nan)
        dec_y = np.full(m, np.nan)
        heading = np.full(m, np.nan)
        for key, (x, y, angle) in tracked.items():
            j = self._col[key]
            dec_x[j], dec_y[j] = x, y
            self._remember_decode(key, frame, x, y, angle)
            offset = self._glue.get(key)
            if offset is not None and angle is not None:
                heading[j] = wrap_angle(angle + offset)
        self._maybe_refit(now, side)

        boxes, confs, clf_ids, clf_confs = self._candidates(result.yolo_rows)
        use_clf = bool(self._family_ok()) and side is not None
        confident = clf_confs >= cfg.clf_min_conf  # NaN compares False
        reads: dict[str, int] = {}
        if use_clf and cfg.clf_reads and side is not None:
            reads = self._classified_reads(
                boxes, clf_ids, confident, decodes, frame, now, side, cfg
            )
        for key, k in reads.items():
            j = self._column(key)
            if j >= m:  # an admitted id seen for the first time
                dec_x = np.append(dec_x, np.nan)
                dec_y = np.append(dec_y, np.nan)
                heading = np.append(heading, np.nan)
                m += 1
            dec_x[j], dec_y[j] = float(boxes[k][0]), float(boxes[k][1])
        keep = np.ones(len(boxes), bool)
        keep[list(reads.values())] = False
        read_xy = {
            key: (float(boxes[k][0]), float(boxes[k][1])) for key, k in reads.items()
        }
        boxes = boxes[keep]
        confs = [c for c, kk in zip(confs, keep) if kk]
        box_read = None
        tag_ids = None
        if use_clf and cfg.clf_veto:
            box_read = np.where(confident[keep], clf_ids[keep], -1).astype(np.int64)
            tag_ids = np.asarray([int(k) for k in self._keys], np.int64)
        if not cfg.fill or side is None:
            boxes = np.zeros((0, 2))
            confs = []
            box_read = None
        r = st.step(
            frame,
            dec_x,
            dec_y,
            boxes,
            np.arange(len(boxes), dtype=np.int64),
            heading=heading,
            box_read=box_read,
            tag_ids=tag_ids,
        )
        for key, (x, y, _a) in decodes.items():
            self._observed[key] = (x, y, "decoded")
            col = self._col.get(key)
            if col is not None:
                self._obs[col] = (x, y, now, frame)
        for key, (x, y) in read_xy.items():
            self._observed[key] = (x, y, "classified")
            self._obs[self._col[key]] = (x, y, now, frame)
        self._collect_outsiders(result, frame, now)
        if use_clf and cfg.clf_reads:
            self._maybe_admit(now, side, cfg)
        for j, b, unamb in zip(r.filled, r.box, r.unambiguous):
            key = self._keys[int(j)]
            bx, by = float(boxes[b][0]), float(boxes[b][1])
            self._observed[key] = (bx, by, "yolo")
            self._obs[int(j)] = (bx, by, now, frame)
            self._fill_info[key] = (bool(unamb), confs[int(b)])
        for key in self._observed:
            self._last_seen_t[key] = now

    def _candidates(
        self, yolo_rows: list[dict[str, Any]]
    ) -> tuple[np.ndarray, list[float | None], np.ndarray, np.ndarray]:
        """Centres and confidences of this frame's *undecoded* boxes.

        A box that decoded belongs to the tag that decoded from it, so it
        is never a fill candidate.
        """
        xy: list[tuple[float, float]] = []
        confs: list[float | None] = []
        clf_ids: list[int] = []
        clf_confs: list[float] = []
        for row in yolo_rows:
            if row.get("decoded"):
                continue
            conf = row.get("confidence")
            conf = None if conf is None else float(conf)
            if COL_CENTER_X in row and COL_CENTER_Y in row:
                xy.append((float(row[COL_CENTER_X]), float(row[COL_CENTER_Y])))
            elif all(
                c in row for c in (COL_BOX_X1, COL_BOX_Y1, COL_BOX_X2, COL_BOX_Y2)
            ):
                xy.append(
                    (
                        0.5 * (float(row[COL_BOX_X1]) + float(row[COL_BOX_X2])),
                        0.5 * (float(row[COL_BOX_Y1]) + float(row[COL_BOX_Y2])),
                    )
                )
            else:
                continue
            confs.append(conf)
            cid = row.get(COL_CLF_TAG_ID)
            cconf = row.get(COL_CLF_CONFIDENCE)
            if cid is not None and cconf is not None and cconf == cconf:
                clf_ids.append(int(cid))
                clf_confs.append(float(cconf))
            else:
                clf_ids.append(-1)
                clf_confs.append(float("nan"))
        arr = np.asarray(xy, float).reshape(-1, 2)
        return (
            arr,
            confs,
            np.asarray(clf_ids, np.int64),
            np.asarray(clf_confs, float),
        )

    def _classified_reads(
        self,
        boxes: np.ndarray,
        clf_ids: np.ndarray,
        confident: np.ndarray,
        decodes: dict[str, Any],
        frame: int,
        now: float,
        side: float,
        cfg: TrackConfig,
    ) -> dict[str, int]:
        """Boxes the classifier reads confidently, as ``{tag key: box}``.

        ``clean``'s anchor rules on one frame (``_add_anchors``): a tag read
        on two boxes gives no read, nor does a box with another box within
        ``ANCHOR_ALONE_SIDES`` tag sides.  Live adds what it can check
        without later frames: the tag must be a colony id (decoded this
        session, or admitted), not decoded on this frame, and within reach
        of where it was last seen if that was within the horizon.
        """
        cand = np.flatnonzero(confident & (clf_ids >= 0))
        if len(cand) == 0:
            return {}
        ids, counts = np.unique(clf_ids[cand], return_counts=True)
        single = set(int(i) for i in ids[counts == 1])
        colony = self._decoded_keys | self._admitted_keys
        alone = ANCHOR_ALONE_SIDES * side
        out: dict[str, int] = {}
        for k in cand:
            tag = int(clf_ids[k])
            key = str(tag)
            if tag not in single or key not in colony or key in decodes:
                continue
            d = np.hypot(boxes[:, 0] - boxes[k, 0], boxes[:, 1] - boxes[k, 1])
            d[k] = np.inf
            if (d <= alone).any():
                continue
            j = self._col.get(key)
            obs = None if j is None else self._obs.get(j)
            # Any position the motion fill still holds is checked; one it
            # has forgotten (long gone) may be read anywhere.
            if obs is not None:
                frames = max(frame - obs[3], 1)
                reach = (MOTION_VMAX_SIDES * frames + MOTION_GATE_SIDES) * side
                if math.hypot(boxes[k, 0] - obs[0], boxes[k, 1] - obs[1]) > reach:
                    continue
            out[key] = int(k)
        return out

    # -- admission ----------------------------------------------------------

    def _collect_outsiders(self, result: Any, frame: int, now: float) -> None:
        """Keep the classifier's reads of ids outside the colony, for scoring."""
        logits = getattr(result, "clf_logits", None)
        if logits is None or self._codebook is None:
            return
        colony = self._decoded_keys | self._admitted_keys
        for i, row in enumerate(result.yolo_rows):
            if row.get("decoded"):
                continue
            cid = row.get(COL_CLF_TAG_ID)
            margin = row.get(COL_CLF_BIT_MARGIN)
            if cid is None or margin is None or int(cid) < 0 or i >= len(logits):
                continue
            # Only legible reads can ever count (read_support's margin test),
            # so only those are kept: the ring stays small and cheap to score.
            if str(int(cid)) in colony or not float(margin) >= DEFAULT_CLF_MIN_MARGIN:
                continue
            xy = self._candidates([row])[0]
            if not len(xy):
                continue
            self._outsider_reads.append(
                (
                    frame,
                    now,
                    float(xy[0][0]),
                    float(xy[0][1]),
                    int(cid),
                    float(margin),
                    np.asarray(logits[i], np.float32),
                )
            )

    def _maybe_admit(self, now: float, side: float | None, cfg: TrackConfig) -> None:
        if self._last_admit is not None and now - self._last_admit < (
            LIVE_CLF_ADMIT_EVERY_S
        ):
            return
        self.admit_now(now, side=side, cfg=cfg)

    def admit_now(
        self,
        now: float,
        *,
        side: float | None = None,
        cfg: TrackConfig | None = None,
    ) -> list[int]:
        """Score the outsider reads with ``clean``'s ``read_support``.

        Only with a number of tags, while fewer are known: an id passes
        with clean's double-place and speed thresholds and at least
        ``LIVE_CLF_ADMIT_MIN_READS`` legible reads, best supported first,
        no more than the shortfall.  Unlike clean, an id AprilTag never
        decoded may pass: that is the point.  Returns the ids admitted.
        """
        import pandas as pd

        from yoto.fill_tracklets import read_support

        cfg = cfg or self._config()
        side = side if side is not None else self.median_tag_side_px
        self._last_admit = now
        colony = self._decoded_keys | self._admitted_keys
        if (
            not cfg.nb_tags
            or len(colony) >= cfg.nb_tags
            or self._codebook is None
            or side is None
        ):
            return []
        cutoff = now - LIVE_CLF_ADMIT_WINDOW_S
        while self._outsider_reads and self._outsider_reads[0][1] < cutoff:
            self._outsider_reads.popleft()
        rows = [r for r in self._outsider_reads if str(r[4]) not in colony]
        if not rows:
            return []
        df = pd.DataFrame(
            {
                COL_CENTER_X: [r[2] for r in rows],
                COL_CENTER_Y: [r[3] for r in rows],
                COL_CLF_TAG_ID: [r[4] for r in rows],
            },
            index=pd.Index([r[0] for r in rows], name="frame"),
        )
        margins = np.asarray([r[5] for r in rows], np.float32)
        logits = np.stack([r[6] for r in rows])
        candidates = sorted(
            {
                r[4]
                for r in rows
                if now - self._removed.get(str(r[4]), -math.inf)
                > LIVE_CLF_ADMIT_WINDOW_S
            }
        )
        support = read_support(
            df,
            logits,
            np.asarray(self._codebook, np.float32),
            margins,
            candidates,
            min_margin=DEFAULT_CLF_MIN_MARGIN,
            max_hamming=DEFAULT_CLF_VERIFY_MAX_HAMMING,
            v_max=DEFAULT_MAX_SPEED_FRAC * side,
        )
        good = sorted(
            (
                (t, sup)
                for t, sup in support.items()
                if sup["reads"] >= LIVE_CLF_ADMIT_MIN_READS
                and sup["double_frac"] <= DEFAULT_CLF_ADMIT_MAX_DOUBLE_FRAC
                and sup["speed_viol_frac"] <= DEFAULT_CLF_ADMIT_MAX_SPEED_VIOL_FRAC
            ),
            key=lambda ts: -ts[1]["reads"],
        )[: max(0, int(cfg.nb_tags) - len(colony))]
        utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out = []
        for t, sup in good:
            key = str(int(t))
            self._admitted_keys.add(key)
            entry = {
                "tag_id": int(t),
                "reads": int(sup["reads"]),
                "double_frac": round(float(sup["double_frac"]), 4),
                "speed_viol_frac": round(float(sup["speed_viol_frac"]), 4),
                "utc": utc,
            }
            self.admitted.append(entry)
            out.append(int(t))
            logger.info(
                "tag %d admitted from %d classifier reads", int(t), entry["reads"]
            )
        return out

    # -- body heading -------------------------------------------------------

    def _remember_decode(
        self, key: str, frame: int, x: float, y: float, angle: float | None
    ) -> None:
        if angle is None:
            return
        ring = self._heading_ring.get(key)
        if ring is None:
            ring = self._heading_ring[key] = deque(maxlen=LIVE_HEADING_HISTORY)
        ring.append((frame, x, y, angle))

    def _maybe_refit(self, now: float, side: float | None) -> None:
        """Refit one tag's glue offset with clean's ``glue_offset``.

        At most one tag per frame, each at most every
        ``LIVE_HEADING_REFIT_S`` seconds, from its own recent decodes, so
        the fits never stall detection.  Causal: a decode needs
        ``HEADING_HALF_WINDOW`` frames of decodes after it, so the fit lags
        by that much.
        """
        if side is None:
            return
        due = [
            k
            for k, ring in self._heading_ring.items()
            if len(ring) >= HEADING_MIN_SAMPLES
            and now - self._refit_at.get(k, -math.inf) >= LIVE_HEADING_REFIT_S
        ]
        if not due:
            return
        key = min(due, key=lambda k: self._refit_at.get(k, -math.inf))
        self._refit_at[key] = now
        ring = self._heading_ring[key]
        frames = np.fromiter((r[0] for r in ring), np.int64)
        keep = frames >= int(frames[-1]) - _HEADING_SPAN + 1
        rows = [r for r, k in zip(ring, keep) if k]
        f0 = rows[0][0]
        n = rows[-1][0] - f0 + 1
        if len(rows) < HEADING_MIN_SAMPLES or n <= 0:
            return
        x = np.full(n, np.nan)
        y = np.full(n, np.nan)
        ang = np.full(n, np.nan)
        dec = np.zeros(n, bool)
        for f, xx, yy, aa in rows:
            k = f - f0
            if 0 <= k < n:
                x[k], y[k], ang[k], dec[k] = xx, yy, aa, True
        off = glue_offset(x, y, ang, dec, side)
        if off is not None:
            self._glue[key] = off


def _tag_side(row: dict[str, Any]) -> float | None:
    """One decoded tag's side length in pixels, from its corners."""
    if not all(c in row for c in CORNER_COLS):
        return None
    pts = [
        (float(row[CORNER_COLS[i * 2]]), float(row[CORNER_COLS[i * 2 + 1]]))
        for i in range(4)
    ]
    total = 0.0
    for i in range(4):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % 4]
        total += ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
    side = total / 4.0
    return side if side > 0.0 else None


def _tag_angle(row: dict[str, Any]) -> float | None:
    """The tag's "up" direction from its corners, as ``clean`` measures it."""
    try:
        c = {k: float(row[k]) for k in CORNER_COLS}
    except (KeyError, TypeError, ValueError):
        return None
    angle = float(quad_angle(c))
    return angle if math.isfinite(angle) else None
