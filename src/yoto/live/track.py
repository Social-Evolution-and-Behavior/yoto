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
from collections import deque
from typing import Any, Callable, Deque, NamedTuple

from yoto.constants import (
    COL_BOX_X1,
    COL_BOX_X2,
    COL_BOX_Y1,
    COL_BOX_Y2,
    COL_CENTER_X,
    COL_CENTER_Y,
    CORNER_COLS,
)

logger = logging.getLogger(__name__)

#: Longest velocity window the ring has to serve, so the ring is sized
#: once rather than rebuilt when ``track_window`` is edited live.
_MAX_WINDOW: int = 10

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


class TrackConfig(NamedTuple):
    """The estimator's knobs, read once per frame."""

    horizon_s: float
    window: int
    max_speed: float
    fill: bool
    fill_multiplier: float
    fill_max_chain: int
    fill_max_drift: float
    #: One switch for the whole estimate.  With this set, ``positions()``
    #: reports only what was decoded on the current frame: nothing is
    #: filled from a YOLO box and nothing is extrapolated.  It exists
    #: because turning the estimate off otherwise meant setting two
    #: unrelated knobs — ``fill`` false *and* ``horizon_s`` to zero — in
    #: two different widgets, which is a thing to get wrong rather than a
    #: thing to decide.
    no_interpolation: bool = False


#: Starting values.  Deliberately loose rather than tuned: ``yoto replay``
#: measures the real distribution for a given camera and colony, and the
#: defaults are tightened to it once measured.  A clamp below real ant
#: speeds would break honest tracks, which is worse than a clamp that
#: only catches misdecodes.
TRACK_DEFAULTS = TrackConfig(
    horizon_s=0.5,
    window=3,
    max_speed=500.0,
    fill=True,
    fill_multiplier=2.0,
    fill_max_chain=10,
    fill_max_drift=5.0,
    no_interpolation=False,
)


class _Track:
    """One tag's state: a ring of decodes, and the two anchors."""

    __slots__ = ("ring", "fill_xy", "fill_t", "chain")

    def __init__(self) -> None:
        #: ``(timestamp, x, y)`` for the last decodes, oldest first.
        self.ring: Deque[tuple[float, float, float]] = deque(maxlen=_MAX_WINDOW)
        #: Where the current fill chain has reached, or ``None`` when no
        #: chain is running.  A chain stopped by the ``fill_max_chain``
        #: cap leaves this frozen at its last value — not ``None`` —
        #: until a decode resets it.  Never an input to the velocity fit.
        self.fill_xy: tuple[float, float] | None = None
        self.fill_t: float = 0.0
        self.chain: int = 0

    # -- the decoded anchor -------------------------------------------------

    @property
    def decoded_xy(self) -> tuple[float, float] | None:
        if not self.ring:
            return None
        _, x, y = self.ring[-1]
        return (x, y)

    @property
    def decoded_t(self) -> float:
        return self.ring[-1][0] if self.ring else 0.0

    # -- the fill anchor ----------------------------------------------------

    @property
    def anchor_xy(self) -> tuple[float, float] | None:
        """Where the next match searches around.

        With no chain running this *is* the decoded anchor, so the first
        missed frame searches around the last decode.
        """
        return self.fill_xy if self.fill_xy is not None else self.decoded_xy

    @property
    def anchor_t(self) -> float:
        return self.fill_t if self.fill_xy is not None else self.decoded_t

    # -- transitions --------------------------------------------------------

    def observe_decode(self, t: float, x: float, y: float, horizon_s: float) -> None:
        """A decode resets everything.

        Re-reading the barcode is proof of identity, which is the one
        thing a fill never supplies.

        A decode arriving after the tag had already aged out starts a new
        track rather than continuing the old one: a velocity fitted
        across the absence would interpolate over frames nobody saw,
        which is exactly what live never gets to do.
        """
        if self.ring and t - self.ring[-1][0] > horizon_s:
            self.ring.clear()
        self.ring.append((t, x, y))
        self.fill_xy = None
        self.fill_t = 0.0
        self.chain = 0

    def observe_fill(self, t: float, x: float, y: float) -> None:
        """A fill moves only the fill anchor, never the ring."""
        self.fill_xy = (x, y)
        self.fill_t = t
        self.chain += 1

    def end_chain(self) -> None:
        self.fill_xy = None
        self.fill_t = 0.0
        self.chain = 0

    # -- velocity -----------------------------------------------------------

    def velocity(self, window: int) -> tuple[float, float] | None:
        """Least-squares fit over the last *window* decodes, or ``None``.

        Not the last two: at 5 fps a couple of pixels of centre jitter
        becomes a large velocity error, and that error is what the
        horizon multiplies.
        """
        n = max(2, min(int(window), _MAX_WINDOW))
        points = list(self.ring)[-n:]
        if len(points) < 2:
            return None
        ts = [p[0] for p in points]
        mean_t = sum(ts) / len(ts)
        denom = sum((t - mean_t) ** 2 for t in ts)
        if denom <= 0.0:
            # Every decode carries the same timestamp: no time has passed,
            # so no velocity is measurable.
            return None
        mean_x = sum(p[1] for p in points) / len(points)
        mean_y = sum(p[2] for p in points) / len(points)
        vx = sum((p[0] - mean_t) * (p[1] - mean_x) for p in points) / denom
        vy = sum((p[0] - mean_t) * (p[2] - mean_y) for p in points) / denom
        return (vx, vy)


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
    """

    def __init__(self, read_config: Callable[[], TrackConfig] | None = None) -> None:
        self._read_config = read_config or (lambda: TRACK_DEFAULTS)
        self._tracks: dict[str, _Track] = {}
        self._sides: Deque[float] = deque(maxlen=_SIDE_RING)
        self._now: float = 0.0
        #: What this frame produced, so ``positions()`` can report an
        #: observation as age 0 without re-deriving it.
        self._observed: dict[str, tuple[float, float, str]] = {}
        self.frame_errors = 0
        #: Timestamps sampled for the one-time frame-clock sanity check
        #: (F5), and whether that check has already run this session.
        self._clock_times: Deque[float] = deque(maxlen=_CLOCK_SAMPLE + 1)
        self._clock_checked = False

    # -- reading ------------------------------------------------------------

    @property
    def median_tag_side_px(self) -> float | None:
        """The fill radius' calibration, from recent decoded corners.

        Measured tag size, not ant movement — the same rule ``clean``
        uses — so the radius follows the camera and the zoom without
        being configured.
        """
        if not self._sides:
            return None
        ordered = sorted(self._sides)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return 0.5 * (ordered[mid - 1] + ordered[mid])

    def positions(self, now: float | None = None) -> dict[str, Position]:
        """Every tag the estimator still has a position for.

        A tag with neither a decode nor a fill to keep it alive is absent
        from the mapping, so the loop cannot act on a tag the estimator
        has given up on and "gone" needs no separate signal.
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

        for key, track in self._tracks.items():
            seen = self._observed.get(key)
            if seen is not None:
                # An observation is only fresh as of the frame it came
                # from.  A caller asking about a later moment — a stalled
                # detection thread, a loop polling on its own clock —
                # must not be told every tag was just decoded.
                since = max(0.0, when - self._now)
                if since > cfg.horizon_s:
                    continue
                out[key] = Position(seen[0], seen[1], seen[2], since)
                continue
            anchor = track.decoded_xy
            if anchor is None:
                continue
            age = when - track.decoded_t
            if age > cfg.horizon_s:
                continue
            x, y = _advance(anchor, track.velocity(cfg.window), age, cfg.max_speed)
            out[key] = Position(x, y, "predicted", max(0.0, age))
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
        self._tracks.clear()
        self._sides.clear()
        self._observed.clear()
        self._now = 0.0
        self._clock_times.clear()
        self._clock_checked = False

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

    def _handle(self, result: Any) -> None:
        cfg = self._config()
        now = float(result.timestamp)
        self._check_clock_units(now)
        self._now = now
        self._observed = {}

        for row in result.detection_rows:
            tag_id = row.get("tag_id")
            if tag_id is None:
                continue
            key = str(int(tag_id))
            x = float(row[COL_CENTER_X])
            y = float(row[COL_CENTER_Y])
            self._tracks.setdefault(key, _Track()).observe_decode(
                now, x, y, cfg.horizon_s
            )
            self._observed[key] = (x, y, "decoded")
            side = _tag_side(row)
            if side is not None:
                self._sides.append(side)

        self._fill(now, result.yolo_rows, cfg)

    def _candidates(self, yolo_rows: list[dict[str, Any]]) -> list[tuple[float, float]]:
        """Centres of this frame's *undecoded* boxes.

        A box that decoded belongs to the tag that decoded from it, so it
        is never a fill candidate.
        """
        out: list[tuple[float, float]] = []
        for row in yolo_rows:
            if row.get("decoded"):
                continue
            if COL_CENTER_X in row and COL_CENTER_Y in row:
                out.append((float(row[COL_CENTER_X]), float(row[COL_CENTER_Y])))
            elif all(
                c in row for c in (COL_BOX_X1, COL_BOX_Y1, COL_BOX_X2, COL_BOX_Y2)
            ):
                out.append(
                    (
                        0.5 * (float(row[COL_BOX_X1]) + float(row[COL_BOX_X2])),
                        0.5 * (float(row[COL_BOX_Y1]) + float(row[COL_BOX_Y2])),
                    )
                )
        return out

    def _fill(
        self, now: float, yolo_rows: list[dict[str, Any]], cfg: TrackConfig
    ) -> None:
        """Match undecoded boxes to tags that failed to decode this frame.

        Greedy, nearest pair first, each box to at most one tag and each
        tag at most one box.  A tag that ends the frame unmatched ends its
        chain and falls through to extrapolation.
        """
        if cfg.no_interpolation:
            # Not merely unreported: no chain state may accumulate, or
            # switching the estimate back on mid-run would resume from
            # anchors laid down while it was off.
            for track in self._tracks.values():
                track.end_chain()
            return

        pending = [k for k in self._tracks if k not in self._observed]
        if not pending:
            return

        max_chain = max(0, int(cfg.fill_max_chain))
        # A tag over the cap is disqualified until a real decode resets its
        # chain (via ``observe_decode``) — it must not be re-enabled by the
        # ``end_chain`` below, or the cap would only ever hold for one frame.
        capped = {k for k in pending if self._tracks[k].chain >= max_chain}

        side = self.median_tag_side_px
        boxes = self._candidates(yolo_rows) if cfg.fill else []
        pairs: list[tuple[float, str, int]] = []

        if boxes and side is not None and side > 0.0:
            radius = side * max(0.0, cfg.fill_multiplier)
            drift_cap = side * max(0.0, cfg.fill_max_drift)
            for key in pending:
                if key in capped:
                    continue
                track = self._tracks[key]
                if track.chain <= 0 and now - track.decoded_t > cfg.horizon_s:
                    # A chain may only START on a tag that is still live.
                    # Neither bound catches this: drift is measured from the
                    # decoded anchor with no time term, and the chain count
                    # is zero precisely because the chain is beginning.  A
                    # box near where a tag was seen an hour ago is a
                    # different ant.
                    continue
                anchor = track.anchor_xy
                decoded = track.decoded_xy
                if anchor is None or decoded is None:
                    continue
                expect = _advance(
                    anchor,
                    track.velocity(cfg.window),
                    now - track.anchor_t,
                    cfg.max_speed,
                )
                for index, (bx, by) in enumerate(boxes):
                    dist = ((bx - expect[0]) ** 2 + (by - expect[1]) ** 2) ** 0.5
                    if dist > radius:
                        continue
                    drift = ((bx - decoded[0]) ** 2 + (by - decoded[1]) ** 2) ** 0.5
                    if drift > drift_cap:
                        # A chain of small, individually plausible steps is
                        # how a track walks onto the wrong ant; the chain
                        # count alone cannot see it.
                        continue
                    pairs.append((dist, key, index))

        # Sorting on (distance, key, index) rather than distance alone
        # keeps the outcome identical across runs when two candidates tie.
        pairs.sort()
        taken_tags: set[str] = set()
        taken_boxes: set[int] = set()
        for dist, key, index in pairs:
            if key in taken_tags or index in taken_boxes:
                continue
            taken_tags.add(key)
            taken_boxes.add(index)
            bx, by = boxes[index]
            self._tracks[key].observe_fill(now, bx, by)
            self._observed[key] = (bx, by, "yolo")

        for key in pending:
            if key not in taken_tags and key not in capped:
                self._tracks[key].end_chain()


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
