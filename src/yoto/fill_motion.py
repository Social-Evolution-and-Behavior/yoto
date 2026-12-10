"""Motion fill: the YOLO-fill step of the default clean.

Every undecoded YOLO box is a candidate position for a tag that was not read
on that frame.  The legacy fill searched a fixed circle (``tag side x
--tag-size-multiplier``) around the tag's last position: x2 loses fast ants,
x10 hops between still ones.  Here each tag is tracked with a position and a
velocity, and the search is centred on where the tag should be now:

* **Prediction.**  An alpha-beta filter: last position + velocity x frames
  unseen.  The velocity slows by ``MOTION_DAMP`` a frame while the tag is
  unseen, is capped at ``MOTION_VMAX_SIDES`` tag sides a frame, and is barely
  trusted until it has predicted the tag's moves (``MOTION_TRUST_START``,
  growing to full over ``MOTION_MATURITY`` sightings in a row that it
  predicted, see ``MOTION_CONSISTENT_FRAC``).  A decode does not reset the
  trust; a move the velocity did not predict, or a long gap, does.
* **Search radius.**  ``MOTION_GATE_SIDES`` tag sides, growing with frames
  unseen and with recent speed.  With a body heading (see
  :func:`body_heading`) the distance is measured in the ant's frame: longer
  reach ahead, shorter behind and sideways.
* **Still ants are protected.**  A prediction may not take a box sitting on
  another live track's position, and tracks seen within ``MOTION_MATURITY``
  frames choose their box before the others; inside each group the closest
  tag-box pair is matched first.
* **Two passes, conservative merge.**  A forward and a backward pass, each
  started from the decodes only.  A cell both passes fill with the same box,
  or only one pass fills, is kept; a cell they fill with different boxes is
  dropped.  A box given to two tags stays with the tag nearer in frames to
  one of its own decodes.  Nothing else is wiped.
* **Classifier (optional).**  A box the classifier confidently reads as
  another tag is forbidden.

The design follows the trajectory reconstruction of hydra-suite's trackerkit
(damped constant-velocity prediction, prediction-centred gates, established
tracks first, independent passes merged conservatively).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from yoto.constants import (
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    HEADING_GATE_BACKWARD,
    HEADING_GATE_FORWARD,
    HEADING_GATE_LATERAL,
    HEADING_HALF_WINDOW,
    HEADING_MIN_MOVE_SIDES,
    HEADING_MIN_SAMPLES,
    MOTION_BETA,
    MOTION_CONSISTENT_FRAC,
    MOTION_DAMP,
    MOTION_GATE_SIDES,
    MOTION_GATE_SPEED,
    MOTION_GATE_UNSEEN,
    MOTION_MATURITY,
    MOTION_MAX_MISSES,
    MOTION_PROTECT_SIDES,
    MOTION_STEP_EMA,
    MOTION_TRUST_START,
    MOTION_VMAX_SIDES,
)

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]

#: The glue-offset search grid (one degree) and the kernel sharpness.
_HEADING_GRID = np.linspace(-np.pi, np.pi, 360, endpoint=False)
_HEADING_KERNEL_POWER = 8
#: Samples within this angle of the densest direction give the offset.
_HEADING_PEAK_HALF_WIDTH = np.pi / 4
#: Unseen frames and speed (tag sides / frame) stop widening the gate here.
_GATE_TERM_CAP = 2.0
#: "Never seen" for frame counters.
_NEVER = -(10**9)
_CORNERS = ("c0x", "c0y", "c1x", "c1y", "c2x", "c2y", "c3x", "c3y")


def wrap_angle(a: Any) -> Any:
    """Wrap angles (radians) into [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def tag_angle(frame_data: pd.DataFrame, tag_id: Any) -> FloatArray:
    """The tag's "up" direction on every frame with a quad, NaN elsewhere.

    From the bottom-edge midpoint to the top-edge midpoint of the decoded
    quad (corners ``lb-rb-rt-lt``), in image coordinates, radians.
    """
    if any((tag_id, k) not in frame_data.columns for k in _CORNERS):
        return np.full(len(frame_data.index), np.nan)
    return quad_angle({k: frame_data[(tag_id, k)].to_numpy(float) for k in _CORNERS})


def quad_angle(c: Any) -> Any:
    """The "up" direction of quads given as a mapping of corner columns.

    Works on scalars or arrays; shared by :func:`tag_angle` and live.
    """
    ux = (c["c2x"] + c["c3x"] - c["c0x"] - c["c1x"]) / 2
    uy = (c["c2y"] + c["c3y"] - c["c0y"] - c["c1y"]) / 2
    return np.arctan2(uy, ux)


def glue_offset(
    x: FloatArray,
    y: FloatArray,
    angle: FloatArray,
    decoded: np.ndarray[Any, np.dtype[np.bool_]],
    side: float,
) -> float | None:
    """Angle from the tag's "up" to the ant's walking direction, or None.

    Walking direction is the step between the decodes ``HEADING_HALF_WINDOW``
    frames before and after a decode, over at least
    ``HEADING_MIN_MOVE_SIDES`` tag sides.  Ants mostly walk forward, so the
    densest difference between walking direction and tag angle is the angle
    the tag was glued at.  Only decodes are used: a wrong fill would add a
    wrong direction.
    """
    n, k = len(x), HEADING_HALF_WINDOW
    if n <= 2 * k:
        return None
    ok = np.zeros(n, bool)
    ok[k:-k] = decoded[2 * k :] & decoded[: -2 * k] & decoded[k:-k]
    dx = np.zeros(n)
    dy = np.zeros(n)
    dx[k:-k] = x[2 * k :] - x[: -2 * k]
    dy[k:-k] = y[2 * k :] - y[: -2 * k]
    ok &= np.isfinite(angle) & (np.hypot(dx, dy) >= HEADING_MIN_MOVE_SIDES * side)
    if ok.sum() < HEADING_MIN_SAMPLES:
        return None
    s = wrap_angle(np.arctan2(dy[ok], dx[ok]) - angle[ok])
    dens = (np.cos(wrap_angle(_HEADING_GRID[:, None] - s[None, :])).clip(0)) ** (
        _HEADING_KERNEL_POWER
    )
    peak = _HEADING_GRID[dens.sum(1).argmax()]
    near = s[np.abs(wrap_angle(s - peak)) < _HEADING_PEAK_HALF_WIDTH]
    return float(np.arctan2(np.sin(near).mean(), np.cos(near).mean()))


def body_heading(
    frame_data: pd.DataFrame,
    id_list: Any,
    ass: np.ndarray[Any, Any],
    side: float,
) -> tuple[FloatArray, dict[int, float]]:
    """Body heading ``(n_frames, n_tags)`` on decoded cells, NaN elsewhere.

    Heading = tag angle + the ant's glue offset (:func:`glue_offset`).
    Returns the array and the offsets found, by tag id (radians).
    """
    n, m = ass.shape
    out = np.full((n, m), np.nan)
    offsets: dict[int, float] = {}
    for j, tid in enumerate(id_list):
        decoded = ass[:, j] == ASS_TYPE_ORIGINAL
        th = tag_angle(frame_data, tid)
        th[~decoded] = np.nan
        x = frame_data[(tid, COL_CENTER_X)].to_numpy(float)
        y = frame_data[(tid, COL_CENTER_Y)].to_numpy(float)
        off = glue_offset(x, y, th, decoded, side)
        if off is None:
            continue
        offsets[int(tid)] = off
        out[:, j] = wrap_angle(th + off)
    return out, offsets


def _greedy_pairs(cost: FloatArray) -> list[tuple[int, int]]:
    """Closest pair first, each row and column used once; inf = forbidden."""
    pairs: list[tuple[int, int]] = []
    c = cost.copy()
    while np.isfinite(c).any():
        a, b = divmod(int(np.argmin(c)), c.shape[1])
        pairs.append((a, b))
        c[a, :] = np.inf
        c[:, b] = np.inf
    return pairs


class StepResult(NamedTuple):
    """What one :meth:`MotionStepper.step` filled."""

    #: Tag columns filled this frame.
    filled: IntArray
    #: Per filled column: index of its box in this frame's *boxes*.
    box: IntArray
    #: Per filled column: its tag could reach only that box and that box
    #: only that tag (one finite cost in the row and in the column).
    unambiguous: np.ndarray[Any, np.dtype[np.bool_]]


_EMPTY_STEP = StepResult(
    np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool)
)


class MotionStepper:
    """The motion fill's per-frame step, with its per-tag state.

    One frame at a time, in either direction.  ``clean`` runs it over a
    whole video forward and backward (:func:`_track_pass`); ``yoto live``
    runs it forward as frames arrive, so a fix here reaches both.
    """

    def __init__(self, n_tags: int, side: float, forward: bool = True) -> None:
        self.side = float(side)
        self.forward = forward
        m = int(n_tags)
        self.px = np.full(m, np.nan)
        self.py = np.full(m, np.nan)
        self.vx = np.zeros(m)
        self.vy = np.zeros(m)
        self.hd = np.full(m, np.nan)
        self.last_seen = np.full(m, _NEVER)
        # Consecutive sightings the velocity predicted (see
        # MOTION_CONSISTENT_FRAC): trust in the velocity grows with them.  A
        # decode does not reset it; a sighting the velocity did not predict does.
        self.sightings = np.zeros(m, np.int64)
        self.step_px = np.zeros(m)
        self.misses = np.zeros(m, np.int64)

    @property
    def n_tags(self) -> int:
        return len(self.px)

    def add_tags(self, k: int) -> None:
        """Append *k* fresh tag columns (live: a tag first seen mid-session)."""
        if k <= 0:
            return
        self.px = np.concatenate([self.px, np.full(k, np.nan)])
        self.py = np.concatenate([self.py, np.full(k, np.nan)])
        self.vx = np.concatenate([self.vx, np.zeros(k)])
        self.vy = np.concatenate([self.vy, np.zeros(k)])
        self.hd = np.concatenate([self.hd, np.full(k, np.nan)])
        self.last_seen = np.concatenate([self.last_seen, np.full(k, _NEVER)])
        self.sightings = np.concatenate([self.sightings, np.zeros(k, np.int64)])
        self.step_px = np.concatenate([self.step_px, np.zeros(k)])
        self.misses = np.concatenate([self.misses, np.zeros(k, np.int64)])

    def step(
        self,
        i: int,
        dec_x: FloatArray,
        dec_y: FloatArray,
        boxes: FloatArray,
        box_ids: IntArray,
        heading: FloatArray | None = None,
        box_read: IntArray | None = None,
        tag_ids: IntArray | None = None,
        decoded: np.ndarray[Any, np.dtype[np.bool_]] | None = None,
    ) -> StepResult:
        """Advance every track to frame *i*; fill from this frame's boxes.

        *dec_x, dec_y* hold this frame's decodes (NaN elsewhere); *decoded*
        overrides which columns count as decoded.  *boxes* are the frame's
        undecoded box centres ``(k, 2)``, *box_ids* their ids, which index
        *box_read* (per box id, the tag the classifier confidently reads it
        as, -1 = none).  *heading* is this frame's body heading per tag.
        """
        px, py, vx, vy = self.px, self.py, self.vx, self.vy
        hd, last_seen = self.hd, self.last_seen
        sightings, step, misses = self.sightings, self.step_px, self.misses
        side = self.side
        vmax = MOTION_VMAX_SIDES * side
        gate0 = MOTION_GATE_SIDES * side
        sgn = 1 if self.forward else -1
        result = _EMPTY_STEP

        dec = np.isfinite(dec_x) if decoded is None else decoded
        live = np.isfinite(px)
        dt = np.abs(i - last_seen).astype(float)
        trust = (
            MOTION_TRUST_START
            + (1 - MOTION_TRUST_START)
            * np.minimum(sightings, MOTION_MATURITY)
            / MOTION_MATURITY
        )
        damp = MOTION_DAMP ** np.maximum(dt - 1, 0)
        # A decode moves its track directly.
        jd = np.flatnonzero(dec)
        if len(jd):
            zx, zy = dec_x[jd], dec_y[jd]
            cont = np.isfinite(px[jd]) & (dt[jd] <= MOTION_MATURITY)
            ddt = np.maximum(dt[jd], 1)
            pvx, pvy = vx[jd] * damp[jd], vy[jd] * damp[jd]
            with np.errstate(invalid="ignore"):
                nvx = pvx + MOTION_BETA * ((zx - px[jd]) / ddt - pvx)
                nvy = pvy + MOTION_BETA * ((zy - py[jd]) / ddt - pvy)
                nst = (1 - MOTION_STEP_EMA) * step[jd] + MOTION_STEP_EMA * np.hypot(
                    zx - px[jd], zy - py[jd]
                ) / ddt
            vx[jd] = np.where(cont, nvx, 0.0)
            vy[jd] = np.where(cont, nvy, 0.0)
            step[jd] = np.where(cont, nst, 0.0)
            with np.errstate(invalid="ignore"):
                ok = np.hypot(
                    zx - px[jd] - pvx * ddt, zy - py[jd] - pvy * ddt
                ) <= MOTION_CONSISTENT_FRAC * np.hypot(zx - px[jd], zy - py[jd])
            sightings[jd] = np.where(cont & ok, sightings[jd] + 1, 0)
            px[jd], py[jd] = zx, zy
            last_seen[jd] = i
            misses[jd] = 0
            if heading is not None:
                hd[jd] = heading[jd]
        cand = np.flatnonzero(live & ~dec)
        if len(cand) == 0:
            return result
        if len(boxes) == 0:
            misses[cand] += 1
        else:
            ids = box_ids
            spd = np.hypot(vx[cand], vy[cand])
            cap = np.where(spd > vmax, vmax / np.maximum(spd, 1e-9), 1.0)
            rv = trust[cand] * cap
            qx = px[cand] + vx[cand] * damp[cand] * rv * dt[cand]
            qy = py[cand] + vy[cand] * damp[cand] * rv * dt[cand]
            gate = gate0 * (
                1
                + MOTION_GATE_UNSEEN
                * np.minimum(_GATE_TERM_CAP, dt[cand] / MOTION_MATURITY)
                + MOTION_GATE_SPEED * np.minimum(_GATE_TERM_CAP, step[cand] / side)
            )
            ddx = boxes[None, :, 0] - qx[:, None]
            ddy = boxes[None, :, 1] - qy[:, None]
            d = np.hypot(ddx, ddy)
            if heading is not None:
                h = hd[cand]
                use = np.isfinite(h)
                if use.any():
                    ux, uy = np.cos(h[use])[:, None], np.sin(h[use])[:, None]
                    # Along the body, signed in the pass direction: in the
                    # backward pass the ant came from ahead.
                    along = (ddx[use] * ux + ddy[use] * uy) * sgn
                    across = -ddx[use] * uy + ddy[use] * ux
                    d[use] = np.hypot(
                        along
                        / np.where(
                            along > 0, HEADING_GATE_FORWARD, HEADING_GATE_BACKWARD
                        ),
                        across / HEADING_GATE_LATERAL,
                    )
            cost = np.where(d <= gate[:, None], d / gate[:, None], np.inf)
            if box_read is not None and tag_ids is not None:
                read = box_read[ids]
                cost[
                    (read[None, :] >= 0) & (read[None, :] != tag_ids[cand][:, None])
                ] = np.inf
            # A box on another live track's spot is off limits.
            lv = np.flatnonzero(np.isfinite(px))
            if len(lv) > 1:
                near = (
                    np.hypot(
                        px[lv][:, None] - boxes[None, :, 0],
                        py[lv][:, None] - boxes[None, :, 1],
                    )
                    <= MOTION_PROTECT_SIDES * side
                )
                # Live tracks near each box, minus the candidate itself.
                others = near.sum(0)[None, :] - near[np.searchsorted(lv, cand)]
                cost[others > 0] = np.inf
            finite = np.isfinite(cost)
            row_n, col_n = finite.sum(1), finite.sum(0)
            established = dt[cand] <= MOTION_MATURITY
            taken_r: set[int] = set()
            taken_c: set[int] = set()
            out_j: list[int] = []
            out_b: list[int] = []
            out_u: list[bool] = []
            for group in (np.flatnonzero(established), np.flatnonzero(~established)):
                if len(group) == 0:
                    continue
                sub = cost[group].copy()
                sub[:, list(taken_c)] = np.inf
                for a, c in _greedy_pairs(sub):
                    r = int(group[a])
                    j = cand[r]
                    zx, zy = boxes[c]
                    ddt = max(dt[j], 1)
                    pvx, pvy = vx[j] * damp[j], vy[j] * damp[j]
                    ok = np.hypot(
                        zx - px[j] - pvx * ddt, zy - py[j] - pvy * ddt
                    ) <= MOTION_CONSISTENT_FRAC * np.hypot(zx - px[j], zy - py[j])
                    sightings[j] = sightings[j] + 1 if ok else 0
                    vx[j] = pvx + MOTION_BETA * ((zx - px[j]) / ddt - pvx)
                    vy[j] = pvy + MOTION_BETA * ((zy - py[j]) / ddt - pvy)
                    s = np.hypot(vx[j], vy[j])
                    if s > vmax:
                        vx[j] *= vmax / s
                        vy[j] *= vmax / s
                    step[j] = (1 - MOTION_STEP_EMA) * step[
                        j
                    ] + MOTION_STEP_EMA * np.hypot(zx - px[j], zy - py[j]) / ddt
                    px[j], py[j], last_seen[j], misses[j] = zx, zy, i, 0
                    out_j.append(int(j))
                    out_b.append(int(c))
                    out_u.append(bool(row_n[r] == 1 and col_n[c] == 1))
                    taken_r.add(r)
                    taken_c.add(int(c))
            unmatched = [j for r, j in enumerate(cand) if r not in taken_r]
            if unmatched:
                misses[unmatched] += 1
            if out_j:
                result = StepResult(
                    np.asarray(out_j, np.int64),
                    np.asarray(out_b, np.int64),
                    np.asarray(out_u, bool),
                )
        dead = live & (misses >= MOTION_MAX_MISSES)
        px[dead] = py[dead] = np.nan
        vx[dead] = vy[dead] = 0.0
        misses[dead] = sightings[dead] = 0
        return result


def _track_pass(
    x: FloatArray,
    y: FloatArray,
    t: IntArray,
    frames: np.ndarray[Any, Any],
    by_frame: dict[Any, tuple[FloatArray, IntArray]],
    side: float,
    forward: bool,
    heading: FloatArray | None,
    box_read: IntArray | None,
    tag_ids: IntArray,
) -> tuple[FloatArray, FloatArray, IntArray, IntArray]:
    """One pass over the frames; returns filled ``x, y, ass, box`` arrays.

    *x, y, t* hold the decodes only.  ``box`` is the matched box id per cell
    (-1 = none).  *box_read* gives, per box id, the tag the classifier
    confidently reads it as (-1 = no confident read).
    """
    n, m = x.shape
    X, Y, T = x.copy(), y.copy(), t.copy()
    box_of = np.full((n, m), -1, np.int64)
    stepper = MotionStepper(m, side, forward=forward)
    no_boxes = (np.zeros((0, 2)), np.zeros(0, np.int64))
    for i in range(n) if forward else range(n - 1, -1, -1):
        dec = T[i] == ASS_TYPE_ORIGINAL
        boxes, ids = by_frame.get(frames[i], no_boxes)
        r = stepper.step(
            i,
            X[i],
            Y[i],
            boxes,
            ids,
            heading=None if heading is None else heading[i],
            box_read=box_read,
            tag_ids=tag_ids,
            decoded=dec,
        )
        for j, c in zip(r.filled, r.box):
            X[i, j], Y[i, j] = boxes[c]
            T[i, j] = ASS_TYPE_YOLO_INFERRED
            box_of[i, j] = int(ids[c])
    return X, Y, T, box_of


def _decode_distance(t: IntArray) -> IntArray:
    """Frames to the nearest decode, per ``(frame, tag)``."""
    n, m = t.shape
    out = np.full((n, m), 10**9, np.int64)
    ar = np.arange(n)
    for j in range(m):
        idx = np.flatnonzero(t[:, j] == ASS_TYPE_ORIGINAL)
        if len(idx) == 0:
            continue
        pos = np.searchsorted(idx, ar)
        lo = idx[np.clip(pos - 1, 0, len(idx) - 1)]
        hi = idx[np.clip(pos, 0, len(idx) - 1)]
        out[:, j] = np.minimum(np.abs(ar - lo), np.abs(hi - ar))
    return out


def motion_fill(
    frame_data: pd.DataFrame,
    id_list: Any,
    undecoded_df: pd.DataFrame,
    side: float,
    heading: FloatArray | None = None,
    box_read: IntArray | None = None,
) -> tuple[int, IntArray]:
    """Fill each tag's gaps from undecoded YOLO boxes, in place.

    *frame_data* holds decodes only (``ass_type`` ORIGINAL).  *box_read*,
    row-aligned with *undecoded_df*, is the tag each box is confidently read
    as by the classifier (-1 = none).  Returns the number of cells filled and
    the ``(n_frames, n_tags)`` matched box row (-1 = none).
    """
    n, m = len(frame_data.index), len(id_list)
    none = np.full((n, m), -1, np.int64)
    if (
        undecoded_df is None
        or len(undecoded_df) == 0
        or m == 0
        or not np.isfinite(side)
    ):
        return 0, none
    x = np.stack([frame_data[(t, COL_CENTER_X)].to_numpy(float) for t in id_list], 1)
    y = np.stack([frame_data[(t, COL_CENTER_Y)].to_numpy(float) for t in id_list], 1)
    t = np.stack([frame_data[(t, COL_ASS_TYPE)].to_numpy() for t in id_list], 1)
    keep = t == ASS_TYPE_ORIGINAL
    x0, y0 = np.where(keep, x, np.nan), np.where(keep, y, np.nan)
    t0 = np.where(keep, t, ASS_TYPE_NONE).astype(np.int64)

    pos = np.column_stack(
        [
            undecoded_df[COL_CENTER_X].to_numpy(float),
            undecoded_df[COL_CENTER_Y].to_numpy(float),
        ]
    )
    groups: dict[Any, list[int]] = {}
    for k, f in enumerate(undecoded_df.index.to_numpy()):
        groups.setdefault(f, []).append(k)
    by_frame = {
        f: (pos[np.asarray(v)], np.asarray(v, np.int64)) for f, v in groups.items()
    }
    frames = frame_data.index.to_numpy()
    tag_ids = np.asarray([int(v) for v in id_list], np.int64)

    passes = [
        _track_pass(x0, y0, t0, frames, by_frame, side, fw, heading, box_read, tag_ids)
        for fw in (True, False)
    ]
    (Xf, Yf, Tf, Bf), (Xb, Yb, Tb, Bb) = passes
    fill_f, fill_b = Tf == ASS_TYPE_YOLO_INFERRED, Tb == ASS_TYPE_YOLO_INFERRED
    use_f = (fill_f & ~fill_b) | (fill_f & fill_b & (Bf == Bb))
    use_b = fill_b & ~fill_f

    X, Y, T = x.copy(), y.copy(), t.astype(np.int64).copy()
    B = np.full((n, m), -1, np.int64)
    for use, XX, YY, BB in ((use_f, Xf, Yf, Bf), (use_b, Xb, Yb, Bb)):
        X[use], Y[use], B[use] = XX[use], YY[use], BB[use]
        T[use] = ASS_TYPE_YOLO_INFERRED
    # One box, one tag: the tag nearer (in frames) to one of its own decodes.
    dd = _decode_distance(t)
    for i in np.flatnonzero((B >= 0).sum(1) > 1):
        js = np.flatnonzero(B[i] >= 0)
        vals, cnt = np.unique(B[i, js], return_counts=True)
        for b in vals[cnt > 1]:
            owners = js[B[i, js] == b]
            win = owners[np.argmin(dd[i, owners])]
            for j in owners:
                if j != win:
                    X[i, j] = Y[i, j] = np.nan
                    T[i, j] = ASS_TYPE_NONE
                    B[i, j] = -1
    for j, tid in enumerate(id_list):
        frame_data[(tid, COL_CENTER_X)] = X[:, j]
        frame_data[(tid, COL_CENTER_Y)] = Y[:, j]
        frame_data[(tid, COL_ASS_TYPE)] = T[:, j]
    return int((T == ASS_TYPE_YOLO_INFERRED).sum()), B
