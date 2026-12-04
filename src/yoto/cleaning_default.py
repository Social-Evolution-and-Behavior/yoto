"""The default clean (``yoto clean --clean-mode default``).

Steps, in order:

1. **Load and measure.**  Wide format, duplicate ids resolved, tag side
   measured from the decoded quads (every threshold below is in tag sides).
2. **Ids.**  The decode floor (``--min-detection-frac``); with the classifier
   and the long-gap stage, ids below the floor that the classifier reads as
   one coherent animal are admitted (at most the number ``--nb-tags`` says
   is missing).  Boxes on look-alike spots (a fixed spot holding a box in
   ``SPOT_MIN_FRAME_FRAC`` of the frames, where nothing is ever decoded) are
   dropped from the undecoded boxes before anything uses them.
3. **Clean the reads.**  Each tag's decodes are split where two of them are
   farther apart than the speed bound (``READ_SPEED_SIDES`` per frame + a
   slack, capped over long gaps by how far this video's ants really move:
   :func:`_reach_px`); a run of at most ``MISREAD_MAX_READS`` reads that
   breaks the bound against a longer neighbour is a misread and is deleted
   -- between two neighbours, only if they agree without it (a spike out
   and back; an ant that keeps going ran).
4. **Body heading.**  Tag angle from the quad + the ant's glue offset,
   learned from decode-to-decode walking (:func:`yoto.fill_motion.body_heading`).
5. **Classifier anchors** (only with the logit sidecar).  A box the
   classifier confidently reads as a tag that is not decoded on that frame
   becomes a starting point for the fill, if another read or anchor of the
   tag is near in time and space and no other box sits on top of it.
6. **Motion fill** (:mod:`yoto.fill_motion`).  A box confidently read as
   another tag is never given to this one.
7. **Final speed check.**  The finished track is split where it moves faster
   than the bound; a stretch made only of fills, shorter than its
   neighbour, is removed.  A stretch holding a decode, or at least
   ``ANCHOR_PROTECT_READS`` anchors, stays -- unless the anchors continue
   another tag's ant (that tag sits on the stretch's ends just before or
   after it: the classifier misread that ant).  An impossible step left
   between two kept stretches loses the fill run leading into or out of it,
   whichever is cheaper and leaves a reachable step.
8. **Unreadable tags** (classifier, long-gap stage and ``--nb-tags`` only).
   A tag whose code never reads is tracked under a placeholder id
   (:mod:`yoto.fill_unreadable`), judged against where tags were *read*; the
   placeholder gives way wherever a tracked tag already sits.
9. **Close short gaps.**  Whole gaps of at most ``interpolation_limit``
   frames (10 by default), unless crossing one needs more than
   ``INTERP_SPEED_SIDES`` tag sides per frame or the line passes within
   ``SAME_SPOT_SIDES`` of another tag; the heading is interpolated the short
   way round inside them.
10. **Output.**  ``heading`` (radians, image coordinates, toward the head)
    and ``heading_src`` columns; corners only on decoded rows; distances.
"""

from __future__ import annotations

import logging
import time
import warnings
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from yoto.cleaning import (
    CleaningMetrics,
    _admit_by_reads,
    _compute_distances,
    _compute_max_move_px,
    _ensure_wide,
    _usable_margins,
    compute_pixel_scale,
)
from yoto.constants import (
    ANCHOR_ALONE_SIDES,
    ANCHOR_PROTECT_READS,
    HANDOVER_MAX_PRESENT,
    ANCHOR_SUPPORT_FRAMES,
    ASS_TYPE_INTERPOLATED,
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    COL_CLF_CONFIDENCE,
    COL_CLF_TAG_ID,
    COL_HEADING,
    COL_HEADING_SRC,
    CORNER_COLS,
    DEFAULT_CLF_MIN_MARGIN,
    DEFAULT_CLF_VERIFY_MAX_HAMMING,
    DEFAULT_MAX_CONSECUTIVE_MISSES,
    DEFAULT_MAX_SPEED_FRAC,
    DEFAULT_MODE_INTERPOLATION_LIMIT,
    DEFAULT_SAME_ANIMAL_FRAC,
    DEFAULT_TAG_SIZE_MM,
    DEFAULT_TAG_SIZE_MULTIPLIER,
    HEADING_SRC_INTERPOLATED,
    HEADING_SRC_NONE,
    HEADING_SRC_READ,
    INTERP_SPEED_SIDES,
    MIN_DETECTION_FRAC,
    MISREAD_MAX_READS,
    MOTION_MAX_MISSES,
    OWN_SPEED_MARGIN,
    OWN_SPEED_MIN_STEPS,
    OWN_SPEED_STEPS,
    OWN_SPEED_WINDOW,
    READ_SPEED_SIDES,
    READ_SPEED_SLACK_SIDES,
    FINAL_CHECK_ROUNDS,
    REACH_LAGS,
    REACH_MARGIN,
    REACH_MIN_PAIRS,
    REACH_QUANTILE,
    SAME_SPOT_SIDES,
    SPOT_CELL_SIDES,
    SPOT_MIN_FRAME_FRAC,
)
from yoto.exceptions import EmptyTrackingError
from yoto.fill_motion import body_heading, motion_fill, wrap_angle

logger = logging.getLogger(__name__)

BoolGrid = np.ndarray[Any, np.dtype[np.bool_]]


def _steps_ok(
    x0: Any,
    y0: Any,
    f0: Any,
    x1: Any,
    y1: Any,
    f1: Any,
    side: float,
    reach: Any = None,
    own: Any = None,
) -> Any:
    """True where moving from ``(x0, y0)`` at frame f0 to ``(x1, y1)`` at f1
    is within the speed bound (*reach*, from :func:`_reach_px`, caps it over
    long gaps) -- or, with *own* (from :func:`_own_speed`), no faster than
    ``OWN_SPEED_MARGIN`` x the tag's own speed around the step."""
    f0, f1 = np.asarray(f0), np.asarray(f1)
    dt = np.abs(f1 - f0)
    if reach is not None:
        lim = reach[np.minimum(dt, len(reach) - 1)]
    else:
        lim = READ_SPEED_SIDES * side * dt + READ_SPEED_SLACK_SIDES * side
    if own is not None:
        before, after = own
        v = np.maximum(before[np.minimum(f0, f1)], after[np.maximum(f0, f1)])
        lim = np.maximum(lim, OWN_SPEED_MARGIN * v * dt + READ_SPEED_SLACK_SIDES * side)
    return np.hypot(x1 - x0, y1 - y0) <= lim


def _own_speed(x: Any, y: Any) -> tuple[Any, Any]:
    """The tag's own speed (px/frame) just before and just after each frame.

    At a located frame: the median speed of its ``OWN_SPEED_STEPS`` nearest
    steps between located frames that end there or earlier (*before*) or
    start there or later (*after*), counting only steps at most
    ``OWN_SPEED_WINDOW`` frames long and within that many frames; 0 with
    fewer than ``OWN_SPEED_MIN_STEPS`` such steps, and at every other frame.
    A step is thus judged by the steps around it, never by itself."""
    n = len(x)
    before, after = np.zeros(n), np.zeros(n)
    f = np.flatnonzero(np.isfinite(x))
    if len(f) < 2:
        return before, after
    k, w = OWN_SPEED_STEPS, OWN_SPEED_WINDOW
    gap = np.diff(f)
    spd = np.hypot(np.diff(x[f]), np.diff(y[f])) / gap
    spd[gap > w] = np.nan
    pad = np.full(k, np.nan)
    view = np.lib.stride_tricks.sliding_window_view
    # Row p: steps p-k..p-1 (ending at f[p] or before) / p..p+k-1 (after).
    sb = view(np.concatenate([pad, spd]), k)[: len(f)].copy()
    eb = view(np.concatenate([pad, f[1:].astype(float)]), k)[: len(f)]
    sb[eb < (f - w)[:, None]] = np.nan
    sa = view(np.concatenate([spd, pad]), k)[: len(f)].copy()
    ea = view(np.concatenate([f[:-1].astype(float), pad]), k)[: len(f)]
    sa[ea > (f + w)[:, None]] = np.nan
    for out, s in ((before, sb), (after, sa)):
        enough = np.isfinite(s).sum(1) >= OWN_SPEED_MIN_STEPS
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(s, 1)
        out[f] = np.where(enough, med, 0.0)
    return before, after


def _reach_px(fd: pd.DataFrame, id_list: Any, side: float) -> Any:
    """Largest plausible move, in px, for every frame gap 0..n_frames.

    The burst bound, capped by ``REACH_MARGIN`` x the ``REACH_QUANTILE`` of
    decode-to-decode moves measured at ``REACH_LAGS`` on this video
    (interpolated between lags, the last slope continued past the last one).
    None when a lag has too few pairs to measure."""
    n = len(fd.index)
    X = np.stack([fd[(t, COL_CENTER_X)].to_numpy(float) for t in id_list], 1)
    Y = np.stack([fd[(t, COL_CENTER_Y)].to_numpy(float) for t in id_list], 1)
    lags, q = [], []
    for lag in REACH_LAGS:
        if lag >= n:
            break
        d = np.hypot(X[lag:] - X[:-lag], Y[lag:] - Y[:-lag])
        d = d[np.isfinite(d)]
        if len(d) < REACH_MIN_PAIRS:
            return None
        lags.append(lag)
        q.append(np.quantile(d, REACH_QUANTILE))
    if len(lags) < 2:
        return None
    dt = np.arange(n + 1, dtype=float)
    env = np.interp(dt, [0.0, *lags], [0.0, *q])
    slope = max(0.0, (q[-1] - q[-2]) / (lags[-1] - lags[-2]))
    tail = dt > lags[-1]
    env[tail] = q[-1] + slope * (dt[tail] - lags[-1])
    env = np.maximum.accumulate(env)
    burst = READ_SPEED_SIDES * side * dt
    return np.minimum(burst, REACH_MARGIN * env) + READ_SPEED_SLACK_SIDES * side


def _pieces(
    x: Any, y: Any, side: float, reach: Any = None, own: Any = None
) -> tuple[Any, list[Any]]:
    """Located frames and their split into runs joined by plausible steps."""
    f = np.flatnonzero(np.isfinite(x))
    if len(f) < 2:
        return f, [np.arange(len(f))]
    ok = _steps_ok(
        x[f[:-1]], y[f[:-1]], f[:-1], x[f[1:]], y[f[1:]], f[1:], side, reach, own
    )
    return f, np.split(np.arange(len(f)), np.flatnonzero(~ok) + 1)


def _clean_reads(
    fd: pd.DataFrame,
    id_list: Any,
    side: float,
    killable: BoolGrid | None = None,
    reach: Any = None,
) -> int:
    """Step 3: delete misreads (see module docstring).  With *killable*, only
    those cells may be deleted.  Returns the number deleted."""
    deleted = 0
    for j, t in enumerate(id_list):
        x = fd[(t, COL_CENTER_X)].to_numpy(float).copy()
        y = fd[(t, COL_CENTER_Y)].to_numpy(float).copy()
        for _ in range(5):
            own = _own_speed(x, y)
            f, pieces = _pieces(x, y, side, reach, own)
            if len(pieces) < 2:
                break
            kill: list[int] = []
            for k, pc in enumerate(pieces):
                if len(pc) > MISREAD_MAX_READS:
                    continue
                prv = pieces[k - 1] if k > 0 else None
                nxt = pieces[k + 1] if k + 1 < len(pieces) else None
                bigger = [q for q in (prv, nxt) if q is not None and len(q) > len(pc)]
                if not bigger:
                    continue
                # Between two neighbours, a misread is a spike: they agree
                # without it.  (If they do not, the ant ran: keep the reads.)
                if prv is not None and nxt is not None:
                    a, b = f[prv[-1]], f[nxt[0]]
                    if not _steps_ok(x[a], y[a], a, x[b], y[b], b, side, reach, own):
                        continue
                cells = f[pc]
                if killable is not None:
                    cells = cells[killable[cells, j]]
                kill.extend(cells.tolist())
            if not kill:
                break
            x[kill] = np.nan
            y[kill] = np.nan
            deleted += len(kill)
        gone = np.isnan(x) & fd[(t, COL_CENTER_X)].notna().to_numpy()
        if gone.any():
            fd.loc[gone, [(t, COL_CENTER_X), (t, COL_CENTER_Y)]] = np.nan
            fd.loc[gone, (t, COL_ASS_TYPE)] = ASS_TYPE_NONE
    return deleted


def _add_anchors(
    fd: pd.DataFrame,
    id_list: Any,
    und: pd.DataFrame,
    confident: float,
    side: float,
) -> tuple[BoolGrid, Any]:
    """Step 5: confident reads become ORIGINAL cells for the fill.

    Returns the anchor grid and, per anchor cell, the row of its box in *und*
    (-1 elsewhere): the boxes of the anchors that survive are not offered to
    the fill again.  A tag read on two boxes of one frame, or a box with
    another box within ``ANCHOR_ALONE_SIDES``, gives no anchor.
    """
    n, m = len(fd.index), len(id_list)
    col = {int(t): j for j, t in enumerate(id_list)}
    anchors = np.zeros((n, m), bool)
    box = np.full((n, m), -1, np.int64)
    if COL_CLF_TAG_ID not in und.columns or COL_CLF_CONFIDENCE not in und.columns:
        return anchors, box
    read = und[COL_CLF_TAG_ID].to_numpy()
    conf = (und[COL_CLF_CONFIDENCE].to_numpy() >= confident) & np.isin(read, list(col))
    pos = np.flatnonzero(conf)
    if len(pos) == 0:
        return anchors, box
    frame_idx = fd.index.get_indexer(und.index.to_numpy()[pos])
    tid = read[pos].astype(np.int64)
    key = frame_idx.astype(np.int64) * 1_000_000 + tid
    uniq, cnt = np.unique(key, return_counts=True)
    single = np.isin(key, uniq[cnt == 1])
    bx = und[COL_CENTER_X].to_numpy(float)
    by = und[COL_CENTER_Y].to_numpy(float)
    bf = und.index.to_numpy()
    order = np.argsort(bf, kind="stable")
    sf = bf[order]
    alone = ANCHOR_ALONE_SIDES * side
    for k in np.flatnonzero(single):
        r = pos[k]
        lo, hi = np.searchsorted(sf, bf[r]), np.searchsorted(sf, bf[r], side="right")
        o = order[lo:hi]
        o = o[o != r]
        if len(o) and (np.hypot(bx[o] - bx[r], by[o] - by[r]) <= alone).any():
            single[k] = False
    X = {t: fd[(t, COL_CENTER_X)].to_numpy(float).copy() for t in id_list}
    Y = {t: fd[(t, COL_CENTER_Y)].to_numpy(float).copy() for t in id_list}
    A = {t: fd[(t, COL_ASS_TYPE)].to_numpy().copy() for t in id_list}
    for k in np.flatnonzero(single):
        i, j = frame_idx[k], col[int(tid[k])]
        t = id_list[j]
        if i < 0 or np.isfinite(X[t][i]):
            continue
        X[t][i], Y[t][i], A[t][i] = bx[pos[k]], by[pos[k]], ASS_TYPE_ORIGINAL
        anchors[i, j] = True
        box[i, j] = pos[k]
    for t in id_list:
        fd[(t, COL_CENTER_X)] = X[t]
        fd[(t, COL_CENTER_Y)] = Y[t]
        fd[(t, COL_ASS_TYPE)] = A[t]
    return anchors, box


def _drop_unsupported_anchors(
    fd: pd.DataFrame, id_list: Any, anchors: BoolGrid, side: float, reach: Any = None
) -> int:
    """Keep an anchor only if another read or anchor of its tag lies within
    ``ANCHOR_SUPPORT_FRAMES`` frames at a reachable distance."""
    dropped = 0
    w = ANCHOR_SUPPORT_FRAMES
    for j, t in enumerate(id_list):
        an = np.flatnonzero(anchors[:, j])
        if len(an) == 0:
            continue
        x = fd[(t, COL_CENTER_X)].to_numpy(float).copy()
        y = fd[(t, COL_CENTER_Y)].to_numpy(float).copy()
        a = fd[(t, COL_ASS_TYPE)].to_numpy().copy()
        have = np.flatnonzero(np.isfinite(x))
        own = _own_speed(x, y)
        kill = []
        for i in an:
            nb = have[
                np.searchsorted(have, i - w) : np.searchsorted(
                    have, i + w, side="right"
                )
            ]
            nb = nb[nb != i]
            if (
                len(nb) == 0
                or not _steps_ok(
                    x[i], y[i], i, x[nb], y[nb], nb, side, reach, own
                ).any()
            ):
                kill.append(i)
        if kill:
            x[kill] = y[kill] = np.nan
            a[kill] = ASS_TYPE_NONE
            anchors[kill, j] = False
            fd[(t, COL_CENTER_X)] = x
            fd[(t, COL_CENTER_Y)] = y
            fd[(t, COL_ASS_TYPE)] = a
            dropped += len(kill)
    return dropped


def _lookalike_spots(
    fd: pd.DataFrame, und: pd.DataFrame, side: float, n_frames: int
) -> Any:
    """Step 2b: mask of undecoded boxes on look-alike spots.

    A grid cell ``SPOT_CELL_SIDES`` tag sides wide holding a box in at least
    ``SPOT_MIN_FRAME_FRAC`` of the frames, with no decode of any id ever in it
    or its 8 neighbours, is fixed debris or a printed look-alike: an ant that
    rests that long is decoded there at some point."""
    cell = SPOT_CELL_SIDES * side
    span = 1 << 21

    def keys(x: Any, y: Any) -> Any:
        return np.floor(x / cell).astype(np.int64) * span + np.floor(y / cell).astype(
            np.int64
        )

    bk = keys(und[COL_CENTER_X].to_numpy(float), und[COL_CENTER_Y].to_numpy(float))
    per_cell = pd.DataFrame({"k": bk, "f": und.index.to_numpy()}).drop_duplicates()
    n_seen = per_cell.groupby("k").size()
    cand = n_seen.index[n_seen.to_numpy() >= SPOT_MIN_FRAME_FRAC * n_frames]
    if len(cand) == 0:
        return np.zeros(len(und), bool)
    dx = fd.xs(COL_CENTER_X, axis=1, level=1).to_numpy(float).ravel()
    dy = fd.xs(COL_CENTER_Y, axis=1, level=1).to_numpy(float).ravel()
    ok = np.isfinite(dx)
    decoded = set(keys(dx[ok], dy[ok]).tolist())
    bad = [
        k
        for k in cand.tolist()
        if not any(k + i * span + j in decoded for i in (-1, 0, 1) for j in (-1, 0, 1))
    ]
    return np.isin(bk, bad)


def _continues_another_ant(X: Any, Y: Any, j: int, cells: Any, side: float) -> bool:
    """True when another tag hands its ant over to this stretch: it sits on
    the stretch's first position (within ``SAME_SPOT_SIDES``) in the
    ``MOTION_MAX_MISSES`` frames before it, or on its last position in the
    frames after it, and is placed in fewer than ``HANDOVER_MAX_PRESENT`` of
    the stretch's ``MOTION_MAX_MISSES`` cells at that end.  The stretch is
    then that ant, read as tag *j* (one ant carries one tag).  A tag that
    stays in view alongside the stretch is a second ant meeting it."""
    near = SAME_SPOT_SIDES * side
    w = MOTION_MAX_MISSES
    n = X.shape[0]
    for ref, lo, hi, own in (
        (cells[0], max(0, cells[0] - w), cells[0], cells[:w]),
        (cells[-1], cells[-1] + 1, min(n, cells[-1] + 1 + w), cells[-w:]),
    ):
        d = np.hypot(X[lo:hi] - X[ref, j], Y[lo:hi] - Y[ref, j])
        d[:, j] = np.inf
        on_spot = (d <= near).any(0)
        present = np.isfinite(X[own]).mean(0)
        if (on_spot & (present < HANDOVER_MAX_PRESENT)).any():
            return True
    return False


def _trim_at_impossible_step(
    x: Any,
    y: Any,
    a: Any,
    f: Any,
    pieces: list[Any],
    side: float,
    reach: Any,
    anchors: BoolGrid | None,
    j: int,
    own: Any = None,
) -> list[int]:
    """The cheapest fix of one impossible step that whole-stretch removal
    left in place: drop the fill run that leads into it (back to the
    previous read) or the one that leads out of it (up to the next read),
    whichever is smaller and leaves a reachable step; both when neither
    alone does.  Reads -- decodes and anchors -- are never trimmed: between
    two of them the speed bound may simply be wrong (a running ant is
    blurred, so the fastest moves are never decoded and never measured).
    Returns the cells to remove ([] when nothing applies)."""
    loc = f
    read = a == ASS_TYPE_ORIGINAL
    if anchors is not None:
        read = read | anchors[:, j]
    dec = np.flatnonzero(read)  # decodes and anchors: reads of the tag
    best: list[int] = []
    for k in range(len(pieces) - 1):
        i0, i1 = loc[pieces[k][-1]], loc[pieces[k + 1][0]]
        prev_dec = dec[dec <= i0]
        next_dec = dec[dec >= i1]
        lo = prev_dec[-1] if len(prev_dec) else -1
        hi = next_dec[0] if len(next_dec) else len(x)
        left = loc[(loc > lo) & (loc <= i0)]
        right = loc[(loc >= i1) & (loc < hi)]

        options = []
        if len(left):
            before = loc[loc < left[0]]
            if not len(before) or _steps_ok(
                x[before[-1]],
                y[before[-1]],
                before[-1],
                x[i1],
                y[i1],
                i1,
                side,
                reach,
                own,
            ):
                options.append(left)
        if len(right):
            after = loc[loc > right[-1]]
            if not len(after) or _steps_ok(
                x[i0], y[i0], i0, x[after[0]], y[after[0]], after[0], side, reach, own
            ):
                options.append(right)
        if options:
            pick = min(options, key=len)
        elif len(left) and len(right):
            pick = np.concatenate([left, right])
        else:
            continue
        if not best or len(pick) < len(best):
            best = pick.tolist()
    return best


def _final_check(
    fd: pd.DataFrame,
    id_list: Any,
    side: float,
    anchors: BoolGrid | None,
    reach: Any = None,
) -> int:
    """Step 7: remove fill-only stretches that teleport against a longer one."""
    removed = 0
    X = np.stack([fd[(t, COL_CENTER_X)].to_numpy(float) for t in id_list], 1)
    Y = np.stack([fd[(t, COL_CENTER_Y)].to_numpy(float) for t in id_list], 1)
    for j, t in enumerate(id_list):
        x = fd[(t, COL_CENTER_X)].to_numpy(float).copy()
        y = fd[(t, COL_CENTER_Y)].to_numpy(float).copy()
        a = fd[(t, COL_ASS_TYPE)].to_numpy().copy()
        changed = False
        for _ in range(FINAL_CHECK_ROUNDS):
            own = _own_speed(x, y)
            f, pieces = _pieces(x, y, side, reach, own)
            if len(pieces) < 2:
                break
            kill: list[int] = []
            for k, pc in enumerate(pieces):
                cells = f[pc]
                if (a[cells] == ASS_TYPE_ORIGINAL).any():
                    continue
                if (
                    anchors is not None
                    and anchors[cells, j].sum() >= ANCHOR_PROTECT_READS
                ):
                    if _continues_another_ant(X, Y, j, cells, side):
                        kill.extend(cells.tolist())
                    continue
                nb = [len(pieces[q]) for q in (k - 1, k + 1) if 0 <= q < len(pieces)]
                if nb and max(nb) > len(pc):
                    kill.extend(cells.tolist())
            if not kill:
                kill = _trim_at_impossible_step(
                    x, y, a, f, pieces, side, reach, anchors, j, own
                )
            if not kill:
                break
            x[kill] = y[kill] = np.nan
            a[kill] = ASS_TYPE_NONE
            removed += len(kill)
            changed = True
        if changed:
            fd[(t, COL_CENTER_X)] = x
            fd[(t, COL_CENTER_Y)] = y
            fd[(t, COL_ASS_TYPE)] = a
            X[:, j], Y[:, j] = x, y
    return removed


def _close_short_gaps(fd: pd.DataFrame, id_list: Any, limit: int, side: float) -> None:
    """Step 9: interpolate whole gaps of at most *limit* frames whose two ends
    are close enough to walk between (``INTERP_SPEED_SIDES`` tag sides per
    frame, or ``OWN_SPEED_MARGIN`` x the tag's own speed around the gap when
    it runs faster; no speed bound when the tag side is unknown), and whose
    line never passes within ``SAME_SPOT_SIDES`` of another tag's position."""
    max_step = INTERP_SPEED_SIDES * side if np.isfinite(side) else np.inf
    near = SAME_SPOT_SIDES * side if np.isfinite(side) else 0.0
    X = np.stack([fd[(t, COL_CENTER_X)].to_numpy(float) for t in id_list], 1)
    Y = np.stack([fd[(t, COL_CENTER_Y)].to_numpy(float) for t in id_list], 1)
    for j, t in enumerate(id_list):
        x, y = X[:, j], Y[:, j]
        known = np.flatnonzero(np.isfinite(x))
        if len(known) < 2:
            continue
        a, b = known[:-1], known[1:]
        steps = b - a
        dist = np.hypot(x[b] - x[a], y[b] - y[a])
        before, after = _own_speed(x, y)
        speed = np.maximum(max_step, OWN_SPEED_MARGIN * np.maximum(before[a], after[b]))
        fill = (steps > 1) & (steps <= limit + 1) & (dist <= speed * steps)
        done = False
        for i, k in zip(a[fill], b[fill]):
            w = np.arange(1, k - i) / (k - i)
            gx = x[i] + (x[k] - x[i]) * w
            gy = y[i] + (y[k] - y[i]) * w
            if near > 0:
                d = np.hypot(X[i + 1 : k] - gx[:, None], Y[i + 1 : k] - gy[:, None])
                d[:, j] = np.inf
                if (d < near).any():
                    continue
            x[i + 1 : k], y[i + 1 : k] = gx, gy
            done = True
        if not done:
            continue
        fd[(t, COL_CENTER_X)] = x
        fd[(t, COL_CENTER_Y)] = y
        new = (fd[(t, COL_ASS_TYPE)] == ASS_TYPE_NONE) & fd[(t, COL_CENTER_X)].notna()
        fd.loc[new, (t, COL_ASS_TYPE)] = ASS_TYPE_INTERPOLATED
    for t in id_list:
        corners = [(t, c) for c in CORNER_COLS if (t, c) in fd.columns]
        if corners:
            fd.loc[fd[(t, COL_ASS_TYPE)] != ASS_TYPE_ORIGINAL, corners] = np.nan


def _heading_columns(
    fd: pd.DataFrame, id_list: Any, heading: Any, limit: int
) -> pd.DataFrame:
    """Step 10: heading on decoded rows, interpolated the short way round
    across gaps of at most *limit* frames between two of them.  Returns *fd*
    with the columns added in one concat (per-column inserts fragment it)."""
    cols: dict[tuple[Any, str], Any] = {}
    for j, t in enumerate(id_list):
        h = heading[:, j].copy()
        src = np.where(np.isfinite(h), HEADING_SRC_READ, HEADING_SRC_NONE)
        f = np.flatnonzero(np.isfinite(h))
        for a, b in zip(f[:-1], f[1:]):
            if 1 < b - a <= limit + 1:
                step = wrap_angle(h[b] - h[a]) / (b - a)
                h[a + 1 : b] = wrap_angle(h[a] + step * np.arange(1, b - a))
                src[a + 1 : b] = HEADING_SRC_INTERPOLATED
        located = fd[(t, COL_CENTER_X)].notna().to_numpy()
        h[~located] = np.nan
        src[~located] = HEADING_SRC_NONE
        cols[(t, COL_HEADING)] = h
        cols[(t, COL_HEADING_SRC)] = src
    old = fd.drop(columns=[c for c in cols if c in fd.columns])
    return pd.concat([old, pd.DataFrame(cols, index=fd.index)], axis=1)


def _unreadable(
    fd: pd.DataFrame,
    id_list: Any,
    und: pd.DataFrame,
    logits: Any,
    codebook: Any,
    margins: Any,
    n_missing: int,
    side: float,
    min_margin: float,
) -> tuple[pd.DataFrame, Any, list[dict[str, Any]], int]:
    """Step 8: placeholder tracks for tags whose code never reads."""
    from yoto.fill_unreadable import find_unreadable_tracks, write_unreadable_tracks

    reads = fd.copy()
    for t in id_list:
        not_read = reads[(t, COL_ASS_TYPE)].to_numpy() != ASS_TYPE_ORIGINAL
        reads.loc[not_read, [(t, COL_CENTER_X), (t, COL_CENTER_Y)]] = np.nan
        reads.loc[not_read, (t, COL_ASS_TYPE)] = ASS_TYPE_NONE
    tracks, _ = find_unreadable_tracks(
        reads,
        id_list,
        und,
        clf_logits=np.asarray(logits, np.float32),
        clf_codebook=np.asarray(codebook, np.float32),
        margins=margins,
        n_missing=n_missing,
        tag_size_px=side,
        dist_max=DEFAULT_TAG_SIZE_MULTIPLIER * side,
        max_misses=DEFAULT_MAX_CONSECUTIVE_MISSES,
        min_margin=min_margin,
        same_animal_frac=DEFAULT_SAME_ANIMAL_FRAC,
        max_speed_frac=DEFAULT_MAX_SPEED_FRAC,
    )
    # A placeholder has no id evidence: it gives way where a tag already sits.
    tx = np.stack([fd[(t, COL_CENTER_X)].to_numpy(float) for t in id_list], 1)
    ty = np.stack([fd[(t, COL_CENTER_Y)].to_numpy(float) for t in id_list], 1)
    bx = und[COL_CENTER_X].to_numpy(float)
    by = und[COL_CENTER_Y].to_numpy(float)
    yielded = 0
    frames = fd.index.to_numpy()
    found: list[dict[str, Any]] = []
    for tr in tracks:
        d = np.hypot(tx[tr.pos] - bx[tr.box][:, None], ty[tr.pos] - by[tr.box][:, None])
        busy = (d <= DEFAULT_SAME_ANIMAL_FRAC * side).any(1)
        yielded += int(busy.sum())
        tr.pos, tr.box = tr.pos[~busy], tr.box[~busy]
        if len(tr.pos) == 0:
            continue
        info = tr.summary(len(frames))
        info["first_frame"] = int(frames[info.pop("first_pos")])
        info["last_frame"] = int(frames[info.pop("last_pos")])
        found.append(info)
    tracks = [tr for tr in tracks if len(tr.pos)]
    fd, id_list = write_unreadable_tracks(fd, id_list, tracks, und)
    return fd, id_list, found, yielded


def clean_tracking_data_default(
    frame_data: pd.DataFrame,
    min_detections: int | None = None,
    min_detection_frac: float = MIN_DETECTION_FRAC,
    nb_tags: int | None = None,
    interpolation_limit: int = DEFAULT_MODE_INTERPOLATION_LIMIT,
    undecoded_df: pd.DataFrame | None = None,
    clf_logits: np.ndarray[Any, np.dtype[Any]] | None = None,
    clf_codebook: np.ndarray[Any, np.dtype[Any]] | None = None,
    clf_confident: float | None = None,
    clf_min_margin: float = DEFAULT_CLF_MIN_MARGIN,
    clf_long_gaps: bool = True,
    tag_size_mm: float = DEFAULT_TAG_SIZE_MM,
) -> tuple[pd.DataFrame, np.ndarray[Any, np.dtype[Any]], CleaningMetrics]:
    """Clean raw tracking data with the default pipeline (see module doc).

    Parameters
    ----------
    frame_data : pd.DataFrame
        Raw detection DataFrame (long or wide format).
    min_detections, min_detection_frac, nb_tags, interpolation_limit,
    tag_size_mm
        As for :func:`yoto.cleaning.clean_tracking_data`.
    undecoded_df : pd.DataFrame | None
        Undecoded YOLO boxes (``decoded == False`` rows of the ``_yolo``
        sidecar).  Without it, only steps 1-4 and 9-10 run.
    clf_logits, clf_codebook : ndarray | None
        Classifier logits row-aligned with *undecoded_df* and the codebook,
        from :func:`yoto.tag_decode.load_verification_logits`.  Needed by the
        long-gap stage (id admission, unreadable tags).
    clf_confident : float | None
        Classifier confidence above which a read counts (the checkpoint's
        calibrated ``threshold_99``).  ``None`` = no classifier: no anchors and
        no forbidden boxes.  Reads come from the ``clf_tag_id`` /
        ``clf_confidence`` columns of *undecoded_df*.
    clf_min_margin : float
        Bit-margin floor for a legible read (long-gap stage).
    clf_long_gaps : bool
        With the classifier: admit ids below the floor and, with *nb_tags*,
        search unreadable tags.

    Returns
    -------
    tuple[pd.DataFrame, ndarray, CleaningMetrics]
        Same shape as :func:`yoto.cleaning.clean_tracking_data`; the frame
        also carries ``heading`` and ``heading_src`` columns.
    """
    t_start = time.perf_counter()
    fd = _ensure_wide(frame_data)
    input_attrs = dict(fd.attrs)
    if fd.empty or fd.shape[1] == 0:
        raise EmptyTrackingError("Input tracking DataFrame is empty (no detections).")
    side, mm_per_px, scale_n = compute_pixel_scale(fd, tag_size_mm=tag_size_mm)
    has_side = bool(np.isfinite(side))
    n_frames = len(fd.index)

    # --- 2. ids -----------------------------------------------------------
    ids_in = np.unique(fd.columns.get_level_values(0))
    if min_detections is None:
        min_detections = max(1, int(round(min_detection_frac * n_frames)))
    counts = {int(t): int(fd[(t, COL_CENTER_X)].notna().sum()) for t in ids_in}
    und = undecoded_df if undecoded_df is not None and len(undecoded_df) else None
    n_lookalike = 0
    if und is not None and has_side:
        spot = _lookalike_spots(fd, und, side, n_frames)
        n_lookalike = int(spot.sum())
        if n_lookalike:
            und = und[~spot]
            if clf_logits is not None and len(clf_logits) == len(spot):
                clf_logits = clf_logits[~spot]
    use_clf = und is not None and clf_confident is not None and has_side
    margins = None
    if use_clf and clf_logits is not None and clf_codebook is not None:
        margins = _usable_margins(und, clf_logits, clf_codebook)
    long_gaps = bool(clf_long_gaps and margins is not None)
    admitted: list[dict[str, Any]] = []
    if long_gaps and margins is not None:
        admitted = _admit_by_reads(
            counts,
            min_detections,
            und,
            clf_logits,
            clf_codebook,
            margins,
            n_frames=n_frames,
            nb_tags=nb_tags,
            min_margin=clf_min_margin,
            max_hamming=DEFAULT_CLF_VERIFY_MAX_HAMMING,
            v_max=DEFAULT_MAX_SPEED_FRAC * side,
        )
    admitted_ids = {a["tag_id"] for a in admitted}
    keep = {
        t for t in ids_in if counts[int(t)] >= min_detections or int(t) in admitted_ids
    }
    below_floor = sorted(
        ((int(t), counts[int(t)]) for t in ids_in if t not in keep),
        key=lambda kv: -kv[1],
    )
    if not keep:
        raise EmptyTrackingError(
            f"No tag reached the min_detections={min_detections} threshold "
            f"({min_detection_frac:.3%} of {n_frames} frames; "
            f"{len(ids_in)} raw ID(s) in input)."
        )
    fd = fd[[c for c in fd.columns if c[0] in keep]].copy()
    fd.columns = fd.columns.remove_unused_levels()
    id_list = np.unique(fd.columns.get_level_values(0))
    for t in id_list:
        fd[(t, COL_ASS_TYPE)] = np.where(
            fd[(t, COL_CENTER_X)].notna(), ASS_TYPE_ORIGINAL, ASS_TYPE_NONE
        )
    fd = fd.sort_index(axis=1).copy()
    total_samples = n_frames * len(id_list)
    original_good = int(sum(counts[int(t)] for t in id_list))
    n_decoded_ids = len(id_list) - len(admitted_ids & {int(t) for t in id_list})
    max_move_px = _compute_max_move_px(fd, id_list)
    if nb_tags and len(id_list) < nb_tags:
        logger.warning(
            "%d of %d tags found -- %d missing. Best candidates below the "
            "%d-detection floor: %s",
            len(id_list),
            nb_tags,
            nb_tags - len(id_list),
            min_detections,
            ", ".join(
                f"tag {i} ({n})" for i, n in below_floor[: nb_tags - len(id_list)]
            )
            or "none",
        )

    # --- 3. reads; 4. heading ------------------------------------------------
    reach = _reach_px(fd, id_list, side) if has_side else None
    misreads = _clean_reads(fd, id_list, side, reach=reach) if has_side else 0
    ass = np.stack([fd[(t, COL_ASS_TYPE)].to_numpy() for t in id_list], 1)
    if has_side:
        heading, offsets = body_heading(fd, id_list, ass, side)
    else:
        heading, offsets = np.full(ass.shape, np.nan), {}

    # --- 5. anchors; 6. fill -------------------------------------------------
    anchors: BoolGrid | None = None
    n_anchors = anchors_dropped = 0
    filled = 0
    fill_und = und
    if und is not None and has_side:
        box_read = None
        if use_clf:
            assert clf_confident is not None
            anchors, anchor_box = _add_anchors(fd, id_list, und, clf_confident, side)
            n_anchors = int(anchors.sum())
            anchors_dropped = _clean_reads(
                fd, id_list, side, killable=anchors, reach=reach
            )
            anchors &= np.stack(
                [
                    fd[(t, COL_ASS_TYPE)].to_numpy() == ASS_TYPE_ORIGINAL
                    for t in id_list
                ],
                1,
            )
            anchors_dropped += _drop_unsupported_anchors(
                fd, id_list, anchors, side, reach
            )
            # Only the boxes of anchors that survived are taken: a dropped
            # anchor's box goes back to the fill like any other box.
            used = np.zeros(len(und), bool)
            used[anchor_box[anchors]] = True
            fill_und = und[~used]
            read = fill_und[COL_CLF_TAG_ID].to_numpy()
            confident = (
                fill_und[COL_CLF_CONFIDENCE].to_numpy() >= clf_confident
            ) & np.isin(read, [int(t) for t in id_list])
            box_read = np.where(confident, read, -1).astype(np.int64)
        # The fill's heading also counts anchors as walking endpoints (more
        # samples for the glue offset); the output column keeps decodes only.
        fill_heading = heading
        if anchors is not None and anchors.any():
            ass_now = np.stack([fd[(t, COL_ASS_TYPE)].to_numpy() for t in id_list], 1)
            fill_heading, _ = body_heading(fd, id_list, ass_now, side)
        filled, _ = motion_fill(fd, id_list, fill_und, side, fill_heading, box_read)
        if anchors is not None:
            for j, t in enumerate(id_list):
                if anchors[:, j].any():
                    a = fd[(t, COL_ASS_TYPE)].to_numpy().copy()
                    a[anchors[:, j] & (a == ASS_TYPE_ORIGINAL)] = ASS_TYPE_YOLO_INFERRED
                    fd[(t, COL_ASS_TYPE)] = a

    # --- 7. final check --------------------------------------------------------
    final_removed = _final_check(fd, id_list, side, anchors, reach) if has_side else 0

    # --- 8. unreadable tags ------------------------------------------------------
    unreadable: list[dict[str, Any]] = []
    unreadable_yielded = 0
    n_missing = int(nb_tags) - len(id_list) if nb_tags else 0
    if long_gaps and n_missing > 0 and und is not None:
        old = len(id_list)
        fd, id_list, unreadable, unreadable_yielded = _unreadable(
            fd,
            id_list,
            und,
            clf_logits,
            clf_codebook,
            margins,
            n_missing,
            side,
            clf_min_margin,
        )
        if len(id_list) > old:
            heading = np.concatenate(
                [heading, np.full((n_frames, len(id_list) - old), np.nan)], axis=1
            )
            total_samples = n_frames * len(id_list)

    # --- 9. short gaps; 10. output -------------------------------------------
    _close_short_gaps(fd, id_list, interpolation_limit, side)
    fd = _heading_columns(fd, id_list, heading, interpolation_limit)
    fd = fd.sort_index(axis=1)
    fd = _compute_distances(fd, id_list)

    ass_after = fd.xs(COL_ASS_TYPE, axis=1, level=1)[id_list]
    located = fd.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna().sum(axis=1)
    interpolated = int((ass_after == ASS_TYPE_INTERPOLATED).values.sum())
    yolo_count = int((ass_after == ASS_TYPE_YOLO_INFERRED).values.sum())
    final_count = int((ass_after != ASS_TYPE_NONE).values.sum())
    total_gaps = total_samples - original_good + misreads
    total_detections = original_good
    from yoto.fill_tracklets import empty_counts

    metrics: CleaningMetrics = {
        "min_detections": int(min_detections),
        "n_input_ids": int(len(ids_in)),
        "n_kept_ids": int(len(id_list)),
        "nb_tags": int(nb_tags or 0),
        "n_missing_ids": max(0, int(nb_tags) - len(id_list)) if nb_tags else 0,
        "occupancy_mean": float(located.mean()),
        "occupancy_median": float(located.median()),
        "occupancy_min": int(located.min()),
        "occupancy_max": int(located.max()),
        "occupancy_frac": float(located.mean()) / nb_tags if nb_tags else 0.0,
        "total_samples": total_samples,
        "expected_samples": max(total_samples, n_frames * int(nb_tags or 0)),
        "total_detections": total_detections,
        "final_count": final_count,
        "original_good_count": original_good,
        "original_bad_count": misreads,
        "original_missing_count": total_samples - original_good,
        "total_gaps": total_gaps,
        "error_pct": 100.0 * misreads / total_detections if total_detections else 0.0,
        "original_bad_pct": 100.0 * misreads / total_samples if total_samples else 0.0,
        "original_missing_pct": (
            100.0 * (total_samples - original_good) / total_samples
            if total_samples
            else 0.0
        ),
        "filled_count": interpolated,
        "filled_pct_of_total": (
            100.0 * interpolated / total_samples if total_samples else 0.0
        ),
        "filled_pct_of_gaps": 100.0 * interpolated / total_gaps if total_gaps else 0.0,
        "yolo_inferred_count": yolo_count,
        "yolo_inferred_pct_of_gaps": (
            100.0 * yolo_count / total_gaps if total_gaps else 0.0
        ),
        "yolo_pruned_count": 0,
        "yolo_rechained_count": 0,
        "clf_runs_checked": 0,
        "clf_segments_wrong": 0,
        "clf_cells_reassigned": 0,
        "clf_cells_rejected": 0,
        "clf_cells_refilled": 0,
        "clf_runs_no_opinion": 0,
        "clf_candidates": 0,
        "clf_ids_admitted": len(admitted),
        "n_decoded_ids": int(n_decoded_ids),
        "clf_unreadable_found": len(unreadable),
        "clf_unreadable_cells": int(sum(u["cells"] for u in unreadable)),
        **{k: 0 for k in empty_counts() if not k.startswith("clf_")},
        "long_gap_recovered_count": 0,
        "final_jump_deleted_count": final_removed,
        "tag_size_px": side,
        "max_move_px": max_move_px,
        "misreads_deleted": misreads,
        "motion_filled": filled,
        "anchors": n_anchors,
        "anchors_dropped": anchors_dropped,
        "lookalike_boxes": n_lookalike,
        "final_check_removed": final_removed,
        "unreadable_yielded": unreadable_yielded,
        "heading_ants": len(offsets),
        "seconds": time.perf_counter() - t_start,
    }

    from yoto import __version__

    fd.attrs.update(input_attrs)
    if input_attrs.get("yoto_version") is not None:
        fd.attrs["yoto_detect_version"] = input_attrs["yoto_version"]
    fd.attrs.update(
        {
            "yoto_version": __version__,
            "yoto_stage": "clean",
            "yoto_clean_mode": "default",
            "yoto_cleaned_utc": datetime.now(timezone.utc).isoformat(),
            "yoto_nb_tags": int(nb_tags) if nb_tags else None,
            "yoto_below_floor_ids": below_floor,
            "yoto_tag_size_px": side,
            "yoto_max_move_px": max_move_px,
            "yoto_clf_used": bool(use_clf),
            "yoto_clf_confident": clf_confident if use_clf else None,
            "yoto_clf_long_gaps": long_gaps,
            "yoto_clf_admitted_ids": admitted,
            "yoto_clf_unreadable_tracks": unreadable,
            "yoto_glue_offsets_deg": {
                t: round(float(np.degrees(o)), 1) for t, o in offsets.items()
            },
            "yoto_misreads_deleted": misreads,
            "yoto_motion_filled": filled,
            "yoto_anchors": n_anchors,
            "yoto_anchors_dropped": anchors_dropped,
            "yoto_lookalike_boxes": n_lookalike,
            "yoto_final_check_removed": final_removed,
            "yoto_tag_size_mm": tag_size_mm,
            "yoto_median_tag_side_px": side,
            "yoto_mm_per_px": mm_per_px,
            "yoto_scale_sample_count": scale_n,
        }
    )
    return fd, id_list, metrics


def classifier_confidence(raw_pkl: str) -> tuple[float, str]:
    """Calibrated confidence threshold of the classifier that wrote the
    ``_clf_logits.npz`` sidecar next to *raw_pkl*.

    The sidecar names its checkpoint; the checkpoint stores ``threshold_99``
    (99% of its confident reads agree with clean's fills).  The recorded path
    is tried first, then the same file name under the recording's
    ``tracking/training/tag_classifier`` folder and the packaged models (a
    recording or a checkout may have moved since detect).  Returns the
    threshold and where it came from; ``DEFAULT_CLF_CONFIDENT`` when no
    checkpoint is found.
    """
    from pathlib import Path

    from yoto.constants import (
        CLF_LOGITS_SUFFIX,
        DEFAULT_CLF_CONFIDENT,
        TRACKING_DIR,
        TRAINING_SUBDIR,
    )
    from yoto.io import strip_pickle_ext

    npz = Path(f"{strip_pickle_ext(str(raw_pkl))}{CLF_LOGITS_SUFFIX}.npz")
    model = ""
    if npz.exists():
        with np.load(npz, allow_pickle=False) as z:
            model = str(z["model"]) if "model" in z else ""
    if model:
        name = Path(model).name
        recording = Path(raw_pkl).resolve().parent.parent.parent
        package = Path(__file__).resolve().parent
        candidates = [
            Path(model),
            recording / TRACKING_DIR / TRAINING_SUBDIR / "tag_classifier" / name,
            package / "models" / name,
            package.parent.parent / "models" / name,
        ]
        for path in candidates:
            if not path.exists():
                continue
            try:
                import torch

                ck = torch.load(path, map_location="cpu", weights_only=False)
                thr = ck.get("threshold_99")
            except Exception as exc:  # noqa: BLE001 - fall back below
                logger.warning("could not read %s (%s)", path, exc)
                continue
            if thr is not None:
                return float(thr), str(path)
    logger.warning(
        "classifier checkpoint not found -- using the shipped model's "
        "confidence threshold %.4f",
        DEFAULT_CLF_CONFIDENT,
    )
    return DEFAULT_CLF_CONFIDENT, "default"
