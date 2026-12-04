"""The unreadable-tag search: the last stretch of the classifier's long gaps.

Some tags never read.  On video 000000 tag 126 had its code partly covered:
YOLO boxes it on most frames and the classifier's presence logit calls it a
tag (median 19.5), but its 36 bit logits sit near zero (mean |logit| 0.34,
against 9-12 for a legible tag), so neither AprilTag nor the classifier ever
names it and no chain starts from it.  When ``--nb-tags`` says ids are still
missing after the registry, this module looks for exactly that signature:

1. **Candidates** -- undecoded boxes that are never legible, have a tag's
   presence logit, and sit farther than the same-animal radius from every
   tracked tag at that frame (which also excludes every box a tag holds).
2. **Tracklets** -- candidates chained frame to frame (the registry's search
   radius and miss budget).  A tracklet counts when it is long enough and
   silent (low mean |bit logit|).  A static one whose spot keeps holding
   boxes when it is gone is a fixed object -- a paint mark, a seed -- and is
   dropped.
3. **Ambiguity** -- a tracklet a tracked tag could also be is skipped: one
   whose ends are within reach of a tag that is in a gap at the time.
   "Reach" is how far decoded tags actually move over that many frames on
   this video (a high percentile), never more than the speed bound allows.
4. **Linking** -- a track starts from the longest tracklet left and takes
   the tracklet behind the shortest reachable gap, again and again; then
   each end is walked frame by frame on a lower presence floor, which is
   what follows a tag at rest, seen at an angle.
5. **Signature links** -- across longer gaps position alone cannot pick the
   animal, but a silent code is not silent everywhere: the track's pooled
   bits land near one codeword (126 at 5 bits on video 000000).  A tracklet
   whose own pooled bits are within a few bits of that codeword, within
   reach and fitting in the hole, is linked; growth (4) then resumes.
6. **Round trips** -- a piece the track jumps out to and straight back from
   (it returns to where it left) is another animal it visited, and goes.
7. Up to the missing number of tracks are kept, each written as YOLO fills
   under a placeholder id (``PLACEHOLDER_TAG_ID_BASE`` upward).  The pooled
   bits' nearest codeword is recorded as a hint only: it links pieces of one
   animal, but it is not proof of that animal's id.

Each track found joins the tracked tags before the next search, so two
placeholder tracks can never share an animal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from yoto.constants import (
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    PLACEHOLDER_TAG_ID_BASE,
    UNREADABLE_AMBIGUITY_GAP,
    UNREADABLE_EXTEND_PRESENCE,
    UNREADABLE_EXTEND_SIDES,
    UNREADABLE_FIXED_SPOT_FRAC,
    UNREADABLE_MAX_LINK_GAP,
    UNREADABLE_MAX_MEAN_ABS_BIT,
    UNREADABLE_MIN_COVER_FRAC,
    UNREADABLE_MIN_TRACKLET_BOXES,
    UNREADABLE_REACH_PERCENTILE,
    UNREADABLE_SEED_PRESENCE,
    UNREADABLE_SIGNATURE_MAX_BITS,
    UNREADABLE_SIGNATURE_MAX_GAP,
    UNREADABLE_STATIC_SIDES,
    UNREADABLE_VISIT_GAP,
)

#: Gap lengths (frames) the reach table is measured at; reach in between is
#: interpolated.
_REACH_DT = np.array([1, 2, 3, 5, 8, 12, 20, 30, 45, 60])
#: The same for the long gaps signature links cross.
_LONG_REACH_DT = np.array([60, 90, 120, 200, 300, 500, 700, 1000])
#: Extension and linking alternate until a track stops growing, at most this
#: many times.
_MAX_GROW_ITERS = 5

_COUNT_KEYS = (
    "unreadable_tracklets",
    "unreadable_fixed_spots",
    "unreadable_ambiguous",
    "unreadable_tracks",
    "unreadable_cells",
)


def empty_counts() -> dict[str, int]:
    """Every count the search reports, at zero."""
    return {k: 0 for k in _COUNT_KEYS}


@dataclass
class UnreadableTrack:
    """One silent animal: the boxes it holds, by frame position."""

    tag_id: int
    pos: np.ndarray[Any, np.dtype[np.int64]]
    box: np.ndarray[Any, np.dtype[np.int64]]
    nearest_id: int
    nearest_hamming: int
    second_hamming: int

    def summary(self, n_frames: int) -> dict[str, Any]:
        return {
            "tag_id": self.tag_id,
            "cells": int(len(self.pos)),
            "cover": round(len(self.pos) / n_frames, 4) if n_frames else 0.0,
            "first_pos": int(self.pos[0]),
            "last_pos": int(self.pos[-1]),
            "nearest_id": self.nearest_id,
            "nearest_hamming": self.nearest_hamming,
            "second_hamming": self.second_hamming,
        }


def _chain(
    rows: np.ndarray[Any, np.dtype[np.int64]],
    bpos: np.ndarray[Any, np.dtype[np.int64]],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    radius: float,
    max_misses: int,
) -> list[np.ndarray[Any, np.dtype[np.int64]]]:
    """Chain boxes *rows* frame to frame, nearest pair first.

    A chain takes at most one box per frame and ends after *max_misses*
    frames without one.  Returns each chain's box rows in frame order.
    """
    rows = rows[np.argsort(bpos[rows], kind="stable")]
    done: list[list[int]] = []
    active: list[list[Any]] = []  # [box rows, x, y, last frame position]
    cut = np.flatnonzero(np.diff(bpos[rows])) + 1
    for group in np.split(rows, cut) if len(rows) else []:
        p = int(bpos[group[0]])
        done.extend(a[0] for a in active if p - a[3] > max_misses + 1)
        active = [a for a in active if p - a[3] <= max_misses + 1]
        taken: set[int] = set()
        if active:
            ax = np.array([a[1] for a in active])
            ay = np.array([a[2] for a in active])
            d = np.hypot(bx[group][:, None] - ax[None], by[group][:, None] - ay[None])
            used: set[int] = set()
            for flat in np.argsort(d, axis=None):
                i, k = divmod(int(flat), len(active))
                if d[i, k] > radius:
                    break
                if i in taken or k in used:
                    continue
                b = int(group[i])
                active[k][0].append(b)
                active[k][1], active[k][2], active[k][3] = bx[b], by[b], p
                taken.add(i)
                used.add(k)
        for i, b in enumerate(group.tolist()):
            if i not in taken:
                active.append([[b], bx[b], by[b], p])
    done.extend(a[0] for a in active)
    return [np.asarray(t, dtype=np.int64) for t in done]


def _reach_table(
    tx: np.ndarray[Any, np.dtype[np.float64]],
    ty: np.ndarray[Any, np.dtype[np.float64]],
    decoded: np.ndarray[Any, np.dtype[np.bool_]],
    dts: np.ndarray[Any, np.dtype[np.int64]] = _REACH_DT,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """High-percentile displacement of decoded tags over each gap in *dts*."""
    out = np.full(len(dts), np.nan)
    for i, dt in enumerate(dts):
        if dt >= len(tx):
            break
        both = decoded[:-dt] & decoded[dt:]
        if both.any():
            d = np.hypot(tx[dt:] - tx[:-dt], ty[dt:] - ty[:-dt])[both]
            out[i] = np.percentile(d, UNREADABLE_REACH_PERCENTILE)
    if np.isnan(out).all():
        return np.zeros(len(dts))
    # Fill gaps from the shorter lag and keep it monotone.
    for i in range(len(out)):
        if np.isnan(out[i]):
            out[i] = out[i - 1] if i else 0.0
    return np.maximum.accumulate(out)


def _nearest_tag_distance(
    rows: np.ndarray[Any, np.dtype[np.int64]],
    bpos: np.ndarray[Any, np.dtype[np.int64]],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    tx: np.ndarray[Any, np.dtype[np.float64]],
    ty: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Distance from each box in *rows* to the nearest tag placed that frame."""
    out = np.full(len(rows), np.inf)
    if tx.shape[1] == 0:
        return out
    step = 100_000
    for a in range(0, len(rows), step):
        r = rows[a : a + step]
        d = np.hypot(tx[bpos[r]] - bx[r, None], ty[bpos[r]] - by[r, None])
        out[a : a + step] = np.where(np.isnan(d), np.inf, d).min(axis=1)
    return out


def _fixed_spot_index(
    bpos: np.ndarray[Any, np.dtype[np.int64]],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    cell: float,
) -> dict[tuple[int, int], np.ndarray[Any, np.dtype[np.int64]]]:
    """Frame positions holding any box, per grid cell of side *cell*."""
    ok = bpos >= 0
    keys = pd.DataFrame(
        {
            "gx": np.floor(bx[ok] / cell).astype(np.int64),
            "gy": np.floor(by[ok] / cell).astype(np.int64),
            "p": bpos[ok],
        }
    )
    return {
        (int(gx), int(gy)): np.unique(g["p"].to_numpy())
        for (gx, gy), g in keys.groupby(["gx", "gy"])
    }


def _is_fixed_spot(
    t: np.ndarray[Any, np.dtype[np.int64]],
    bpos: np.ndarray[Any, np.dtype[np.int64]],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    spots: dict[tuple[int, int], np.ndarray[Any, np.dtype[np.int64]]],
    cell: float,
    n_frames: int,
) -> bool:
    """A static tracklet (or track) whose spot holds boxes when it is gone."""
    mx, my = float(np.median(bx[t])), float(np.median(by[t]))
    # Most boxes, not all: one stray box must not make a fixed object move.
    if np.percentile(np.hypot(bx[t] - mx, by[t] - my), 90) > cell:
        return False
    gx, gy = int(np.floor(mx / cell)), int(np.floor(my / cell))
    near = [
        spots[(gx + i, gy + j)]
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        if (gx + i, gy + j) in spots
    ]
    if not near:
        return False
    p = np.unique(np.concatenate(near))
    p0, p1 = int(bpos[t[0]]), int(bpos[t[-1]])
    # Group the spot's frames into visits.  The stay this tracklet belongs
    # to is left out whole: an ant resting there fills one long stay, which
    # must not count as the spot being busy without it.
    cut = np.flatnonzero(np.diff(p) > UNREADABLE_VISIT_GAP) + 1
    other = 0
    for v in np.split(p, cut):
        if v[-1] < p0 or v[0] > p1:
            other += len(v)
    return other >= UNREADABLE_FIXED_SPOT_FRAC * max(1, n_frames - (p1 - p0 + 1))


def _ambiguous(
    t: np.ndarray[Any, np.dtype[np.int64]],
    bpos: np.ndarray[Any, np.dtype[np.int64]],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    tx: np.ndarray[Any, np.dtype[np.float64]],
    ty: np.ndarray[Any, np.dtype[np.float64]],
    prev_known: np.ndarray[Any, np.dtype[np.int64]],
    next_known: np.ndarray[Any, np.dtype[np.int64]],
    known_cum: np.ndarray[Any, np.dtype[np.int64]],
    reach: Any,
) -> bool:
    """Could a tracked tag in a gap be this tracklet?"""
    p0, p1 = int(bpos[t[0]]), int(bpos[t[-1]])
    placed = known_cum[p1 + 1] - known_cum[p0] > 0
    for p, b, nb in ((p0, t[0], prev_known[p0]), (p1, t[-1], next_known[p1])):
        dt = np.abs(nb - p)
        cand = ~placed & (nb >= 0) & (nb < len(tx)) & (dt <= UNREADABLE_AMBIGUITY_GAP)
        for j in np.flatnonzero(cand):
            q = int(nb[j])
            if np.hypot(bx[b] - tx[q, j], by[b] - ty[q, j]) <= reach(int(dt[j])):
                return True
    return False


def _segment_ends(
    pos: np.ndarray[Any, np.dtype[np.int64]], max_misses: int
) -> tuple[list[int], list[int]]:
    """Indices into *pos* of each segment's first and last cell."""
    br = np.flatnonzero(np.diff(pos) > max_misses + 1)
    return [0, *(br + 1).tolist()], [*br.tolist(), len(pos) - 1]


def _drop_speed_outliers(
    track: dict[int, int],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    v_max: float,
) -> None:
    """Remove cells whose steps beat the speed bound, until none do.

    A cell faster than an ant on both sides is a stray box; at a track end
    one side is enough.
    """
    while len(track) >= 2:
        p = np.array(sorted(track))
        b = np.array([track[int(q)] for q in p])
        sp = np.hypot(np.diff(bx[b]), np.diff(by[b])) / np.diff(p)
        fast = sp > v_max
        if not fast.any():
            return
        bad_in = np.r_[False, fast]
        bad_out = np.r_[fast, False]
        last = np.arange(len(p)) == len(p) - 1
        first = np.arange(len(p)) == 0
        bad = (bad_in & bad_out) | (bad_in & last) | (bad_out & first)
        if not bad.any():
            # Two fast steps never share a cell: drop the later cell of the
            # first fast step, which leaves the earlier stretch intact.
            bad = np.r_[False, fast] & ~np.r_[fast, False]
            bad[np.flatnonzero(bad)[1:]] = False
        for q in p[bad]:
            del track[int(q)]


def find_unreadable_tracks(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    undecoded_df: pd.DataFrame,
    *,
    clf_logits: np.ndarray[Any, np.dtype[np.float32]],
    clf_codebook: np.ndarray[Any, np.dtype[np.float32]],
    margins: np.ndarray[Any, np.dtype[np.float32]],
    n_missing: int,
    tag_size_px: float,
    dist_max: float,
    max_misses: int,
    min_margin: float,
    same_animal_frac: float,
    max_speed_frac: float,
) -> tuple[list[UnreadableTrack], dict[str, int]]:
    """Find up to *n_missing* silent tags; see the module docstring.

    Reads *frame_data* only.  Returns the tracks found and the counts.
    """
    counts = empty_counts()
    if n_missing <= 0 or not np.isfinite(tag_size_px) or len(undecoded_df) == 0:
        return [], counts
    frames = frame_data.index.to_numpy()
    n = len(frames)
    bpos = pd.Index(frames).get_indexer(undecoded_df.index.to_numpy()).astype(np.int64)
    bx = undecoded_df[COL_CENTER_X].to_numpy(np.float64)
    by = undecoded_df[COL_CENTER_Y].to_numpy(np.float64)
    lg = np.asarray(clf_logits, dtype=np.float32)
    pres = lg[:, -1]
    abs_bit = np.abs(lg[:, :-1]).mean(axis=1)
    legible = np.asarray(margins) >= min_margin
    r_same = same_animal_frac * tag_size_px
    v_max = max_speed_frac * tag_size_px
    cell = UNREADABLE_STATIC_SIDES * tag_size_px

    tx = np.stack(
        [frame_data[(t, COL_CENTER_X)].to_numpy(np.float64) for t in id_list], axis=1
    )
    ty = np.stack(
        [frame_data[(t, COL_CENTER_Y)].to_numpy(np.float64) for t in id_list], axis=1
    )
    decoded = np.stack(
        [
            frame_data[(t, COL_ASS_TYPE)].to_numpy() == ASS_TYPE_ORIGINAL
            for t in id_list
        ],
        axis=1,
    )
    table = _reach_table(tx, ty, decoded)

    long_table = _reach_table(tx, ty, decoded, _LONG_REACH_DT)

    def reach(dt: int) -> float:
        return float(min(dist_max + np.interp(dt, _REACH_DT, table), v_max * dt))

    def long_reach(dt: int) -> float:
        return float(
            min(dist_max + np.interp(dt, _LONG_REACH_DT, long_table), v_max * dt)
        )

    bits = lg[:, :-1]
    code = np.asarray(clf_codebook) > 0.5

    spots = _fixed_spot_index(bpos, bx, by, cell)
    base = np.flatnonzero(
        (bpos >= 0) & ~legible & (pres >= UNREADABLE_EXTEND_PRESENCE)
    ).astype(np.int64)
    taken_ids = {int(t) for t in id_list}
    used_boxes: set[int] = set()
    tracks: list[UnreadableTrack] = []

    for _k in range(n_missing):
        first_search = not tracks
        free_rows = base[_nearest_tag_distance(base, bpos, bx, by, tx, ty) > r_same]
        free_rows = np.array(
            [b for b in free_rows.tolist() if b not in used_boxes], dtype=np.int64
        )
        if not len(free_rows):
            break
        seeds = free_rows[pres[free_rows] >= UNREADABLE_SEED_PRESENCE]
        chains = _chain(seeds, bpos, bx, by, dist_max, max_misses)
        known = ~np.isnan(tx)
        ar = np.arange(n)[:, None]
        prev_known = np.maximum.accumulate(np.where(known, ar, -1), axis=0)
        next_known = np.minimum.accumulate(np.where(known, ar, n)[::-1], axis=0)[::-1]
        known_cum = np.vstack(
            [np.zeros((1, known.shape[1]), np.int64), known.cumsum(0)]
        )

        good: list[np.ndarray[Any, np.dtype[np.int64]]] = []
        for t in chains:
            if len(t) < UNREADABLE_MIN_TRACKLET_BOXES:
                continue
            if abs_bit[t].mean() > UNREADABLE_MAX_MEAN_ABS_BIT:
                continue
            counts["unreadable_tracklets"] += int(first_search)
            if _is_fixed_spot(t, bpos, bx, by, spots, cell, n):
                counts["unreadable_fixed_spots"] += int(first_search)
                continue
            if _ambiguous(
                t, bpos, bx, by, tx, ty, prev_known, next_known, known_cum, reach
            ):
                counts["unreadable_ambiguous"] += int(first_search)
                continue
            good.append(t)
        if not good:
            break

        def grow(
            tracklets: list[np.ndarray[Any, np.dtype[np.int64]]],
        ) -> dict[int, int]:
            return _grow(
                tracklets,
                free_rows,
                bpos,
                bx,
                by,
                pres,
                reach,
                max_misses,
                tag_size_px,
                r_same,
            )

        track = _grow_by_signature(
            good, grow, bpos, bx, by, bits, code, long_reach, max_misses
        )
        _drop_speed_outliers(track, bx, by, v_max)
        _drop_round_trips(track, bx, by, dist_max, r_same)
        if len(track) < UNREADABLE_MIN_COVER_FRAC * n:
            break
        pos = np.array(sorted(track), dtype=np.int64)
        box = np.array([track[int(p)] for p in pos], dtype=np.int64)
        # Tracklets were judged one by one; a track assembled from several
        # can still sit on one spot that is busy when it is gone.
        if _is_fixed_spot(box, bpos, bx, by, spots, cell, n):
            counts["unreadable_fixed_spots"] += 1
            used_boxes.update(box.tolist())
            continue
        sign = lg[box, :-1].mean(axis=0) > 0
        h = ((np.asarray(clf_codebook) > 0.5) != sign[None]).sum(axis=1)
        order = np.argsort(h, kind="stable")
        tag_id = PLACEHOLDER_TAG_ID_BASE
        while tag_id in taken_ids:
            tag_id += 1
        taken_ids.add(tag_id)
        tracks.append(
            UnreadableTrack(
                tag_id=tag_id,
                pos=pos,
                box=box,
                nearest_id=int(order[0]),
                nearest_hamming=int(h[order[0]]),
                second_hamming=int(h[order[1]]) if len(order) > 1 else -1,
            )
        )
        used_boxes.update(box.tolist())
        # The track joins the tracked tags: the next search must not take
        # its animal, and a tag in a gap is now judged against it too.
        col_x = np.full(n, np.nan)
        col_y = np.full(n, np.nan)
        col_x[pos], col_y[pos] = bx[box], by[box]
        tx = np.column_stack([tx, col_x])
        ty = np.column_stack([ty, col_y])
        counts["unreadable_tracks"] += 1
        counts["unreadable_cells"] += int(len(pos))
    return tracks, counts


def _grow_by_signature(
    good: list[np.ndarray[Any, np.dtype[np.int64]]],
    grow: Any,
    bpos: np.ndarray[Any, np.dtype[np.int64]],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    bits: np.ndarray[Any, np.dtype[np.float32]],
    code: np.ndarray[Any, np.dtype[np.bool_]],
    long_reach: Any,
    max_misses: int,
) -> dict[int, int]:
    """Grow a track, then link across long gaps on its own codeword.

    After each signature link, ordinary growth resumes from the whole track
    (it is the longest tracklet, so *grow* starts from it).
    """
    track = grow(good)
    sign = [bits[t].mean(axis=0) > 0 for t in good]
    used: set[int] = set()
    for _ in range(len(good)):
        tb = np.array([track[p] for p in sorted(track)])
        h = (code != (bits[tb].mean(axis=0) > 0)[None]).sum(axis=1)
        word = code[int(np.argmin(h))]
        pos = np.array(sorted(track))
        s_idx, e_idx = _segment_ends(pos, max_misses)
        best: tuple[int, int] | None = None
        for k, t in enumerate(good):
            if (
                k in used
                or int((sign[k] != word).sum()) > UNREADABLE_SIGNATURE_MAX_BITS
            ):
                continue
            tp = bpos[t]
            # After a segment end, or before a segment start; either way the
            # tracklet must fit in the hole the track leaves there.
            for pe in (int(pos[e]) for e in e_idx):
                gap = int(tp[0]) - pe
                nxt = pos[pos > pe]
                if not 0 < gap <= UNREADABLE_SIGNATURE_MAX_GAP or (
                    len(nxt) and nxt[0] < tp[-1]
                ):
                    continue
                d = np.hypot(bx[t[0]] - bx[track[pe]], by[t[0]] - by[track[pe]])
                if d <= long_reach(gap) and (best is None or gap < best[0]):
                    best = (gap, k)
            for ps in (int(pos[s]) for s in s_idx):
                gap = ps - int(tp[-1])
                prv = pos[pos < ps]
                if not 0 < gap <= UNREADABLE_SIGNATURE_MAX_GAP or (
                    len(prv) and prv[-1] > tp[0]
                ):
                    continue
                d = np.hypot(bx[t[-1]] - bx[track[ps]], by[t[-1]] - by[track[ps]])
                if d <= long_reach(gap) and (best is None or gap < best[0]):
                    best = (gap, k)
        if best is None:
            break
        k = best[1]
        used.add(k)
        for p, b in zip(bpos[good[k]].tolist(), good[k].tolist()):
            track.setdefault(int(p), int(b))
        whole = np.array([track[p] for p in sorted(track)], dtype=np.int64)
        track = grow([whole] + [t for j, t in enumerate(good) if j not in used])
    return track


def _drop_round_trips(
    track: dict[int, int],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    jump: float,
    r_same: float,
) -> None:
    """Remove pieces the track jumps out to and straight back from.

    The track is cut wherever it moves more than *jump* between two cells.
    A piece shorter than a neighbour, after which the track comes back to
    within *r_same* of where it left, is another animal it visited (video
    000000 f17648: 670 px out to an untagged ant and back to the resting
    tag).
    """
    while True:
        p = np.array(sorted(track))
        b = np.array([track[int(q)] for q in p])
        far = np.flatnonzero(np.hypot(np.diff(bx[b]), np.diff(by[b])) > jump)
        cuts = np.r_[0, far + 1, len(p)]
        for k in range(1, len(cuts) - 2):
            a1, m0, m1, c0 = cuts[k] - 1, cuts[k], cuts[k + 1], cuts[k + 1]
            back = np.hypot(bx[b[a1]] - bx[b[c0]], by[b[a1]] - by[b[c0]])
            longest = max(cuts[k] - cuts[k - 1], cuts[k + 2] - cuts[k + 1])
            if back <= r_same and m1 - m0 < longest:
                for q in p[m0:m1].tolist():
                    del track[int(q)]
                break
        else:
            return


def _grow(
    good: list[np.ndarray[Any, np.dtype[np.int64]]],
    free_rows: np.ndarray[Any, np.dtype[np.int64]],
    bpos: np.ndarray[Any, np.dtype[np.int64]],
    bx: np.ndarray[Any, np.dtype[np.float64]],
    by: np.ndarray[Any, np.dtype[np.float64]],
    pres: np.ndarray[Any, np.dtype[np.float32]],
    reach: Any,
    max_misses: int,
    tag_size_px: float,
    r_same: float,
) -> dict[int, int]:
    """One track: the longest tracklet, linked and extended until it stops."""
    good = sorted(good, key=len, reverse=True)
    t_pos = [bpos[t] for t in good]
    used = np.zeros(len(good), dtype=bool)
    used[0] = True
    track: dict[int, int] = {int(p): int(b) for p, b in zip(t_pos[0], good[0])}
    starts = np.array([p[0] for p in t_pos])
    ends = np.array([p[-1] for p in t_pos])

    order = free_rows[np.argsort(bpos[free_rows], kind="stable")]
    fpos = bpos[order]
    n_pos = int(bpos.max()) + 2
    first = np.searchsorted(fpos, np.arange(n_pos + 1))
    radius = UNREADABLE_EXTEND_SIDES * tag_size_px

    def agrees(k: int) -> bool:
        """Every frame tracklet *k* shares with the track is on its animal."""
        for p, bk in zip(t_pos[k].tolist(), good[k].tolist()):
            bt = track.get(p)
            if bt is not None and np.hypot(bx[bk] - bx[bt], by[bk] - by[bt]) > r_same:
                return False
        return True

    def link() -> bool:
        grew = False
        while True:
            pos = np.array(sorted(track))
            s_idx, e_idx = _segment_ends(pos, max_misses)
            best: tuple[int, int] | None = None
            # A tracklet joins at a segment end when its first frame past the
            # end (or last frame before a start) is within reach of it.  It
            # may overlap the track: pieces of one animal often share a few
            # frames, and only the frames it adds are taken.
            for idx, step in [(e, 1) for e in e_idx] + [(s, -1) for s in s_idx]:
                pe = int(pos[idx])
                b = track[pe]
                near = (starts <= pe + UNREADABLE_MAX_LINK_GAP) & (ends > pe)
                if step < 0:
                    near = (ends >= pe - UNREADABLE_MAX_LINK_GAP) & (starts < pe)
                for k in np.flatnonzero(~used & near):
                    tp = t_pos[k]
                    i = (
                        int(np.searchsorted(tp, pe, side="right"))
                        if step > 0
                        else int(np.searchsorted(tp, pe, side="left")) - 1
                    )
                    q = int(tp[i])
                    gap = abs(q - pe)
                    if gap > UNREADABLE_MAX_LINK_GAP or q in track:
                        continue
                    if best is not None and gap >= best[0]:
                        continue
                    bk = int(good[k][i])
                    d = np.hypot(bx[bk] - bx[b], by[bk] - by[b])
                    if d <= reach(gap) and agrees(k):
                        best = (gap, int(k))
            if best is None:
                return grew
            k = best[1]
            used[k] = True
            for p, bk in zip(t_pos[k].tolist(), good[k].tolist()):
                track.setdefault(int(p), int(bk))
            grew = True

    def extend() -> bool:
        grew = False
        pos = np.array(sorted(track))
        s_idx, e_idx = _segment_ends(pos, max_misses)
        for idx, step in [(e, 1) for e in e_idx] + [(s, -1) for s in s_idx]:
            p = int(pos[idx])
            ax, ay = bx[track[p]], by[track[p]]
            q, miss = p + step, 0
            while 0 <= q < n_pos - 1 and q not in track and miss <= max_misses:
                rows = order[first[q] : first[q + 1]]
                if len(rows):
                    d = np.hypot(bx[rows] - ax, by[rows] - ay)
                    i = int(np.argmin(d))
                    if d[i] <= radius:
                        track[q] = int(rows[i])
                        ax, ay, miss = bx[rows[i]], by[rows[i]], 0
                        grew = True
                        q += step
                        continue
                miss += 1
                q += step
        return grew

    for _ in range(_MAX_GROW_ITERS):
        a = link()
        b = extend()
        if not (a or b):
            break
    return track


def write_unreadable_tracks(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    tracks: list[UnreadableTrack],
    undecoded_df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray[Any, np.dtype[Any]]]:
    """Add each track as a tag column of YOLO fills; return the new id list."""
    if not tracks:
        return frame_data, id_list
    metrics = list(frame_data[id_list[0]].columns)
    bx = undecoded_df[COL_CENTER_X].to_numpy(np.float64)
    by = undecoded_df[COL_CENTER_Y].to_numpy(np.float64)
    n = len(frame_data.index)
    new = []
    for tr in tracks:
        block = pd.DataFrame(np.nan, index=frame_data.index, columns=metrics)
        cx = np.full(n, np.nan)
        cy = np.full(n, np.nan)
        cx[tr.pos], cy[tr.pos] = bx[tr.box], by[tr.box]
        block[COL_CENTER_X] = cx
        block[COL_CENTER_Y] = cy
        kind = np.full(n, ASS_TYPE_NONE, dtype=np.int64)
        kind[tr.pos] = ASS_TYPE_YOLO_INFERRED
        block[COL_ASS_TYPE] = kind
        block.columns = pd.MultiIndex.from_product(
            [[tr.tag_id], metrics], names=frame_data.columns.names
        )
        new.append(block)
    attrs = dict(frame_data.attrs)
    out = pd.concat([frame_data, *new], axis=1)
    out.attrs = attrs
    ids = np.array(sorted([*id_list.tolist(), *(tr.tag_id for tr in tracks)]))
    return out, ids
