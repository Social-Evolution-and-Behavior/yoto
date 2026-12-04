"""YOLO-fill as a registry of numbered tracklets, judged by the tag classifier.

The legacy fill (``cleaning.py`` steps 6a-6c) writes cells straight into the
tracking table and repairs collisions afterwards, so by the time anything
looks at a filled run it is a set of float centroids whose provenance has to
be reconstructed.  Here the unit is the *tracklet* -- one chain life of one
tag, from one pass, carried with the YOLO box behind every frame -- and
nothing is written until every tracklet has been read, cut and placed.

Four rules hold for every placed tracklet (``tag_side`` is the recording's
measured median tag side, so each threshold scales with camera distance):

* **one box, at most one tag**;
* **one tag, at most one position per frame** -- an interpolated cell is a
  placeholder, not an occupant, exactly as the chain matcher treats it;
* **one animal, at most one tag** -- no two tags within
  ``same_animal_frac * tag_side`` of each other;
* **a speed bound** -- nothing that is not an AprilTag decode moves faster
  than ``max_speed_frac * tag_side`` per frame, inside a tracklet, across the
  seam between two, or along an interpolated bridge.

An AprilTag decode always wins: it is the only ground truth in the pipeline.

Chains start from decodes, so a tag whose decodes are hours apart keeps a
long gap even where the classifier reads it plainly.  After the decode-seeded
rounds, every free box that legibly reads as a tag missing at that frame
seeds one more chain (*seed_min_reads* > 0).  A tracklet holding a seed is
judged by the same rules; it only needs fewer legible reads for a verdict,
since the read that seeded it is already evidence of identity.

The legacy path is untouched and still runs whenever the classifier is off
or unavailable; see ``clean_tracking_data``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from yoto.cleaning import (
    _chain_pass,
    _cut_between,
    _extract_tag_arrays,
    _segment_by_identity,
    _writeback_tag_arrays,
)
from yoto.constants import (
    ASS_TYPE_INTERPOLATED,
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    COL_CENTER_X,
    COL_CENTER_Y,
    COL_CLF_TAG_ID,
)

logger = logging.getLogger(__name__)

#: A natural end of a chain life: where it started from a refresh, or died.
REASON_CHAIN = "chain"
#: Ends a cut created.  A cut is evidence of a change and never vouches.
REASON_CLASSIFIER = "classifier"
REASON_TRAJECTORY = "trajectory"
REASON_DECODE = "decode"
#: Where a read tracklet's unread end leaves its read core.  Continuous with
#: the core by construction, so it vouches -- but only toward that core.
REASON_EXTENSION = "extension"

#: Pass label of the chains grown from classifier seeds.
PASS_SEED = "seed"

#: Re-reads of a piece after a classifier cut before it is left unjudged.
_MAX_IDENTITY_DEPTH = 3

#: Boxes per chunk when reading every legible box against the codebook.
_READ_CHUNK = 65536

#: Most unread cells one end of a read tracklet may clear to join its tag.
#: A box switch leaves a handful; the cap keeps a misplaced read from
#: unwinding a long stretch it has no claim on.
_MAX_SEAM_TRIM = 40

_COUNT_KEYS = (
    "fill_tracklets_total",
    "fill_tracklets_assigned",
    "fill_tracklets_unassigned",
    "fill_cells_assigned",
    "fill_cells_unverified",
    "fill_cuts_classifier",
    "fill_cuts_trajectory",
    "fill_cells_dropped_decode",
    "fill_cells_dropped_same_animal",
    "fill_cells_dropped_conflict",
    "fill_cells_dropped_continuity",
    "fill_interp_removed_speed",
    "fill_interp_removed_same_animal",
    "fill_rounds_used",
    "clf_runs_checked",
    "clf_runs_no_opinion",
    "clf_cells_reassigned",
    "fill_cells_dropped_misread",
    "fill_cells_trimmed_at_seam",
    "fill_seeds",
    "fill_seeded_tracklets_assigned",
    "fill_seeded_cells_assigned",
)


def empty_counts() -> dict[str, int]:
    """Every count the registry reports, at zero.

    The legacy path reports these too, so the metrics carry one key set
    whichever path ran.
    """
    return {k: 0 for k in _COUNT_KEYS}


@dataclass
class FillTracklet:
    """One chain life of one tag: the boxes it took, frame by frame.

    ``box_ids`` covers frame positions ``start .. stop - 1`` with no holes;
    ``-1`` marks a frame the chain missed, which carries no position.
    ``tag_idx`` is the column of the tag whose chain built it -- provenance,
    not a claim: ``assigned`` is what the registry decided.
    """

    tid: int
    tag_idx: int
    pass_dir: str
    start: int
    box_ids: np.ndarray[Any, np.dtype[np.int64]]
    left_reason: str = REASON_CHAIN
    right_reason: str = REASON_CHAIN
    verdict: int | None = None
    n_legible: int = 0
    mean_margin: float = 0.0
    assigned: int | None = None
    parent: int | None = None
    round: int = 0
    note: str = ""
    #: For an unread extension of a read core: the core's frame position and
    #: box at the seam, which say where the core ended up.
    core_pos: int | None = None
    core_box: int | None = None
    #: Holds a box whose classifier read seeded it, not a decode.
    seeded: bool = False

    @property
    def stop(self) -> int:
        return self.start + len(self.box_ids)

    @property
    def n_boxes(self) -> int:
        return int((self.box_ids >= 0).sum())


@dataclass
class RegistryResult:
    """What the registry did: counts, notes, and every tracklet it judged."""

    counts: dict[str, int]
    candidates: list[dict[str, Any]]
    tracklets: list[FillTracklet] = field(default_factory=list)


@dataclass
class _Ctx:
    """Everything a tracklet is judged against, built once per run."""

    frames: np.ndarray[Any, np.dtype[Any]]
    by_frame: dict[Any, tuple[np.ndarray, np.ndarray]]
    box_xy: np.ndarray[Any, np.dtype[np.float64]]
    logits: np.ndarray[Any, np.dtype[np.float32]]
    codeword: np.ndarray[Any, np.dtype[np.bool_]]
    margins: np.ndarray[Any, np.dtype[np.float32]]
    id_list: np.ndarray[Any, np.dtype[Any]]
    col_of: dict[int, int]
    dist_max: float
    max_misses: int
    fill_limit: int
    max_move_px: float
    min_run: int
    max_hamming: int
    min_support: int
    min_margin: float
    window: int
    r_same: float
    v_max: float
    seed_min_reads: int = 0
    #: Per box: the column of the tracked tag it legibly reads as, or -1.
    read_col: np.ndarray[Any, np.dtype[np.int64]] | None = None
    next_tid: int = 0

    def new_tid(self) -> int:
        self.next_tid += 1
        return self.next_tid


@dataclass
class _Board:
    """The table as it stands: decodes, placeholders, and placed tracklets."""

    x: np.ndarray[Any, np.dtype[np.float64]]
    y: np.ndarray[Any, np.dtype[np.float64]]
    t: np.ndarray[Any, np.dtype[np.int64]]
    verified: np.ndarray[Any, np.dtype[np.bool_]]
    box_owner: dict[tuple[int, int], int] = field(default_factory=dict)
    owner_tag: dict[int, int] = field(default_factory=dict)
    #: (frame position, column) -> the box a placed fill holds there.
    cell_box: dict[tuple[int, int], int] = field(default_factory=dict)

    def held(self, j: int) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """Frames where tag *j* has real evidence (not a placeholder)."""
        col = self.t[:, j]
        return (col == ASS_TYPE_ORIGINAL) | (col == ASS_TYPE_YOLO_INFERRED)


# ---------------------------------------------------------------------------
# Building tracklets
# ---------------------------------------------------------------------------


def tracklets_from_claims(
    claims: list[dict[str, Any]],
    t_state: np.ndarray[Any, np.dtype[np.int64]],
    max_misses: int,
    ctx: _Ctx | None = None,
    round_no: int = 0,
) -> list[FillTracklet]:
    """Group a chain pass's claims into chain lives.

    Two consecutive claims of one tag from one pass belong to the same life
    unless the chain could not have carried its anchor between them: too
    many misses, or a frame in between where the tag already held a
    position the chain did not snap itself -- a decode, or a fill from the
    other pass.  ``_chain_pass`` refreshes its anchor on either, so the
    anchor can jump there, and splitting at every refresh is what keeps a
    tracklet's internal steps within the chain's search radius.

    *t_state* is the ``ass_type`` table after the passes ran.
    """
    groups: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for c in claims:
        groups.setdefault((int(c["tag_idx"]), str(c["pass"])), []).append(
            (int(c["frame_idx"]), int(c["box_id"]))
        )
    held = (t_state == ASS_TYPE_ORIGINAL) | (t_state == ASS_TYPE_YOLO_INFERRED)
    out: list[FillTracklet] = []
    tid = 0
    for (j, pass_dir), items in sorted(groups.items()):
        items.sort()
        pos = np.array([p for p, _ in items], dtype=np.int64)
        bid = np.array([b for _, b in items], dtype=np.int64)
        breaks = [0]
        for k in range(1, len(pos)):
            lo, hi = int(pos[k - 1]), int(pos[k])
            if hi - lo - 1 >= max_misses:
                breaks.append(k)
                continue
            # A claim of the other pass sits in t_state as YOLO_INFERRED too,
            # and this pass's own claims are exactly pos[k-1] and pos[k].
            if hi - lo > 1 and held[lo + 1 : hi, j].any():
                breaks.append(k)
        breaks.append(len(pos))
        for a, b in zip(breaks, breaks[1:]):
            first, last = int(pos[a]), int(pos[b - 1])
            ids = np.full(last - first + 1, -1, dtype=np.int64)
            ids[pos[a:b] - first] = bid[a:b]
            tid = ctx.new_tid() if ctx is not None else tid + 1
            out.append(FillTracklet(tid, j, pass_dir, first, ids, round=round_no))
    return out


def _xy(tr: FillTracklet, ctx: _Ctx) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame position of *tr*, NaN where the chain missed."""
    x = np.full(len(tr.box_ids), np.nan)
    y = np.full(len(tr.box_ids), np.nan)
    m = tr.box_ids >= 0
    x[m] = ctx.box_xy[tr.box_ids[m], 0]
    y[m] = ctx.box_xy[tr.box_ids[m], 1]
    return x, y


def _split(
    tr: FillTracklet,
    cuts: dict[int, str],
    ctx: _Ctx,
) -> list[FillTracklet]:
    """Cut *tr* before each local position in *cuts*; trim missed ends.

    A piece left with no box at all is dropped: it holds no evidence and no
    position.
    """
    bounds = sorted(p for p in cuts if 0 < p < len(tr.box_ids))
    edges = [0, *bounds, len(tr.box_ids)]
    out: list[FillTracklet] = []
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        seg = tr.box_ids[a:b]
        present = np.flatnonzero(seg >= 0)
        if present.size == 0:
            continue
        lo, hi = int(present[0]), int(present[-1]) + 1
        out.append(
            FillTracklet(
                tid=ctx.new_tid(),
                tag_idx=tr.tag_idx,
                pass_dir=tr.pass_dir,
                start=tr.start + a + lo,
                box_ids=seg[lo:hi].copy(),
                left_reason=tr.left_reason if k == 0 else cuts[edges[k]],
                right_reason=(
                    tr.right_reason if k == len(edges) - 2 else cuts[edges[k + 1]]
                ),
                parent=tr.tid,
                round=tr.round,
                seeded=tr.seeded,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Reading and cutting
# ---------------------------------------------------------------------------


def _classify(
    tr: FillTracklet, ctx: _Ctx, counts: dict[str, int]
) -> list[tuple[int, int, int]]:
    """Read *tr* with the rolling-window identity read; set its verdict.

    Returns the segments.  A tracklet whose segments name more than one tag
    gets no verdict here -- the caller cuts it first.
    """
    rows = tr.box_ids
    legible = (rows >= 0) & (ctx.margins[np.clip(rows, 0, None)] >= ctx.min_margin)
    n_leg = int(legible.sum())
    tr.n_legible = n_leg
    tr.mean_margin = float(ctx.margins[rows[legible]].mean()) if n_leg else 0.0
    tr.verdict = None
    # A seeded tracklet's own read is the evidence it exists at all, so it
    # needs fewer reads -- and no minimum length -- to earn a verdict.
    min_run = 1 if tr.seeded else ctx.min_run
    min_support = max(1, ctx.seed_min_reads) if tr.seeded else ctx.min_support
    if len(rows) < min_run or n_leg < min_support:
        return []
    segs = _segment_by_identity(
        rows, legible, ctx.logits, ctx.codeword, ctx.window, ctx.max_hamming
    )
    named = {s[2] for s in segs}
    if len(named) == 1:
        tr.verdict = int(next(iter(named)))
    return segs


def _trajectory_cuts(tr: FillTracklet, ctx: _Ctx) -> dict[int, str]:
    """Every step inside *tr* faster than the speed bound, across misses."""
    x, y = _xy(tr, ctx)
    p = np.flatnonzero(tr.box_ids >= 0)
    if p.size < 2:
        return {}
    speed = np.hypot(np.diff(x[p]), np.diff(y[p])) / np.diff(p)
    return {int(q): REASON_TRAJECTORY for q in p[1:][speed > ctx.v_max]}


def _settle(tr: FillTracklet, ctx: _Ctx, counts: dict[str, int]) -> list[FillTracklet]:
    """Cut *tr* on trajectory, then on identity, until every piece reads as
    at most one tag."""
    tcuts = _trajectory_cuts(tr, ctx)
    counts["fill_cuts_trajectory"] += len(tcuts)
    pieces = _split(tr, tcuts, ctx) if tcuts else [tr]
    out: list[FillTracklet] = []
    for p in pieces:
        out.extend(_settle_identity(p, ctx, counts, 0))
    return out


def _settle_identity(
    tr: FillTracklet, ctx: _Ctx, counts: dict[str, int], depth: int
) -> list[FillTracklet]:
    segs = _classify(tr, ctx, counts)
    if tr.verdict is not None:
        return _split_core(tr, segs, ctx)
    if len({s[2] for s in segs}) < 2:
        return [tr]
    if depth >= _MAX_IDENTITY_DEPTH:
        tr.note = "unsettled identity"
        return [tr]
    x, y = _xy(tr, ctx)
    cuts: dict[int, str] = {}
    for a, b in zip(segs, segs[1:]):
        if a[2] != b[2]:
            cuts[_cut_between(x, y, a[1], b[0], ctx.max_move_px)] = REASON_CLASSIFIER
    counts["fill_cuts_classifier"] += len(cuts)
    out: list[FillTracklet] = []
    for p in _split(tr, cuts, ctx):
        out.extend(_settle_identity(p, ctx, counts, depth + 1))
    return out


def _split_core(
    tr: FillTracklet, segs: list[tuple[int, int, int]], ctx: _Ctx
) -> list[FillTracklet]:
    """Separate a read tracklet's read core from its unread ends.

    A verdict is evidence about the frames that were read and the illegible
    frames *between* them -- nothing more.  Past the last read, the chain may
    have slid onto a neighbour that carries no readable tag, and no reading
    can see it: the boxes there are illegible either way.  Those ends become
    extensions with no verdict.  They are placed after every read tracklet,
    go to whatever tag their core went to, and survive only where they still
    join it under the speed and same-animal rules.
    """
    c0 = min(sg[0] for sg in segs)
    c1 = max(sg[1] for sg in segs)
    cuts = {k: REASON_EXTENSION for k in (c0, c1 + 1) if 0 < k < len(tr.box_ids)}
    if not cuts:
        return [tr]
    core_lo, core_hi = tr.start + c0, tr.start + c1
    out = _split(tr, cuts, ctx)
    for p in out:
        if p.start <= core_lo < p.stop:
            p.verdict, p.n_legible, p.mean_margin = (
                tr.verdict,
                tr.n_legible,
                tr.mean_margin,
            )
            continue
        seam = core_lo if p.stop <= core_lo else core_hi
        p.core_pos = seam
        p.core_box = int(tr.box_ids[seam - tr.start])
        legible = (p.box_ids >= 0) & (
            ctx.margins[np.clip(p.box_ids, 0, None)] >= ctx.min_margin
        )
        p.n_legible = int(legible.sum())
        p.note = "unread extension"
    return out


# ---------------------------------------------------------------------------
# Placing
# ---------------------------------------------------------------------------


def _nearest_held(board: _Board, j: int, pos: int, step: int) -> int | None:
    """Closest frame position before (*step* -1) or after (+1) *pos* where
    tag *j* holds real evidence."""
    held = board.held(j)
    if step < 0:
        idx = np.flatnonzero(held[:pos])
        return int(idx[-1]) if idx.size else None
    idx = np.flatnonzero(held[pos + 1 :])
    return int(idx[0]) + pos + 1 if idx.size else None


def _seam_ok(
    board: _Board, j: int, pos: int, xy: tuple[float, float], other: int, ctx: _Ctx
) -> bool:
    """Can tag *j* get from its cell at *other* to *xy* at *pos* in time?"""
    d = float(np.hypot(xy[0] - board.x[other, j], xy[1] - board.y[other, j]))
    return d <= ctx.v_max * abs(pos - other)


def _seams_ok(tr: FillTracklet, j: int, board: _Board, ctx: _Ctx) -> bool:
    """Both ends of *tr* reachable from tag *j*'s nearest evidence."""
    x, y = _xy(tr, ctx)
    first, last = tr.start, tr.stop - 1
    before = _nearest_held(board, j, first, -1)
    if before is not None and not _seam_ok(board, j, first, (x[0], y[0]), before, ctx):
        return False
    after = _nearest_held(board, j, last, +1)
    if after is not None and not _seam_ok(board, j, last, (x[-1], y[-1]), after, ctx):
        return False
    return True


def _trim_for_seams(
    tr: FillTracklet, j: int, board: _Board, ctx: _Ctx, counts: dict[str, int]
) -> None:
    """Let a read tracklet clear unread fills that block its seams.

    A tracklet with a verdict is evidence; a neighbouring fill placed without
    one is not.  Where the seam between them is faster than an ant, the
    unread cells give way one at a time, from the seam outward, until the
    tracklet joins whatever is left.  A decode or a verified fill never gives
    way, so the seam check that follows still refuses the tracklet there.
    """
    x, y = _xy(tr, ctx)
    ends = ((-1, tr.start, (x[0], y[0])), (+1, tr.stop - 1, (x[-1], y[-1])))
    for side, end, xy in ends:
        for _ in range(_MAX_SEAM_TRIM):
            other = _nearest_held(board, j, end, side)
            if other is None or _seam_ok(board, j, end, xy, other, ctx):
                break
            if board.t[other, j] != ASS_TYPE_YOLO_INFERRED or board.verified[other, j]:
                break
            board.t[other, j] = ASS_TYPE_NONE
            board.x[other, j] = board.y[other, j] = np.nan
            bid = board.cell_box.pop((other, j), None)
            if bid is not None:
                board.box_owner.pop((other, bid), None)
            counts["fill_cells_trimmed_at_seam"] += 1
            counts["fill_cells_assigned"] -= 1
            counts["fill_cells_unverified"] -= 1


def _vouches(tr: FillTracklet, j: int, board: _Board, ctx: _Ctx, side: int) -> bool:
    """Does this end of a no-verdict piece join tag *j*'s verified evidence?

    Only a natural chain end can vouch, only against a decode or a tracklet
    placed *with* a verdict, and only across a gap the chain itself could
    have carried.  An unverified neighbour does not vouch: trust would
    otherwise daisy-chain from one decode through any number of unread
    pieces.
    """
    reason = tr.left_reason if side < 0 else tr.right_reason
    if reason not in (REASON_CHAIN, REASON_EXTENSION):
        return False
    end = tr.start if side < 0 else tr.stop - 1
    other = _nearest_held(board, j, end, side)
    if other is None or abs(end - other) > ctx.max_misses + 1:
        return False
    if board.t[other, j] == ASS_TYPE_YOLO_INFERRED and not board.verified[other, j]:
        return False
    x, y = _xy(tr, ctx)
    k = 0 if side < 0 else -1
    return _seam_ok(board, j, end, (x[k], y[k]), other, ctx)


def _conflicts(
    tr: FillTracklet, j: int, board: _Board, ctx: _Ctx
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Which frames of *tr* tag *j* cannot take, and why.

    Returns ``(decode, same_animal, conflict, contradicted)`` masks over
    *tr*'s frames.  *contradicted* is True when tag *j* is decoded somewhere
    else at one of these frames: the decode says the tracklet is not *j*.
    """
    n = len(tr.box_ids)
    pos = np.arange(tr.start, tr.stop)
    present = tr.box_ids >= 0
    x, y = _xy(tr, ctx)
    decode = np.zeros(n, dtype=bool)
    same = np.zeros(n, dtype=bool)
    conflict = np.zeros(n, dtype=bool)

    for k in np.flatnonzero(present):
        if (int(pos[k]), int(tr.box_ids[k])) in board.box_owner:
            conflict[k] = True

    own_t = board.t[pos, j]
    own_d = np.hypot(x - board.x[pos, j], y - board.y[pos, j])
    own_orig = present & (own_t == ASS_TYPE_ORIGINAL)
    contradicted = bool((own_orig & ~(own_d < ctx.r_same)).any())
    decode |= own_orig
    conflict |= present & (own_t == ASS_TYPE_YOLO_INFERRED)
    # A frame this piece missed but the target already holds: no cell is
    # lost, but the piece must split there, or the held cell would sit
    # between two seams nobody checks.
    conflict |= ~present & board.held(j)[pos]

    others = np.ones(board.t.shape[1], dtype=bool)
    others[j] = False
    ot = board.t[pos][:, others]
    od = np.hypot(
        x[:, None] - board.x[pos][:, others], y[:, None] - board.y[pos][:, others]
    )
    real = (ot == ASS_TYPE_ORIGINAL) | (ot == ASS_TYPE_YOLO_INFERRED)
    same |= present & (real & (od < ctx.r_same)).any(axis=1)
    return decode, same & ~decode, conflict & ~decode & ~same, contradicted


def _write(tr: FillTracklet, j: int, board: _Board, ctx: _Ctx) -> None:
    x, y = _xy(tr, ctx)
    for k in np.flatnonzero(tr.box_ids >= 0):
        p = tr.start + int(k)
        board.x[p, j], board.y[p, j] = x[k], y[k]
        board.t[p, j] = ASS_TYPE_YOLO_INFERRED
        board.verified[p, j] = tr.verdict is not None
        board.box_owner[(p, int(tr.box_ids[k]))] = tr.tid
        board.cell_box[(p, j)] = int(tr.box_ids[k])
    board.owner_tag[tr.tid] = j
    tr.assigned = j


def _place(
    tr: FillTracklet,
    board: _Board,
    ctx: _Ctx,
    counts: dict[str, int],
    candidates: list[dict[str, Any]],
) -> list[FillTracklet]:
    """Decide where *tr* goes; returns the pieces it ended up as."""
    target = tr.tag_idx
    if tr.core_pos is not None and tr.core_box is not None:
        # An unread extension follows its core, wherever the core went.
        core_tid = board.box_owner.get((tr.core_pos, tr.core_box))
        if core_tid is None:
            counts["fill_cells_dropped_continuity"] += tr.n_boxes
            tr.note = "its read core was not placed"
            return [tr]
        target = board.owner_tag[core_tid]
    elif tr.verdict is not None:
        j_named = ctx.col_of.get(tr.verdict)
        if j_named is None:
            candidates.append(_candidate(tr, ctx))
            tr.note = "names an untracked tag"
            return [tr]
        target = j_named

    if tr.verdict is None and tr.core_pos is None and ctx.read_col is not None:
        # Too few reads for a verdict is not the same as no reads: a single
        # legible box naming another tracked tag is evidence against this
        # one, and placing the piece regardless would put the tag on that
        # animal (210 on 231's ant, video 000000 f13955).
        named = ctx.read_col[tr.box_ids[tr.box_ids >= 0]]
        if ((named >= 0) & (named != target)).any():
            counts["fill_cells_dropped_misread"] += tr.n_boxes
            tr.note = "a read names another tag"
            return [tr]

    decode, same, conflict, contradicted = _conflicts(tr, target, board, ctx)
    if tr.verdict is not None and contradicted:
        # The tag it reads as is decoded elsewhere at the same frames.  The
        # decode wins and the read is discarded, not the cells: the piece is
        # judged again as an unread fill of the tag that built it.
        tr.verdict = None
        tr.note = "verdict contradicted by a decode"
        target = tr.tag_idx
        decode, same, conflict, _ = _conflicts(tr, target, board, ctx)

    present = tr.box_ids >= 0
    counts["fill_cells_dropped_decode"] += int((decode & present).sum())
    counts["fill_cells_dropped_same_animal"] += int((same & present).sum())
    counts["fill_cells_dropped_conflict"] += int((conflict & present).sum())
    drop = decode | same | conflict
    if drop.any():
        cuts = {}
        for k in np.flatnonzero(np.diff(drop.astype(np.int8)) != 0) + 1:
            cuts[int(k)] = REASON_DECODE
        kept = tr.box_ids.copy()
        kept[drop] = -1
        stub = FillTracklet(
            tr.tid,
            tr.tag_idx,
            tr.pass_dir,
            tr.start,
            kept,
            tr.left_reason,
            tr.right_reason,
            tr.verdict,
            tr.n_legible,
            tr.mean_margin,
            parent=tr.parent,
            round=tr.round,
            seeded=tr.seeded,
        )
        pieces = _split(stub, cuts, ctx)
        for p in pieces:
            # A conflict removes frames, not the read: the pieces keep it.
            p.verdict, p.n_legible, p.mean_margin = (
                tr.verdict,
                tr.n_legible,
                tr.mean_margin,
            )
        tr.note = tr.note or "split by conflicts"
    else:
        pieces = [tr]

    for p in pieces:
        if p.verdict is not None:
            _trim_for_seams(p, target, board, ctx, counts)
        ok = _seams_ok(p, target, board, ctx)
        if ok and p.verdict is None:
            ok = _vouches(p, target, board, ctx, -1) or _vouches(
                p, target, board, ctx, +1
            )
        if not ok:
            counts["fill_cells_dropped_continuity"] += p.n_boxes
            p.note = p.note or "not continuous"
            continue
        _write(p, target, board, ctx)
        counts["fill_cells_assigned"] += p.n_boxes
        if p.seeded:
            counts["fill_seeded_tracklets_assigned"] += 1
            counts["fill_seeded_cells_assigned"] += p.n_boxes
        if p.verdict is None:
            counts["fill_cells_unverified"] += p.n_boxes
        if target != p.tag_idx:
            counts["clf_cells_reassigned"] += p.n_boxes
    return pieces


def _candidate(tr: FillTracklet, ctx: _Ctx) -> dict[str, Any]:
    """The attrs summary of a stretch that reads as a tag nobody tracks."""
    return {
        "tag_id": int(tr.verdict) if tr.verdict is not None else -1,
        "source_tag": int(ctx.id_list[tr.tag_idx]),
        "frame_start": int(ctx.frames[tr.start]),
        "frame_end": int(ctx.frames[tr.stop - 1]),
        "n_frames": len(tr.box_ids),
        "n_legible": tr.n_legible,
        "mean_margin": round(tr.mean_margin, 3),
    }


def _read_ids(ctx: _Ctx) -> tuple[np.ndarray, np.ndarray]:
    """Box ids that legibly read as a tracked tag, and that tag's column.

    A box reads as a tag when its margin clears *min_margin* and the sign
    pattern of its bit logits is within *max_hamming* of that tag's codeword
    -- the same bound a window vote uses.
    """
    rows = np.flatnonzero(ctx.margins >= ctx.min_margin)
    if rows.size == 0:
        return rows, rows
    nbits = ctx.codeword.shape[1]
    tags = np.asarray([int(t) for t in ctx.id_list], dtype=np.int64)
    cw = ctx.codeword[tags]
    best = np.empty(rows.size, dtype=np.int64)
    dist = np.empty(rows.size, dtype=np.int64)
    for a in range(0, rows.size, _READ_CHUNK):
        bits = ctx.logits[rows[a : a + _READ_CHUNK], :nbits] > 0.0
        d = (bits[:, None, :] != cw[None, :, :]).sum(2)
        best[a : a + _READ_CHUNK] = d.argmin(1)
        dist[a : a + _READ_CHUNK] = d.min(1)
    ok = dist <= ctx.max_hamming
    return rows[ok], best[ok]


def _seed_tracklets(
    board: _Board,
    ctx: _Ctx,
    forbidden: dict[int, set[int]],
    round_no: int,
    counts: dict[str, int],
) -> list[FillTracklet]:
    """Chains grown from free boxes that read as a tag missing there.

    A seed is a box no tag holds, legibly reading as tag *j* at a frame where
    *j* has no real position.  Seeds enter a fresh forward and backward pass
    as anchors, restricted to the seeded tags and sharing every placed claim,
    so the chains can only grow into holes.  Each seed is also recorded as a
    claim of both passes: it is part of the tracklets that start from it.
    """
    if ctx.read_col is not None:
        rows = np.flatnonzero(ctx.read_col >= 0)
        cols = ctx.read_col[rows]
    else:
        rows, cols = _read_ids(ctx)
    box_pos = np.full(len(ctx.box_xy), -1, dtype=np.int64)
    for pos, f in enumerate(ctx.frames):
        entry = ctx.by_frame.get(f)
        if entry is not None:
            box_pos[np.asarray(entry[1], dtype=np.int64)] = pos
    owned = {bid for _pos, bid in board.box_owner}
    best: dict[tuple[int, int], int] = {}
    for bid, j in zip(rows.tolist(), cols.tolist()):
        pos = int(box_pos[bid])
        if pos < 0 or bid in owned or bid in forbidden.get(j, ()):
            continue
        if board.t[pos, j] in (ASS_TYPE_ORIGINAL, ASS_TYPE_YOLO_INFERRED):
            continue
        k = (pos, j)
        if k not in best or ctx.margins[bid] > ctx.margins[best[k]]:
            best[k] = bid
    counts["fill_seeds"] = len(best)
    if not best:
        return []

    xs, ys, ts = board.x.copy(), board.y.copy(), board.t.copy()
    claimed: dict[int, set[int]] = {}
    for pos, bid in board.box_owner:
        claimed.setdefault(int(ctx.frames[pos]), set()).add(bid)
    for (pos, j), bid in best.items():
        xs[pos, j], ys[pos, j] = ctx.box_xy[bid]
        ts[pos, j] = ASS_TYPE_YOLO_INFERRED
        claimed.setdefault(int(ctx.frames[pos]), set()).add(bid)
    seeded_tags = {j for _pos, j in best}
    claims: list[dict[str, Any]] = []
    for forward, label in ((True, f"{PASS_SEED}_fwd"), (False, f"{PASS_SEED}_bwd")):
        _n, c = _chain_pass(
            xs,
            ys,
            ts,
            ctx.frames,
            ctx.by_frame,
            dist_max=ctx.dist_max,
            max_consecutive_misses=ctx.max_misses,
            yolo_fill_limit=ctx.fill_limit,
            forward=forward,
            per_tag_forbidden=forbidden,
            candidate_tag_indices=seeded_tags,
            claimed_per_frame=claimed,
            pass_label=label,
        )
        claims.extend(c)
        claims.extend(
            {"frame_idx": pos, "box_id": bid, "tag_idx": j, "pass": label}
            for (pos, j), bid in best.items()
        )
    seed_set = {(pos, bid) for (pos, _j), bid in best.items()}
    out = tracklets_from_claims(claims, ts, ctx.max_misses, ctx, round_no)
    for tr in out:
        tr.seeded = any(
            (tr.start + k, int(b)) in seed_set
            for k, b in enumerate(tr.box_ids.tolist())
            if b >= 0
        )
    return out


def _evidence_order(tr: FillTracklet) -> tuple[int, int, float, int]:
    return (tr.verdict is None, -tr.n_legible, -tr.mean_margin, tr.tid)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _warn_close_decodes(board: _Board, ctx: _Ctx) -> None:
    """Two decodes inside the same-animal radius mean the radius is wrong."""
    orig = board.t == ASS_TYPE_ORIGINAL
    n_close = 0
    for i in np.flatnonzero(orig.sum(axis=1) >= 2):
        k = np.flatnonzero(orig[i])
        d = np.hypot(
            board.x[i, k][:, None] - board.x[i, k][None, :],
            board.y[i, k][:, None] - board.y[i, k][None, :],
        )
        n_close += int((d[np.triu_indices(len(k), 1)] < ctx.r_same).sum())
    if n_close:
        logger.warning(
            "%d pair(s) of different decoded tags sit within the same-animal "
            "radius (%.1f px) -- the radius is too large for this recording "
            "and will discard real tracking",
            n_close,
            ctx.r_same,
        )


def run_registry_fill(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    undecoded_df: pd.DataFrame,
    by_frame: dict[Any, tuple[np.ndarray, np.ndarray]],
    *,
    clf_logits: np.ndarray[Any, np.dtype[np.float32]],
    clf_codebook: np.ndarray[Any, np.dtype[np.float32]],
    margins: np.ndarray[Any, np.dtype[np.float32]],
    tag_size_px: float,
    tag_size_multiplier: float,
    max_consecutive_misses: int,
    yolo_fill_limit: int,
    max_move_px: float,
    min_run: int,
    max_hamming: int,
    min_support: int,
    min_margin: float,
    window: int,
    max_rounds: int,
    same_animal_frac: float,
    max_speed_frac: float,
    seed_min_reads: int = 0,
) -> RegistryResult:
    """Fill gaps from undecoded YOLO boxes, one judged tracklet at a time.

    Replaces legacy steps 6a-6c and the old verification.  Mutates
    *frame_data* once, at the end.  *clf_logits* and *margins* are
    row-aligned with *undecoded_df*, whose row position is the box id
    ``by_frame`` uses.
    """
    counts = empty_counts()
    candidates: list[dict[str, Any]] = []
    side = float(tag_size_px) if np.isfinite(tag_size_px) else float("nan")
    if not np.isfinite(side):
        logger.warning(
            "no tag size measured -- the same-animal and speed rules are off"
        )
    ctx = _Ctx(
        frames=frame_data.index.to_numpy(),
        by_frame=by_frame,
        box_xy=np.column_stack(
            [
                undecoded_df[COL_CENTER_X].to_numpy(np.float64),
                undecoded_df[COL_CENTER_Y].to_numpy(np.float64),
            ]
        ),
        logits=clf_logits,
        codeword=clf_codebook > 0.5,
        margins=margins,
        id_list=id_list,
        col_of={int(t): j for j, t in enumerate(id_list)},
        dist_max=tag_size_px * tag_size_multiplier,
        max_misses=max_consecutive_misses,
        fill_limit=yolo_fill_limit,
        max_move_px=max_move_px,
        min_run=min_run,
        max_hamming=max_hamming,
        min_support=min_support,
        min_margin=min_margin,
        window=window,
        r_same=same_animal_frac * side if np.isfinite(side) else 0.0,
        v_max=max_speed_frac * side if np.isfinite(side) else float("inf"),
        seed_min_reads=seed_min_reads,
    )
    read_rows, read_cols = _read_ids(ctx)
    ctx.read_col = np.full(len(ctx.box_xy), -1, dtype=np.int64)
    ctx.read_col[read_rows] = read_cols
    x0, y0, t0 = _extract_tag_arrays(frame_data, id_list)
    board = _Board(x0.copy(), y0.copy(), t0.copy(), np.zeros(t0.shape, dtype=bool))
    _warn_close_decodes(board, ctx)

    # Round 1: forward and backward deliberately do not share their claims,
    # as in the legacy fill -- a box both want must surface as two tracklets
    # claiming it, for the classifier to settle, rather than go silently to
    # whichever pass ran first.
    xs, ys, ts = x0.copy(), y0.copy(), t0.copy()
    claims: list[dict[str, Any]] = []
    for forward, label in ((True, "fwd"), (False, "bwd")):
        _n, c = _chain_pass(
            xs,
            ys,
            ts,
            ctx.frames,
            by_frame,
            dist_max=ctx.dist_max,
            max_consecutive_misses=max_consecutive_misses,
            yolo_fill_limit=yolo_fill_limit,
            forward=forward,
            pass_label=label,
        )
        claims.extend(c)
    pending = tracklets_from_claims(claims, ts, max_consecutive_misses, ctx, 1)

    forbidden: dict[int, set[int]] = {}
    judged: list[FillTracklet] = []
    for rnd in range(1, max(1, max_rounds) + 1):
        counts["fill_rounds_used"] = rnd
        pieces: list[FillTracklet] = []
        for tr in pending:
            pieces.extend(_settle(tr, ctx, counts))
        placed = 0
        for tr in sorted(pieces, key=_evidence_order):
            for p in _place(tr, board, ctx, counts, candidates):
                judged.append(p)
                if p.assigned is not None:
                    placed += 1
                else:
                    forbidden.setdefault(p.tag_idx, set()).update(
                        int(b) for b in p.box_ids[p.box_ids >= 0]
                    )
        logger.info(
            "registry round %d: %d tracklets judged, %d placed",
            rnd,
            len(pieces),
            placed,
        )
        if placed == 0 or rnd >= max_rounds:
            if placed and rnd >= max_rounds:
                logger.warning(
                    "registry stopped at the %d-round cap with tracklets still "
                    "being placed",
                    max_rounds,
                )
            break

        # Re-chain into the holes.  Conflicts are settled now, so the passes
        # share one claim set seeded with every placed box.
        claimed: dict[int, set[int]] = {}
        for pos, bid in board.box_owner:
            claimed.setdefault(int(ctx.frames[pos]), set()).add(bid)
        xs, ys, ts = board.x.copy(), board.y.copy(), board.t.copy()
        claims = []
        for forward, label in ((True, "fwd"), (False, "bwd")):
            _n, c = _chain_pass(
                xs,
                ys,
                ts,
                ctx.frames,
                by_frame,
                dist_max=ctx.dist_max,
                max_consecutive_misses=max_consecutive_misses,
                yolo_fill_limit=yolo_fill_limit,
                forward=forward,
                per_tag_forbidden=forbidden,
                claimed_per_frame=claimed,
                pass_label=label,
            )
            claims.extend(c)
        pending = tracklets_from_claims(
            claims, ts, max_consecutive_misses, ctx, rnd + 1
        )
        if not pending:
            break

    if seed_min_reads > 0:
        rnd = counts["fill_rounds_used"] + 1
        pieces = []
        for tr in _seed_tracklets(board, ctx, forbidden, rnd, counts):
            pieces.extend(_settle(tr, ctx, counts))
        placed = 0
        for tr in sorted(pieces, key=_evidence_order):
            for p in _place(tr, board, ctx, counts, candidates):
                judged.append(p)
                placed += p.assigned is not None
        logger.info(
            "registry seed round: %d seeds, %d tracklets judged, %d placed",
            counts["fill_seeds"],
            len(pieces),
            placed,
        )

    _writeback_tag_arrays(frame_data, id_list, board.x, board.y, board.t)
    counts["fill_tracklets_total"] = len(judged)
    counts["clf_runs_checked"] = sum(
        len(p.box_ids) >= min_run and p.n_legible >= min_support for p in judged
    )
    counts["clf_runs_no_opinion"] = sum(p.verdict is None for p in judged)
    counts["fill_tracklets_assigned"] = sum(p.assigned is not None for p in judged)
    counts["fill_tracklets_unassigned"] = (
        counts["fill_tracklets_total"] - counts["fill_tracklets_assigned"]
    )
    logger.info(
        "registry: %d tracklets, %d placed (%d cells, %d unread), "
        "%d trajectory and %d identity cuts, %d noted",
        counts["fill_tracklets_total"],
        counts["fill_tracklets_assigned"],
        counts["fill_cells_assigned"],
        counts["fill_cells_unverified"],
        counts["fill_cuts_trajectory"],
        counts["fill_cuts_classifier"],
        len(candidates),
    )
    return RegistryResult(counts, candidates, judged)


# ---------------------------------------------------------------------------
# Admitting ids the decode floor dropped
# ---------------------------------------------------------------------------


def read_support(
    undecoded_df: pd.DataFrame,
    clf_logits: np.ndarray[Any, np.dtype[np.float32]],
    clf_codebook: np.ndarray[Any, np.dtype[np.float32]],
    margins: np.ndarray[Any, np.dtype[np.float32]],
    tag_ids: list[int],
    *,
    min_margin: float,
    max_hamming: int,
    v_max: float,
) -> dict[int, dict[str, float]]:
    """How strongly, and how coherently, the classifier reads each tag.

    For each id in *tag_ids*: the legible reads naming it (margin over
    *min_margin*, bits within *max_hamming* of its codeword), the share of
    read frames holding two such reads, and the share of steps between
    consecutive reads faster than *v_max* px per frame.  One animal gives
    many reads, almost never two at once, never a teleport.
    """
    nbits = int(np.asarray(clf_codebook).shape[1])
    codeword = np.asarray(clf_codebook) > 0.5
    legible = margins >= min_margin
    if COL_CLF_TAG_ID in undecoded_df.columns:
        named = undecoded_df[COL_CLF_TAG_ID].to_numpy().astype(np.int64)
    else:
        named = np.full(len(undecoded_df), -1, dtype=np.int64)
        rows = np.flatnonzero(legible)
        for a in range(0, rows.size, _READ_CHUNK):
            bits = clf_logits[rows[a : a + _READ_CHUNK], :nbits] > 0.0
            d = (bits[:, None, :] != codeword[None, :, :]).sum(2)
            named[rows[a : a + _READ_CHUNK]] = d.argmin(1)
    ok = legible & (named >= 0) & (named < len(codeword))
    rows = np.flatnonzero(ok)
    ham = (clf_logits[rows, :nbits] > 0.0) != codeword[named[rows]]
    rows = rows[ham.sum(1) <= max_hamming]
    frame = undecoded_df.index.to_numpy().astype(np.int64)
    cx = undecoded_df[COL_CENTER_X].to_numpy(np.float64)
    cy = undecoded_df[COL_CENTER_Y].to_numpy(np.float64)
    out: dict[int, dict[str, float]] = {}
    for t in tag_ids:
        k = rows[named[rows] == t]
        k = k[np.argsort(frame[k], kind="stable")]
        f = frame[k]
        uniq, counts = np.unique(f, return_counts=True)
        double = float((counts > 1).mean()) if uniq.size else 0.0
        viol = 0.0
        if k.size > 1:
            dt = np.diff(f)
            step = np.hypot(np.diff(cx[k]), np.diff(cy[k]))
            moving = dt > 0
            if moving.any():
                viol = float((step[moving] / dt[moving] > v_max).mean())
        out[int(t)] = {
            "reads": float(k.size),
            "double_frac": double,
            "speed_viol_frac": viol,
        }
    return out


# ---------------------------------------------------------------------------
# After interpolation
# ---------------------------------------------------------------------------


def guard_interpolation(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    tag_size_px: float,
    same_animal_frac: float,
    max_speed_frac: float,
) -> dict[str, int]:
    """Remove interpolated cells that break the speed or same-animal rule.

    Interpolation runs after the last jump check, so nothing else tests the
    line it draws: a one-frame bridge between two unrelated fills can span
    600 px.  An interpolated cell is a guess; where it collides with real
    evidence of another tag the guess goes, and where two guesses collide
    both go, since one of them is wrong and neither is evidence.  Removed
    cells become NONE and are not re-interpolated.
    """
    out = {"fill_interp_removed_speed": 0, "fill_interp_removed_same_animal": 0}
    if not np.isfinite(tag_size_px):
        return out
    v_max = max_speed_frac * tag_size_px
    r_same = same_animal_frac * tag_size_px
    x, y, t = _extract_tag_arrays(frame_data, id_list)
    interp = t == ASS_TYPE_INTERPOLATED
    real = (t == ASS_TYPE_ORIGINAL) | (t == ASS_TYPE_YOLO_INFERRED)
    remove = np.zeros(t.shape, dtype=bool)

    for j in range(t.shape[1]):
        anchors = np.flatnonzero(real[:, j])
        if anchors.size < 2:
            continue
        present = ~np.isnan(x[:, j])
        # Every interpolated cell lies between two consecutive anchors.  The
        # actual steps are tested, not the anchor-to-anchor average: a bridge
        # can hold cells drawn along an older line (step 3 interpolates too,
        # before the fill moved an endpoint), and then the average passes
        # while one real step is a jump.
        for lo, hi in zip(anchors, anchors[1:]):
            if hi - lo < 2 or not interp[lo + 1 : hi, j].any():
                continue
            k = lo + np.flatnonzero(present[lo : hi + 1])
            step = np.hypot(np.diff(x[k, j]), np.diff(y[k, j])) / np.diff(k)
            if (step > v_max).any():
                remove[lo + 1 : hi, j] |= interp[lo + 1 : hi, j]
    out["fill_interp_removed_speed"] = int(remove.sum())

    keep = ~remove
    for i in np.flatnonzero((interp & keep).any(axis=1)):
        k = np.flatnonzero((interp[i] | real[i]) & keep[i])
        if k.size < 2:
            continue
        d = np.hypot(
            x[i, k][:, None] - x[i, k][None, :], y[i, k][:, None] - y[i, k][None, :]
        )
        np.fill_diagonal(d, np.inf)
        close = d < r_same
        ik = interp[i, k]
        # A guess beside real evidence of another tag, or beside another guess.
        hit = ik & (close & (real[i, k][None, :] | ik[None, :])).any(axis=1)
        remove[i, k[hit]] = True
    out["fill_interp_removed_same_animal"] = int(remove.sum()) - (
        out["fill_interp_removed_speed"]
    )

    if remove.any():
        x[remove] = np.nan
        y[remove] = np.nan
        t[remove] = ASS_TYPE_NONE
        _writeback_tag_arrays(frame_data, id_list, x, y, t)
    return out


def registry_table(
    tracklets: list[FillTracklet],
    frames: np.ndarray[Any, np.dtype[Any]],
    id_list: np.ndarray[Any, np.dtype[Any]],
) -> pd.DataFrame:
    """One row per judged tracklet, for ``--debug-snapshots``."""
    rows = []
    for tr in tracklets:
        rows.append(
            {
                "tid": tr.tid,
                "parent": tr.parent,
                "round": tr.round,
                "built_by": int(id_list[tr.tag_idx]),
                "pass": tr.pass_dir,
                "frame_start": int(frames[tr.start]),
                "frame_end": int(frames[tr.stop - 1]),
                "n_boxes": tr.n_boxes,
                "left": tr.left_reason,
                "right": tr.right_reason,
                "verdict": tr.verdict,
                "n_legible": tr.n_legible,
                "mean_margin": round(tr.mean_margin, 3),
                "assigned": (
                    int(id_list[tr.assigned]) if tr.assigned is not None else None
                ),
                "note": tr.note,
            }
        )
    return pd.DataFrame(rows)
