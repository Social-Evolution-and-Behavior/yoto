"""Data cleaning and interpolation for AprilTag tracking data.

This module post-processes the raw detection DataFrame produced by the
detection pipeline.  It removes spurious IDs, fills short gaps via
linear interpolation, detects and deletes tracking jumps, and computes
quality metrics.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import pandas as pd

from yoto.exceptions import EmptyTrackingError
from yoto.constants import (
    ASS_TYPE_INTERPOLATED,
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    ASS_TYPE_YOLO_INFERRED,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    COL_CLF_BIT_MARGIN,
    COL_CORNERS,
    COL_DISTANCE,
    CORNER_COLS,
    DEFAULT_CLF_MIN_MARGIN,
    DEFAULT_CLF_VERIFY_MAX_HAMMING,
    DEFAULT_CLF_VERIFY_MIN_RUN,
    DEFAULT_CLF_VERIFY_MIN_SUPPORT,
    DEFAULT_CLF_VERIFY_WINDOW,
    DEFAULT_CLF_MAX_ROUNDS,
    DEFAULT_CLF_ADMIT_IDS,
    DEFAULT_CLF_FIND_UNREADABLE,
    DEFAULT_CLF_ADMIT_MAX_DOUBLE_FRAC,
    DEFAULT_CLF_ADMIT_MAX_SPEED_VIOL_FRAC,
    DEFAULT_CLF_ADMIT_READ_FRAC,
    DEFAULT_CLF_SEED_MIN_READS,
    DEFAULT_MAX_SPEED_FRAC,
    DEFAULT_SAME_ANIMAL_FRAC,
    DEFAULT_FINAL_JUMP_PASS,
    DEFAULT_INTERPOLATION_LIMIT,
    DEFAULT_MAX_CONSECUTIVE_MISSES,
    DEFAULT_MAX_JUMP_DISTANCE,
    DEFAULT_MIN_GAP_RECOVERY_FRAMES,
    DEFAULT_TAG_SIZE_MULTIPLIER,
    DEFAULT_RECHAIN_AFFECTED_ONLY,
    DEFAULT_RECOVER_LONG_GAPS,
    DEFAULT_SCALE_SAMPLE_SIZE,
    DEFAULT_TAG_SIZE_MM,
    DEFAULT_YOLO_FILL_LIMIT,
    MIN_DETECTION_FRAC,
    PICKLE_EXT,
)
from yoto.io import (
    corner_tag_ids,
    find_pickle,
    is_pickle,
    load_corners,
    strip_pickle_ext,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Quality metrics type
# ---------------------------------------------------------------------------

CleaningMetrics = dict[str, int | float]
"""Dictionary of quality metrics returned by :func:`clean_tracking_data`."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_duplicate_ids(df: pd.DataFrame, frame_col: str) -> pd.DataFrame:
    """Pick one row per ``(frame, tag_id)`` when a tag was decoded twice.

    A physical ant carries a single tag, so two decodes of the same ID in
    one frame mean at most one is genuine (the other is an AprilTag
    misdecode elsewhere in the frame).  Rather than blindly keeping the
    first occurrence, choose the candidate whose center best continues the
    tag's own trajectory: the position interpolated (per axis, via
    :func:`numpy.interp`) from the frames where that tag *was* decoded
    unambiguously — exactly once.  Tags that are ambiguous in every frame
    they appear (no singleton anchor) fall back to the first occurrence.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format detections with a plain ``tag_id`` column and *frame_col*
        as a column (i.e. after ``reset_index``).  Its index must be unique.
    frame_col : str
        Name of the frame-number column.

    Returns
    -------
    pd.DataFrame
        *df* with all but one row dropped from each duplicated group.
    """
    sizes = df.groupby([frame_col, "tag_id"])[frame_col].transform("size")
    dup = sizes.to_numpy() > 1
    if not dup.any():
        return df

    has_xy = COL_CENTER_X in df.columns and COL_CENTER_Y in df.columns

    # Anchor trajectories: only frames where a tag was decoded exactly once.
    anchors: dict[Any, pd.DataFrame] = {}
    if has_xy:
        anchors = {
            tid: g.sort_values(frame_col) for tid, g in df.loc[~dup].groupby("tag_id")
        }

    keep = np.ones(len(df), dtype=bool)
    n_continuity = n_fallback = 0
    for (frame, tid), grp in df.loc[dup].groupby([frame_col, "tag_id"]):
        idxs = grp.index.to_numpy()
        anc = anchors.get(tid)
        if anc is not None and len(anc):
            ex = np.interp(frame, anc[frame_col], anc[COL_CENTER_X])
            ey = np.interp(frame, anc[frame_col], anc[COL_CENTER_Y])
            d = (grp[COL_CENTER_X] - ex) ** 2 + (grp[COL_CENTER_Y] - ey) ** 2
            winner = idxs[int(np.argmin(d.to_numpy()))]
            n_continuity += 1
        else:
            winner = idxs[0]
            n_fallback += 1
        keep[df.index.get_indexer(idxs[idxs != winner])] = False

    dup_ids = sorted(int(x) for x in df.loc[dup, "tag_id"].unique())
    logger.warning(
        "Duplicate tag IDs in raw detection data (%d rows across %d tags): %s. "
        "Resolved %d group(s) by trajectory continuity, %d by first occurrence "
        "(no unambiguous anchor).",
        int(dup.sum()),
        len(dup_ids),
        dup_ids,
        n_continuity,
        n_fallback,
    )
    return df[keep]


def _ensure_wide(frame_data: pd.DataFrame) -> pd.DataFrame:
    """Convert a long-format detection pkl to wide MultiIndex format if needed.

    The raw pkl produced by ``yoto detect`` is long format (one row per
    detection, columns ``tag_id / center_x / center_y / corners``).  This
    function pivots it to the wide ``(tag_id, metric)`` MultiIndex format
    expected by the rest of cleaning.  Already-wide DataFrames pass through
    unchanged.

    Duplicate ``(frame, tag_id)`` pairs (same tag ID decoded from two YOLO
    boxes in the same frame) are resolved by :func:`_resolve_duplicate_ids`
    (trajectory continuity); all occurrences are preserved in the raw pkl.
    """
    if isinstance(frame_data.columns, pd.MultiIndex):
        return frame_data
    if "tag_id" not in frame_data.columns:
        return frame_data

    attrs = dict(frame_data.attrs)

    df = frame_data.reset_index()  # bring COL_FRAME back as a plain column
    frame_col = df.columns[0]  # "frame"

    df = _resolve_duplicate_ids(df, frame_col)

    # A raw pickle written before the flat-column format stores corners as one
    # object column of (4, 2) arrays.  Expand it here so everything downstream
    # — and the clean pickle we write — uses a single numeric representation.
    if COL_CORNERS in df.columns:
        flat = load_corners(df).reshape(len(df), 8)
        for i, name in enumerate(CORNER_COLS):
            df[name] = flat[:, i]
        df = df.drop(columns=COL_CORNERS)

    # Every value column is numeric, so one pivot suffices and the result keeps
    # float dtype (a mixed-type pivot yields object dtype, which breaks
    # np.sqrt in _compute_distances).
    value_cols = [
        c for c in [COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS] if c in df.columns
    ]
    wide = df.pivot(index=frame_col, columns="tag_id", values=value_cols)
    wide = wide.astype(float)

    # pivot gives (metric, tag_id); swap to (tag_id, metric)
    wide.columns = pd.MultiIndex.from_tuples(
        [(b, a) for a, b in wide.columns], names=[None, None]
    )
    wide = wide.sort_index(axis=1)
    wide.index.name = frame_col

    n_frames = attrs.get("yoto_n_frames")
    if n_frames is not None:
        wide = wide.reindex(range(int(n_frames)))

    wide.attrs = attrs
    return wide


def _interpolate_data(
    frame_data: pd.DataFrame,
    limit: int = DEFAULT_INTERPOLATION_LIMIT,
    whole_gaps_only: bool = False,
) -> pd.DataFrame:
    """Linearly interpolate gaps in all numeric columns.

    Corner columns are excluded: a quad is a measurement, not a position
    estimate, so interpolating one produces a tag outline that no longer
    matches its own ``center_x`` / ``center_y``.

    Parameters
    ----------
    frame_data : pd.DataFrame
        Tracking DataFrame with MultiIndex columns.
    limit : int
        Maximum number of consecutive NaN frames to fill.
    whole_gaps_only : bool
        When False, up to *limit* frames are filled from **each** end of
        every interior gap, whatever its length, so a gap longer than
        *limit* gets a stub at both sides that closes nothing.  Step 3
        keeps this on purpose, ahead of the jump check.  When True, only
        gaps of at most *limit* frames are filled, and completely; a
        longer gap is left untouched, so no position is invented where the
        tag was never seen on both sides.

    Returns
    -------
    pd.DataFrame
        DataFrame with its interior gaps filled as described above.
    """
    for col in frame_data.columns:
        if (col[-1] if isinstance(col, tuple) else col) in CORNER_COLS:
            continue
        if not pd.api.types.is_numeric_dtype(frame_data[col]):
            continue
        if not whole_gaps_only:
            frame_data[col] = frame_data[col].interpolate(
                method="linear",
                limit=limit,
                limit_direction="both",
                limit_area="inside",
            )
            continue
        missing = frame_data[col].isna()
        if not missing.any():
            continue
        # Length of the NaN run each cell belongs to.
        run_id = (missing != missing.shift()).cumsum()
        run_len = missing.groupby(run_id).transform("size")
        filled = frame_data[col].interpolate(method="linear", limit_area="inside")
        frame_data[col] = filled.where(~missing | (run_len <= limit))
    return frame_data


def _delete_jump_blocks(
    frame_data: pd.DataFrame,
    tag_id: Any,
    max_distance: float = DEFAULT_MAX_JUMP_DISTANCE,
    preserve_last_original: bool = True,
) -> tuple[pd.DataFrame, pd.Index]:
    """Remove contiguous blocks of frames where a tag jumped unrealistically.

    Within each contiguous block of ``distance > max_distance`` frames,
    the last *original* detection is preserved (so subsequent
    interpolation has a valid anchor) and everything else is cleared.

    Parameters
    ----------
    frame_data : pd.DataFrame
        Tracking DataFrame.
    tag_id : Any
        Column-level tag identifier.
    max_distance : float
        Pixel-distance threshold above which a detection is considered a
        tracking jump.

    Returns
    -------
    tuple[pd.DataFrame, pd.Index]
        Updated DataFrame and the index of deleted rows.
    """
    delete_cols = (COL_CENTER_X, COL_CENTER_Y, COL_DISTANCE)

    sub = frame_data[tag_id]
    jump = sub[COL_DISTANCE].gt(max_distance)
    grp = jump.ne(jump.shift(fill_value=False)).cumsum()
    grp = grp.where(jump)

    to_delete: list[pd.Index] = []

    for g, idx in grp.groupby(grp).groups.items():
        if pd.isna(g):
            continue

        # ``idx`` is a pd.Index of *labels* (frame numbers).  Use it
        # directly rather than ``sub.index[list(idx)]`` which would
        # treat the labels as positional offsets — only correct when
        # the index happens to be ``0..n-1``.  For sliced inputs
        # (notebook windows, partial videos) the labels don't start
        # at 0, so positional indexing crashes or grabs the wrong rows.
        rows = pd.Index(idx)
        if preserve_last_original:
            real_rows = rows[sub.loc[rows, COL_ASS_TYPE].eq(ASS_TYPE_ORIGINAL)]
            # Keep only the last real detection in the block so subsequent
            # interpolation has an anchor.  Step 7b skips this: after
            # YOLO-fill, YOLO_INFERRED data provides continuity and an
            # isolated misdecoded ORIGINAL must be removed entirely.
            if len(real_rows):
                keep = real_rows[-1]
                rows = rows[rows != keep]

        # The frame just before this jump block — guarded against the
        # edge case where the block starts at the very first row of
        # the slice (no prior frame to inspect).
        prev_label = idx[0] - 1
        if prev_label in sub.index and (
            sub.loc[prev_label, COL_ASS_TYPE] == ASS_TYPE_INTERPOLATED
        ):
            to_delete.append(pd.Index([prev_label]))
        to_delete.append(rows)

    if not to_delete:
        return frame_data, pd.Index([])

    del_idx = to_delete[0].append(to_delete[1:]) if len(to_delete) > 1 else to_delete[0]

    # Clear only this tag's data on the affected frames
    frame_data.loc[del_idx, (tag_id, list(delete_cols))] = np.nan
    frame_data.loc[del_idx, (tag_id, COL_ASS_TYPE)] = ASS_TYPE_NONE

    return frame_data, del_idx


def _compute_max_move_px(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    percentile: float = 99.0,
) -> float:
    """99th-percentile frame-to-frame movement across all ORIGINAL detections.

    Informational metric only — not used as a threshold.  Returns ``inf``
    when no consecutive ORIGINAL pairs exist.
    """
    distances: list[float] = []
    for tag_id in id_list:
        x = frame_data[(tag_id, COL_CENTER_X)].to_numpy()
        y = frame_data[(tag_id, COL_CENTER_Y)].to_numpy()
        types = frame_data[(tag_id, COL_ASS_TYPE)].to_numpy()
        frames = frame_data.index.to_numpy()

        both_original = (types[:-1] == ASS_TYPE_ORIGINAL) & (
            types[1:] == ASS_TYPE_ORIGINAL
        )
        consecutive = (frames[1:] - frames[:-1]) == 1
        keep = both_original & consecutive
        if not keep.any():
            continue
        dx = x[1:][keep] - x[:-1][keep]
        dy = y[1:][keep] - y[:-1][keep]
        distances.extend(np.sqrt(dx * dx + dy * dy).tolist())

    if not distances:
        return float("inf")
    return float(np.percentile(distances, percentile))


def _chain_pass(
    x_arr: np.ndarray[Any, np.dtype[np.float64]],
    y_arr: np.ndarray[Any, np.dtype[np.float64]],
    t_arr: np.ndarray[Any, np.dtype[np.int64]],
    frames: np.ndarray[Any, np.dtype[Any]],
    by_frame: dict[Any, tuple[np.ndarray, np.ndarray]],
    dist_max: float,
    max_consecutive_misses: int,
    yolo_fill_limit: int,
    forward: bool,
    per_tag_forbidden: dict[int, set[int]] | None = None,
    candidate_tag_indices: set[int] | None = None,
    claimed_per_frame: dict[int, set[int]] | None = None,
    pass_label: str = "forward",
) -> tuple[int, list[dict[str, Any]]]:
    """Single forward or backward chain pass over the frame range.

    For each tag, walks frames in the requested direction.  Tracks an
    anchor (last known position) per tag plus a consecutive-miss
    counter and a since-last-anchor age.  An ORIGINAL or already-filled
    YOLO_INFERRED cell refreshes the anchor.  On a non-anchor frame
    with an active anchor:

    * If the closest undecoded YOLO box on this frame is within
      ``dist_max`` of the anchor → match; reset misses and age.
    * Else → increment misses; clear anchor after
      ``max_consecutive_misses`` consecutive missed frames.

    The optional ``yolo_fill_limit`` (> 0) clears the anchor when it's
    been more than that many frames since the last refresh, regardless
    of misses.  ``0`` disables the cap.

    Mutates ``x_arr / y_arr / t_arr`` in place.  Returns ``(filled,
    claims)`` where *claims* is a list of dicts ``{frame_idx, frame,
    box_id, tag_idx, pass, distance}``.

    ``per_tag_forbidden`` maps tag_idx → set of box_ids that tag may not
    claim.  ``candidate_tag_indices`` restricts which tags are active
    candidates (others still refresh anchors from existing data but don't
    claim new boxes).  ``claimed_per_frame`` maps frame_label → set of
    box_ids that are already in use at that frame and must not be
    claimed by *any* tag; the dict is mutated in place so a forward
    pass populates it and a subsequent backward pass inherits its
    claims.  Pre-populating it before the forward call also blocks
    boxes that existing YOLO_INFERRED cells already use.
    """
    n_frames, n_tags = x_arr.shape

    anchor_x = np.full(n_tags, np.nan, dtype=float)
    anchor_y = np.full(n_tags, np.nan, dtype=float)
    misses = np.zeros(n_tags, dtype=int)
    age = np.zeros(n_tags, dtype=int)

    step = 1 if forward else -1
    start = 0 if forward else n_frames - 1
    stop = n_frames if forward else -1

    filled = 0
    claims: list[dict[str, Any]] = []
    for i in range(start, stop, step):
        entry = by_frame.get(frames[i])
        if entry is None:
            boxes = None
            box_ids = None
        else:
            boxes, box_ids = entry

        # Refresh anchors from any cell that has *real* evidence at
        # this frame — ORIGINAL detections, or YOLO_INFERRED cells from
        # a previous pass / earlier in this pass.  Linear-INTERPOLATED
        # cells deliberately don't refresh: they're a guess, and we
        # want to overwrite them with YOLO evidence where possible.
        refresh = (t_arr[i] == ASS_TYPE_ORIGINAL) | (t_arr[i] == ASS_TYPE_YOLO_INFERRED)
        if refresh.any():
            anchor_x[refresh] = x_arr[i, refresh]
            anchor_y[refresh] = y_arr[i, refresh]
            misses[refresh] = 0
            age[refresh] = 0

        # Candidates: tags with an active anchor that don't already
        # have ORIGINAL or YOLO_INFERRED evidence on this frame.
        # INTERPOLATED cells *are* candidates — a successful snap
        # upgrades them to YOLO_INFERRED.
        has_anchor = ~np.isnan(anchor_x)
        candidate_idx = np.where(has_anchor & ~refresh)[0]
        if candidate_tag_indices is not None and len(candidate_idx):
            candidate_idx = candidate_idx[
                np.isin(candidate_idx, list(candidate_tag_indices))
            ]
        if len(candidate_idx) == 0:
            # Still age out anchors that aren't being refreshed.
            non_refresh = has_anchor & ~refresh
            age[non_refresh] += 1
            if yolo_fill_limit > 0:
                stale = age > yolo_fill_limit
                anchor_x[stale] = np.nan
                anchor_y[stale] = np.nan
                misses[stale] = 0
                age[stale] = 0
            continue

        # If no YOLO boxes on this frame, every candidate misses.
        if boxes is None or box_ids is None or len(boxes) == 0:
            misses[candidate_idx] += 1
            age[candidate_idx] += 1
            broken = misses >= max_consecutive_misses
            if broken.any():
                anchor_x[broken] = np.nan
                anchor_y[broken] = np.nan
                misses[broken] = 0
                age[broken] = 0
            if yolo_fill_limit > 0:
                stale = age > yolo_fill_limit
                anchor_x[stale] = np.nan
                anchor_y[stale] = np.nan
                misses[stale] = 0
                age[stale] = 0
            continue

        # Build the (candidates × boxes) distance matrix and greedily
        # assign closest pairs within dist_max.  Greedy per-frame
        # matching avoids first-tag-grabs-the-box bias.
        tag_pos = np.column_stack([anchor_x[candidate_idx], anchor_y[candidate_idx]])
        diff = tag_pos[:, None, :] - boxes[None, :, :]
        dists = np.sqrt((diff * diff).sum(axis=-1))
        dists_masked = np.where(dists > dist_max, np.inf, dists)
        if per_tag_forbidden:
            for row_j, tag_j in enumerate(candidate_idx):
                forbidden_j = per_tag_forbidden.get(int(tag_j))
                if forbidden_j:
                    for col_k, bid in enumerate(box_ids):
                        if int(bid) in forbidden_j:
                            dists_masked[row_j, col_k] = np.inf

        # Mask boxes already claimed (by a prior pass at this frame, or
        # by a pre-existing YOLO_INFERRED cell that was registered before
        # this call).  Applies to all candidate tags uniformly.
        frame_label_i = int(frames[i])
        if claimed_per_frame is not None:
            claimed_here = claimed_per_frame.get(frame_label_i)
            if claimed_here:
                for col_k in range(len(box_ids)):
                    if int(box_ids[col_k]) in claimed_here:
                        dists_masked[:, col_k] = np.inf

        snapped_any = np.zeros(len(candidate_idx), dtype=bool)
        while np.isfinite(dists_masked).any():
            flat = int(np.argmin(dists_masked))
            row, col = divmod(flat, dists_masked.shape[1])
            if not np.isfinite(dists_masked[row, col]):
                break
            tag_idx = int(candidate_idx[row])
            bx, by_ = float(boxes[col, 0]), float(boxes[col, 1])
            box_id = int(box_ids[col])
            x_arr[i, tag_idx] = bx
            y_arr[i, tag_idx] = by_
            t_arr[i, tag_idx] = ASS_TYPE_YOLO_INFERRED
            anchor_x[tag_idx] = bx
            anchor_y[tag_idx] = by_
            misses[tag_idx] = 0
            age[tag_idx] = 0
            snapped_any[row] = True
            filled += 1
            claims.append(
                {
                    "frame_idx": int(i),
                    "frame": frame_label_i,
                    "box_id": box_id,
                    "tag_idx": tag_idx,
                    "pass": pass_label,
                    "distance": float(dists[row, col]),
                }
            )
            if claimed_per_frame is not None:
                claimed_per_frame.setdefault(frame_label_i, set()).add(box_id)
            dists_masked[row, :] = np.inf
            dists_masked[:, col] = np.inf

        # Unmatched candidates miss.
        unmatched = candidate_idx[~snapped_any]
        if len(unmatched):
            misses[unmatched] += 1
            age[unmatched] += 1
            broken = misses[unmatched] >= max_consecutive_misses
            if broken.any():
                idx = unmatched[broken]
                anchor_x[idx] = np.nan
                anchor_y[idx] = np.nan
                misses[idx] = 0
                age[idx] = 0
            if yolo_fill_limit > 0:
                stale_mask = age[unmatched] > yolo_fill_limit
                if stale_mask.any():
                    idx = unmatched[stale_mask]
                    anchor_x[idx] = np.nan
                    anchor_y[idx] = np.nan
                    misses[idx] = 0
                    age[idx] = 0

    return filled, claims


def _fill_via_yolo(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    undecoded_df: pd.DataFrame,
    tag_size_px: float,
    tag_size_multiplier: float = DEFAULT_TAG_SIZE_MULTIPLIER,
    yolo_fill_limit: int = DEFAULT_YOLO_FILL_LIMIT,
    max_consecutive_misses: int = DEFAULT_MAX_CONSECUTIVE_MISSES,
) -> tuple[int, list[dict[str, Any]]]:
    """Bridge per-tag gaps using undecoded YOLO box centers.

    Forward-then-backward chain matching with a fixed maximum distance.
    The search radius is ``tag_size_px * tag_size_multiplier`` — constant,
    not age-scaled, so long stretches stay tight against nearby ants.

    For each frame in order, every tag with an active anchor (last known
    position from ORIGINAL or earlier YOLO_INFERRED fill) is paired
    greedily with the closest undecoded YOLO box on that frame within
    the search radius.

    A tag's chain breaks (anchor cleared) after
    ``max_consecutive_misses`` consecutive frames with no matching box.
    ``yolo_fill_limit > 0`` also clears the anchor after that many
    frames without a refresh; ``0`` disables that cap.

    After the forward pass, a backward pass repeats the same matching
    in reverse, anchoring on ORIGINAL detections and on forward fills.
    The backward pass recovers leading-edge gaps (tag's first ORIGINAL
    is mid-video, prior YOLO boxes get filled now) and frames the
    forward chain abandoned too early.

    Mutates *frame_data* in place.  Returns ``(filled, claims)`` where
    *claims* is the merged list of per-match records from both passes
    (see :func:`_chain_pass` for the record schema).  ``box_id`` in the
    records is the integer row position in *undecoded_df*; the loader
    builds an explicit array so the same id is stable across calls.
    """
    if undecoded_df is None or len(id_list) == 0:
        return 0, []
    if COL_CENTER_X not in undecoded_df.columns:
        return 0, []
    if len(undecoded_df) == 0:
        return 0, []

    n_frames = len(frame_data.index)
    n_tags = len(id_list)

    x_arr = np.full((n_frames, n_tags), np.nan, dtype=float)
    y_arr = np.full((n_frames, n_tags), np.nan, dtype=float)
    t_arr = np.full((n_frames, n_tags), ASS_TYPE_NONE, dtype=np.int64)
    for j, tag_id in enumerate(id_list):
        x_arr[:, j] = frame_data[(tag_id, COL_CENTER_X)].to_numpy()
        y_arr[:, j] = frame_data[(tag_id, COL_CENTER_Y)].to_numpy()
        t_arr[:, j] = frame_data[(tag_id, COL_ASS_TYPE)].to_numpy()

    # by_frame[frame_label] = (positions (N, 2), box_ids (N,)).  box_id
    # is the integer position of the row in undecoded_df — stable
    # across calls so the prune step can use it as a per-tag key.
    pos_arr = np.column_stack(
        [
            undecoded_df[COL_CENTER_X].to_numpy(),
            undecoded_df[COL_CENTER_Y].to_numpy(),
        ]
    )
    frame_index = undecoded_df.index.to_numpy()
    pos_by_frame: dict[Any, list[int]] = {}
    for pos, fval in enumerate(frame_index):
        pos_by_frame.setdefault(fval, []).append(pos)
    by_frame: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
    for fval, positions_list in pos_by_frame.items():
        ids = np.asarray(positions_list, dtype=np.int64)
        by_frame[fval] = (pos_arr[ids], ids)

    frames = frame_data.index.to_numpy()
    dist_max = tag_size_px * tag_size_multiplier

    # Deliberately do NOT share a claimed_per_frame between forward and
    # backward here: cross-pass collisions are the *signal*
    # ``_prune_ambiguous_tracklets`` (step 6b) uses to detect drift
    # (e.g. tag A walking over tag B and the chains swapping IDs).
    # Removing them here breaks the detection.  The re-chain (step 6c)
    # is where we DO share the claim set, so it doesn't re-introduce
    # duplicates after the prune.
    filled_fwd, claims_fwd = _chain_pass(
        x_arr,
        y_arr,
        t_arr,
        frames,
        by_frame,
        dist_max=dist_max,
        max_consecutive_misses=max_consecutive_misses,
        yolo_fill_limit=yolo_fill_limit,
        forward=True,
        pass_label="forward",
    )
    filled_bwd, claims_bwd = _chain_pass(
        x_arr,
        y_arr,
        t_arr,
        frames,
        by_frame,
        dist_max=dist_max,
        max_consecutive_misses=max_consecutive_misses,
        yolo_fill_limit=yolo_fill_limit,
        forward=False,
        pass_label="backward",
    )
    filled = filled_fwd + filled_bwd
    claims = claims_fwd + claims_bwd

    if filled == 0:
        return 0, []

    for j, tag_id in enumerate(id_list):
        if not (t_arr[:, j] == ASS_TYPE_YOLO_INFERRED).any():
            continue
        frame_data[(tag_id, COL_CENTER_X)] = x_arr[:, j]
        frame_data[(tag_id, COL_CENTER_Y)] = y_arr[:, j]
        frame_data[(tag_id, COL_ASS_TYPE)] = t_arr[:, j]

    return filled, claims


# ---------------------------------------------------------------------------
# Collision resolution helpers for the YOLO-fill pipeline
# ---------------------------------------------------------------------------


def _extract_tag_arrays(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.int64]],
]:
    """Pull per-tag center_x / center_y / ass_type out of *frame_data* into
    contiguous numpy arrays of shape ``(n_frames, n_tags)``.  Used by the
    re-chain pass so it can iterate without touching pandas."""
    n_frames = len(frame_data.index)
    n_tags = len(id_list)
    x_arr = np.full((n_frames, n_tags), np.nan, dtype=float)
    y_arr = np.full((n_frames, n_tags), np.nan, dtype=float)
    t_arr = np.full((n_frames, n_tags), ASS_TYPE_NONE, dtype=np.int64)
    for j, tag_id in enumerate(id_list):
        x_arr[:, j] = frame_data[(tag_id, COL_CENTER_X)].to_numpy()
        y_arr[:, j] = frame_data[(tag_id, COL_CENTER_Y)].to_numpy()
        t_arr[:, j] = frame_data[(tag_id, COL_ASS_TYPE)].to_numpy()
    return x_arr, y_arr, t_arr


def _writeback_tag_arrays(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    x_arr: np.ndarray[Any, np.dtype[np.float64]],
    y_arr: np.ndarray[Any, np.dtype[np.float64]],
    t_arr: np.ndarray[Any, np.dtype[np.int64]],
) -> None:
    """Bulk-write per-tag x/y/ass_type arrays back into *frame_data*."""
    for j, tag_id in enumerate(id_list):
        frame_data[(tag_id, COL_CENTER_X)] = x_arr[:, j]
        frame_data[(tag_id, COL_CENTER_Y)] = y_arr[:, j]
        frame_data[(tag_id, COL_ASS_TYPE)] = t_arr[:, j]


def _build_box_lookup(
    undecoded_df: pd.DataFrame,
) -> dict[Any, tuple[np.ndarray, np.ndarray]]:
    """``{frame_label: (positions (N, 2), box_ids (N,))}`` for fast lookup.

    ``box_id`` is the row's integer position in *undecoded_df* — stable
    across calls so the prune step can use it as a per-tag key.
    """
    pos_arr = np.column_stack(
        [
            undecoded_df[COL_CENTER_X].to_numpy(),
            undecoded_df[COL_CENTER_Y].to_numpy(),
        ]
    )
    frame_index = undecoded_df.index.to_numpy()
    pos_by_frame: dict[Any, list[int]] = {}
    for pos, fval in enumerate(frame_index):
        pos_by_frame.setdefault(fval, []).append(pos)
    out: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
    for fval, positions_list in pos_by_frame.items():
        ids = np.asarray(positions_list, dtype=np.int64)
        out[fval] = (pos_arr[ids], ids)
    return out


def _run_chain_pair(
    x_arr: np.ndarray[Any, np.dtype[np.float64]],
    y_arr: np.ndarray[Any, np.dtype[np.float64]],
    t_arr: np.ndarray[Any, np.dtype[np.int64]],
    frames: np.ndarray[Any, np.dtype[Any]],
    by_frame: dict[Any, tuple[np.ndarray, np.ndarray]],
    dist_max: float,
    max_consecutive_misses: int,
    yolo_fill_limit: int,
    per_tag_forbidden: dict[int, set[int]] | None = None,
    candidate_tag_indices: set[int] | None = None,
    claimed_per_frame: dict[int, set[int]] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Forward then backward :func:`_chain_pass`, on pre-extracted arrays.

    ``claimed_per_frame`` is shared (mutated in place) by the two passes
    so backward can't grab a box forward already used.  If None, a fresh
    empty dict is created and shared between the two calls; pass a
    pre-populated dict from the caller to also forbid boxes used by
    existing YOLO_INFERRED cells (so the re-chain doesn't snap onto a
    cell another tag already occupies).
    """
    if claimed_per_frame is None:
        claimed_per_frame = {}
    f_filled, f_claims = _chain_pass(
        x_arr,
        y_arr,
        t_arr,
        frames,
        by_frame,
        dist_max=dist_max,
        max_consecutive_misses=max_consecutive_misses,
        yolo_fill_limit=yolo_fill_limit,
        forward=True,
        per_tag_forbidden=per_tag_forbidden,
        candidate_tag_indices=candidate_tag_indices,
        claimed_per_frame=claimed_per_frame,
        pass_label="forward",
    )
    b_filled, b_claims = _chain_pass(
        x_arr,
        y_arr,
        t_arr,
        frames,
        by_frame,
        dist_max=dist_max,
        max_consecutive_misses=max_consecutive_misses,
        yolo_fill_limit=yolo_fill_limit,
        forward=False,
        per_tag_forbidden=per_tag_forbidden,
        candidate_tag_indices=candidate_tag_indices,
        claimed_per_frame=claimed_per_frame,
        pass_label="backward",
    )
    return f_filled + b_filled, f_claims + b_claims


def _prune_ambiguous_tracklets(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    claims: list[dict[str, Any]],
) -> tuple[dict[int, set[int]], int, set[int]]:
    """Prune tracklets bounded by ambiguity events.

    An *ambiguity* is a ``(frame, box_id)`` claimed by two or more different
    tags in the merged forward+backward claims list — almost always a
    cross-pass collision where the forward chain of one tag and the backward
    chain of another both matched to the same undecoded YOLO box, producing
    identical centroids on that frame.  For each tag involved, every
    non-ORIGINAL cell between the surrounding ORIGINALs is cleared and the
    ambiguous ``box_id`` is added to that tag's forbidden set so the
    subsequent re-chain pass doesn't re-create the same fill.

    Bounding by ORIGINALs (instead of a threshold around the ambiguity
    frame) lets the re-chain rebuild the whole tracklet from scratch with
    the bad box excluded — the *good* half of the tracklet re-matches its
    correct boxes, the *bad* half is forbidden the only entry point onto
    the wrong path.

    Returns
    -------
    per_tag_forbidden : dict[int, set[int]]
        tag_idx → set of forbidden box_ids.
    pruned_count : int
        Number of non-ORIGINAL cells cleared.
    affected_tag_indices : set[int]
        Tags whose tracklets were pruned (used by ``rechain_affected_only``).
    """
    # Group claims by (frame, box_id) → set of tag_idxs.
    by_box: dict[tuple[int, int], set[int]] = {}
    for c in claims:
        key = (int(c["frame"]), int(c["box_id"]))
        by_box.setdefault(key, set()).add(int(c["tag_idx"]))

    # Per-tag list of (frame, box_id) ambiguity events.
    per_tag_events: dict[int, list[tuple[int, int]]] = {}
    for (frame, box_id), tag_idxs in by_box.items():
        if len(tag_idxs) < 2:
            continue
        for tag_idx in tag_idxs:
            per_tag_events.setdefault(tag_idx, []).append((frame, box_id))

    if not per_tag_events:
        return {}, 0, set()

    frames_arr = frame_data.index.to_numpy()
    frame_to_pos = {int(f): i for i, f in enumerate(frames_arr)}

    per_tag_forbidden: dict[int, set[int]] = {}
    pruned_count = 0
    affected: set[int] = set()

    for tag_idx, events in per_tag_events.items():
        tag_id = id_list[tag_idx]
        ass = frame_data[(tag_id, COL_ASS_TYPE)].to_numpy()
        is_orig = ass == ASS_TYPE_ORIGINAL

        clear_positions: set[int] = set()
        forbidden_boxes: set[int] = set()

        for frame, box_id in events:
            pos = frame_to_pos.get(int(frame))
            if pos is None:
                continue
            forbidden_boxes.add(int(box_id))

            # Previous ORIGINAL position (or -1 if none).
            orig_before = np.where(is_orig[:pos])[0]
            r_prev = int(orig_before[-1]) if len(orig_before) else -1

            # Next ORIGINAL position (or len(ass) if none).
            orig_after = np.where(is_orig[pos + 1 :])[0]
            r_next = int(orig_after[0]) + pos + 1 if len(orig_after) else len(ass)

            # Clear all non-ORIGINAL positions in (r_prev, r_next).
            for k in range(r_prev + 1, r_next):
                if not is_orig[k]:
                    clear_positions.add(k)

        if not clear_positions:
            continue

        labels = [int(frames_arr[k]) for k in clear_positions]
        frame_data.loc[labels, (tag_id, COL_CENTER_X)] = np.nan
        frame_data.loc[labels, (tag_id, COL_CENTER_Y)] = np.nan
        if (tag_id, COL_DISTANCE) in frame_data.columns:
            frame_data.loc[labels, (tag_id, COL_DISTANCE)] = np.nan
        frame_data.loc[labels, (tag_id, COL_ASS_TYPE)] = ASS_TYPE_NONE

        pruned_count += len(clear_positions)
        per_tag_forbidden[tag_idx] = forbidden_boxes
        affected.add(tag_idx)

    return per_tag_forbidden, pruned_count, affected


# ---------------------------------------------------------------------------
# Classifier verification of YOLO-filled runs
# ---------------------------------------------------------------------------


def _segment_by_identity(
    rows: np.ndarray[Any, np.dtype[np.int64]],
    legible: np.ndarray[Any, np.dtype[np.bool_]],
    clf_logits: np.ndarray[Any, np.dtype[np.float32]],
    codebook: np.ndarray[Any, np.dtype[np.bool_]],
    window: int,
    max_hamming: int,
) -> list[tuple[int, int, int]]:
    """Split one filled run into stretches that read as the same tag.

    A single pooled fingerprint per run cannot express the thing that
    actually goes wrong: a chain that is the right ant for 300 frames and
    the wrong one for 250.  Pooling the whole run blends the two into a
    fingerprint matching neither, which reads as "unidentifiable" and
    condemns the correct half along with the rest.

    So the median slides.  Each window of *window* consecutive legible
    frames votes for the codeword its pooled bits name, and only when that
    codeword is within *max_hamming* -- a window spanning the moment the
    chain jumped holds two tags' bits at once and should abstain, which
    falling outside the radius makes it do.  Every legible frame then takes
    the majority vote of the windows covering it.

    Returns ``(first, last, tag_id)`` in positions within *rows*, over
    legible frames only; the caller places the cut inside the illegible
    stretches between them.
    """
    idx = np.flatnonzero(legible)
    if idx.size == 0:
        return []
    nbits = codebook.shape[1]
    w = max(1, min(window, idx.size))
    votes: list[dict[int, int]] = [{} for _ in range(idx.size)]
    for s in range(idx.size - w + 1):
        sel = rows[idx[s : s + w]]
        fp = np.median(clf_logits[sel, :nbits], axis=0) > 0.0
        d = (fp[None, :] != codebook).sum(1)
        best = int(np.argmin(d))
        if int(d[best]) > max_hamming:
            continue
        for k in range(s, s + w):
            votes[k][best] = votes[k].get(best, 0) + 1

    per_frame: list[int] = []
    for v in votes:
        per_frame.append(max(v.items(), key=lambda kv: kv[1])[0] if v else -1)

    segs: list[tuple[int, int, int]] = []
    start = 0
    for k in range(1, len(per_frame) + 1):
        if k == len(per_frame) or per_frame[k] != per_frame[start]:
            if per_frame[start] >= 0:
                segs.append((int(idx[start]), int(idx[k - 1]), per_frame[start]))
            start = k
    return segs


def _cut_between(
    x: np.ndarray[Any, np.dtype[np.float64]],
    y: np.ndarray[Any, np.dtype[np.float64]],
    lo: int,
    hi: int,
    max_move_px: float,
) -> int:
    """Where, between two differently-identified stretches, the chain jumped.

    The bits are silent across an illegible stretch -- that is what makes it
    illegible -- but the track is not.  A chain that steps from one animal to
    another leaves a single frame-to-frame displacement far larger than an
    ant walking, so the switch is read off the trajectory rather than split
    down the middle.  Measured on a real swap: 35.5 px against a median step
    of 1.1 px, one frame after the last legible read of the wrong tag.

    Returns the first position belonging to the later stretch.  With no step
    standing out, it returns *lo* + 1, which keeps the cut tight against the
    evidence instead of guessing inside the dark.
    """
    if hi <= lo + 1:
        return hi
    step = np.hypot(np.diff(x[lo : hi + 1]), np.diff(y[lo : hi + 1]))
    if step.size == 0 or not np.isfinite(step).any():
        return lo + 1
    k = int(np.nanargmax(step))
    floor = max(3.0 * float(np.nanmedian(step)), float(max_move_px))
    if not np.isfinite(step[k]) or step[k] < floor:
        return lo + 1
    return lo + 1 + k


def _maybe_save_snapshot(
    frame_data: pd.DataFrame,
    snapshot_dir: str | None,
    label: str,
) -> None:
    """Pickle ``frame_data`` to ``<snapshot_dir>/<label>.pkl`` when set.

    Used for end-to-end debugging — load the snapshot in a notebook to
    inspect the per-step state of cleaning without re-running the whole
    pipeline.  ``pd.to_pickle`` serializes the current state, so the
    snapshot is not affected by subsequent in-place mutations.
    """
    if snapshot_dir is None:
        return
    import os

    os.makedirs(snapshot_dir, exist_ok=True)
    frame_data.to_pickle(os.path.join(snapshot_dir, f"{label}.pkl"))


def _recover_long_gaps(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
    undecoded_df: pd.DataFrame,
    tag_size_px: float,
    tag_size_multiplier: float,
    min_gap_frames: int,
) -> int:
    """Experimental: fill long NaN gaps from YOLO boxes near the anchors.

    For each tag, find contiguous NaN runs longer than *min_gap_frames*
    that are bounded by known frames on both sides.  Within each gap,
    run two **chained, velocity-aware** walks that meet in the middle:

    * **Forward** from the leading anchor (last known position before
      the gap).  At each gap frame, look at every undecoded YOLO box
      within ``tag_size_px * tag_size_multiplier`` of the *current*
      forward anchor — the cutoff — and among those, pick the one
      closest to the *predicted* position ``anchor + velocity``.  The
      anchor advances to that box, the per-frame velocity updates.
    * **Backward** from the trailing anchor, same logic in reverse.
      Backward skips frames the forward pass already filled (and
      re-anchors onto them so the two halves meet smoothly).

    Chained anchors let the recovery follow a moving ant across the
    gap; the velocity-prediction tiebreak picks the *trajectory-
    consistent* box when multiple candidates are within dist_max — for
    instance when a spurious YOLO detection appears near the real ant
    on a single frame.

    Tracks **box IDs** (not positions) to avoid re-claiming a YOLO box
    already used by another tag in steps 6a/6c/6e.  Boxes claimed by
    the forward walk are added to ``claimed`` so the backward walk
    can't grab the same box for the same tag.

    Returns the number of cells filled.
    """
    if undecoded_df is None or len(undecoded_df) == 0:
        return 0
    if COL_CENTER_X not in undecoded_df.columns:
        return 0

    dist_max = tag_size_px * tag_size_multiplier
    by_frame = _build_box_lookup(undecoded_df)
    frames_arr = frame_data.index.to_numpy()
    n_frames = len(frames_arr)

    # Per-frame set of already-claimed box_ids.
    claimed: dict[int, set[int]] = {}
    for tag_id in id_list:
        ass = frame_data[(tag_id, COL_ASS_TYPE)].to_numpy()
        x = frame_data[(tag_id, COL_CENTER_X)].to_numpy()
        y = frame_data[(tag_id, COL_CENTER_Y)].to_numpy()
        for i in range(n_frames):
            if ass[i] != ASS_TYPE_YOLO_INFERRED:
                continue
            f = int(frames_arr[i])
            entry = by_frame.get(f)
            if entry is None:
                continue
            boxes, box_ids = entry
            match = np.where((boxes[:, 0] == x[i]) & (boxes[:, 1] == y[i]))[0]
            for m in match:
                claimed.setdefault(f, set()).add(int(box_ids[m]))

    filled_count = 0
    for tag_id in id_list:
        x = frame_data[(tag_id, COL_CENTER_X)].to_numpy()
        y = frame_data[(tag_id, COL_CENTER_Y)].to_numpy()
        known = ~np.isnan(x)

        i = 0
        while i < n_frames:
            if known[i]:
                i += 1
                continue
            gs = i
            while i < n_frames and not known[i]:
                i += 1
            ge = i - 1
            # Need known frames on both sides; leading / trailing open
            # gaps have nothing to anchor against.
            if gs == 0 or ge == n_frames - 1:
                continue
            if (ge - gs + 1) <= min_gap_frames:
                continue

            # Track which gap frames have been filled so the backward
            # walk doesn't overwrite the forward walk's results.
            filled_in_gap: set[int] = set()

            def _snap_at(
                k: int,
                anchor_x: float,
                anchor_y: float,
                pred_x: float,
                pred_y: float,
            ) -> tuple[float, float] | None:
                """Match tag at position k to the closest YOLO box.
                Cutoff: distance from anchor must be ≤ dist_max.
                Selection: among candidates that pass the cutoff and
                aren't claimed, pick the one closest to (pred_x, pred_y).
                Returns the new (anchor_x, anchor_y) on success, None on miss."""
                f = int(frames_arr[k])
                entry = by_frame.get(f)
                if entry is None:
                    return None
                boxes, box_ids = entry
                if len(boxes) == 0:
                    return None
                d_anchor = np.sqrt(
                    (boxes[:, 0] - anchor_x) ** 2 + (boxes[:, 1] - anchor_y) ** 2
                )
                valid = d_anchor <= dist_max
                claimed_ids = claimed.get(f, set())
                for b in range(len(boxes)):
                    if int(box_ids[b]) in claimed_ids:
                        valid[b] = False
                n_valid = int(valid.sum())
                if n_valid == 0:
                    return None
                if n_valid == 1:
                    # Unambiguous — skip the velocity-prediction work.
                    b_min = int(np.argmax(valid))
                else:
                    # 2+ candidates: tiebreak by closeness to predicted
                    # position to follow the trajectory rather than just
                    # grab the nearest box (which may be a spurious
                    # detection adjacent to the real one).
                    d_pred = np.sqrt(
                        (boxes[:, 0] - pred_x) ** 2 + (boxes[:, 1] - pred_y) ** 2
                    )
                    d_pred_masked = np.where(valid, d_pred, np.inf)
                    b_min = int(np.argmin(d_pred_masked))
                bx_v, by_v = float(boxes[b_min, 0]), float(boxes[b_min, 1])
                frame_data.loc[f, (tag_id, COL_CENTER_X)] = bx_v
                frame_data.loc[f, (tag_id, COL_CENTER_Y)] = by_v
                frame_data.loc[f, (tag_id, COL_ASS_TYPE)] = ASS_TYPE_YOLO_INFERRED
                claimed.setdefault(f, set()).add(int(box_ids[b_min]))
                filled_in_gap.add(k)
                return bx_v, by_v

            # Forward walk.  Seed velocity from the two frames preceding
            # the gap; falls back to zero (predict = anchor) when those
            # aren't available.
            anchor_x = float(x[gs - 1])
            anchor_y = float(y[gs - 1])
            if gs >= 2 and not np.isnan(x[gs - 2]):
                vx = anchor_x - float(x[gs - 2])
                vy = anchor_y - float(y[gs - 2])
            else:
                vx, vy = 0.0, 0.0
            for k in range(gs, ge + 1):
                result = _snap_at(k, anchor_x, anchor_y, anchor_x + vx, anchor_y + vy)
                if result is not None:
                    new_x, new_y = result
                    vx = new_x - anchor_x
                    vy = new_y - anchor_y
                    anchor_x, anchor_y = new_x, new_y
                    filled_count += 1

            # Backward walk.  Velocity in this direction points
            # "backward in time" so we subtract the *next* frame's
            # position from the current anchor.
            anchor_x = float(x[ge + 1])
            anchor_y = float(y[ge + 1])
            if ge + 2 < n_frames and not np.isnan(x[ge + 2]):
                vx = anchor_x - float(x[ge + 2])
                vy = anchor_y - float(y[ge + 2])
            else:
                vx, vy = 0.0, 0.0
            for k in range(ge, gs - 1, -1):
                if k in filled_in_gap:
                    f = int(frames_arr[k])
                    new_x = float(frame_data.at[f, (tag_id, COL_CENTER_X)])
                    new_y = float(frame_data.at[f, (tag_id, COL_CENTER_Y)])
                    vx = anchor_x - new_x
                    vy = anchor_y - new_y
                    anchor_x, anchor_y = new_x, new_y
                    continue
                result = _snap_at(k, anchor_x, anchor_y, anchor_x + vx, anchor_y + vy)
                if result is not None:
                    new_x, new_y = result
                    vx = anchor_x - new_x
                    vy = anchor_y - new_y
                    anchor_x, anchor_y = new_x, new_y
                    filled_count += 1

    return filled_count


def _compute_distances(
    frame_data: pd.DataFrame,
    id_list: np.ndarray[Any, np.dtype[Any]],
) -> pd.DataFrame:
    """Compute frame-to-frame Euclidean distances for every tag.

    Parameters
    ----------
    frame_data : pd.DataFrame
        Tracking DataFrame.
    id_list : ndarray
        Array of unique tag IDs.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``(tag_id, "distance")`` columns appended.
    """
    x_vals = frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].to_numpy()
    y_vals = frame_data.xs(COL_CENTER_Y, axis=1, level=1)[id_list].to_numpy()

    dx = np.diff(x_vals, axis=0)
    dy = np.diff(y_vals, axis=0)
    distances = np.sqrt(dx * dx + dy * dy)

    out = np.full((x_vals.shape[0], x_vals.shape[1]), np.nan, dtype=float)
    out[1:, :] = distances

    dist_cols = pd.MultiIndex.from_product(
        [id_list, [COL_DISTANCE]],
        names=frame_data.columns.names,
    )
    dist_df = pd.DataFrame(out, index=frame_data.index, columns=dist_cols)
    return frame_data.join(dist_df)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_pixel_scale(
    frame_data: pd.DataFrame,
    tag_size_mm: float = DEFAULT_TAG_SIZE_MM,
    sample_size: int = DEFAULT_SCALE_SAMPLE_SIZE,
) -> tuple[float, float, int]:
    """Estimate the pixel-to-millimetre scale from decoded tag corners.

    AprilTags have a known physical side length (``tag_size_mm``).  By
    measuring the side length of decoded tags in pixels we can recover
    the imaging scale of the recording.  The four corners of each
    decoded tag are stored as ``(lb, rb, rt, lt)`` coordinates in the
    :data:`~yoto.constants.CORNER_COLS` columns; we measure all four sides
    and take the median over a stratified sample.

    The sample is stratified across both axes so the estimate is robust
    to (a) per-ID bias (a single tag with consistently misdecoded
    corners) and (b) temporal drift (focus or camera height changing
    mid-recording).  For each tag we pick at most
    ``ceil(sample_size / n_tags)`` rows with non-NaN corners, evenly
    spaced through that tag's valid frames via ``np.linspace`` integer
    indices — no RNG needed and the time coverage is uniform.

    Parameters
    ----------
    frame_data : pd.DataFrame
        Raw or partially-cleaned detection DataFrame carrying corner
        coordinates for each tag, in either storage format.
    tag_size_mm : float
        Physical side length of one AprilTag border, in millimetres.
    sample_size : int
        Approximate total number of corner rows to sample across all
        tags.  ``0`` or negative means use every available row.

    Returns
    -------
    tuple[float, float, int]
        ``(median_side_px, mm_per_px, n_samples)``.  Returns
        ``(nan, nan, 0)`` if no usable corners are present.
    """
    frame_data = _ensure_wide(frame_data)
    id_list = corner_tag_ids(frame_data)
    if not id_list:
        return float("nan"), float("nan"), 0

    per_tag = (
        max(1, int(np.ceil(sample_size / len(id_list)))) if sample_size > 0 else -1
    )

    sides: list[float] = []
    n_samples = 0
    for tag_id in id_list:
        quads = load_corners(frame_data, tag_id).astype(float)
        valid_idx = np.flatnonzero(np.isfinite(quads).all(axis=(1, 2)))
        if len(valid_idx) == 0:
            continue
        if per_tag > 0 and len(valid_idx) > per_tag:
            pick = np.linspace(0, len(valid_idx) - 1, per_tag).astype(int)
            valid_idx = valid_idx[pick]
        # 4 side lengths per tag: lb→rb, rb→rt, rt→lt, lt→lb
        picked = quads[valid_idx]
        diffs = np.diff(picked[:, [0, 1, 2, 3, 0], :], axis=1)
        sides.extend(np.sqrt((diffs * diffs).sum(axis=2)).ravel().tolist())
        n_samples += len(valid_idx)

    if not sides:
        return float("nan"), float("nan"), 0

    median_side_px = float(np.median(sides))
    mm_per_px = tag_size_mm / median_side_px if median_side_px > 0 else float("nan")
    return median_side_px, mm_per_px, n_samples


def _usable_margins(
    undecoded_df: pd.DataFrame | None,
    clf_logits: np.ndarray[Any, np.dtype[np.float32]] | None,
    clf_codebook: np.ndarray[Any, np.dtype[np.float32]] | None,
) -> np.ndarray[Any, np.dtype[np.float32]] | None:
    """The per-box bit margins, when the classifier inputs can be trusted.

    The registry (and the read-based admission at step 1) needs logits, a
    codebook, and the margin column that tells a legible box from an
    illegible one.  Any of them missing or malformed returns None, and the
    legacy path runs instead, unchanged.
    """
    if undecoded_df is None or clf_logits is None or clf_codebook is None:
        return None
    nbits = int(np.asarray(clf_codebook).shape[1])
    lg_shape = np.asarray(clf_logits).shape
    if COL_CLF_BIT_MARGIN not in undecoded_df.columns:
        logger.error(
            "the YOLO sidecar carries no %s column, so legible frames "
            "cannot be told from illegible ones -- skipping "
            "classifier verification",
            COL_CLF_BIT_MARGIN,
        )
        return None
    if len(lg_shape) != 2 or lg_shape != (len(undecoded_df), nbits + 1):
        logger.error(
            "classifier logits have shape %s; expected (%d, %d) to match "
            "the undecoded boxes and the %d-bit codebook -- skipping "
            "classifier verification",
            lg_shape,
            len(undecoded_df),
            nbits + 1,
            nbits,
        )
        return None
    margins = undecoded_df[COL_CLF_BIT_MARGIN].to_numpy(np.float32)
    return margins if margins.any() else None


def _admit_by_reads(
    counts_by_id: dict[int, int],
    min_detections: int,
    undecoded_df: pd.DataFrame,
    clf_logits: Any,
    clf_codebook: Any,
    margins: np.ndarray[Any, np.dtype[np.float32]],
    *,
    n_frames: int,
    nb_tags: int | None,
    min_margin: float,
    max_hamming: int,
    v_max: float,
) -> list[dict[str, Any]]:
    """Ids below the decode floor that the classifier reads as one animal.

    Ranked by reads.  With *nb_tags*, no more than the shortfall is admitted:
    the count of animals is known, and an extra id would be a fabrication.
    """
    from yoto.fill_tracklets import read_support

    below = sorted(t for t, n in counts_by_id.items() if 1 <= n < min_detections)
    if not below:
        return []
    support = read_support(
        undecoded_df,
        clf_logits,
        clf_codebook,
        margins,
        below,
        min_margin=min_margin,
        max_hamming=max_hamming,
        v_max=v_max if np.isfinite(v_max) else float("inf"),
    )
    need = max(1, int(np.ceil(DEFAULT_CLF_ADMIT_READ_FRAC * n_frames)))
    good = [
        {"tag_id": t, "decodes": counts_by_id[t], **s}
        for t, s in support.items()
        if s["reads"] >= need
        and s["double_frac"] <= DEFAULT_CLF_ADMIT_MAX_DOUBLE_FRAC
        and s["speed_viol_frac"] <= DEFAULT_CLF_ADMIT_MAX_SPEED_VIOL_FRAC
    ]
    good.sort(key=lambda a: -a["reads"])
    if nb_tags:
        above = sum(n >= min_detections for n in counts_by_id.values())
        good = good[: max(0, int(nb_tags) - above)]
    for a in good:
        a["reads"] = int(a["reads"])
        a["double_frac"] = round(float(a["double_frac"]), 4)
        a["speed_viol_frac"] = round(float(a["speed_viol_frac"]), 4)
        logger.info(
            "admitting tag %d below the %d-decode floor: %d decodes, %d legible "
            "classifier reads (%.1f%% double, %.1f%% too fast)",
            a["tag_id"],
            min_detections,
            a["decodes"],
            a["reads"],
            100 * a["double_frac"],
            100 * a["speed_viol_frac"],
        )
    return good


def clean_tracking_data(
    frame_data: pd.DataFrame,
    min_detections: int | None = None,
    min_detection_frac: float = MIN_DETECTION_FRAC,
    nb_tags: int | None = None,
    interpolation_limit: int = DEFAULT_INTERPOLATION_LIMIT,
    max_jump_distance: float = DEFAULT_MAX_JUMP_DISTANCE,
    undecoded_df: pd.DataFrame | None = None,
    yolo_fill_limit: int = DEFAULT_YOLO_FILL_LIMIT,
    tag_size_multiplier: float = DEFAULT_TAG_SIZE_MULTIPLIER,
    max_consecutive_misses: int = DEFAULT_MAX_CONSECUTIVE_MISSES,
    rechain_affected_only: bool = DEFAULT_RECHAIN_AFFECTED_ONLY,
    recover_long_gaps: bool = DEFAULT_RECOVER_LONG_GAPS,
    min_gap_recovery_frames: int = DEFAULT_MIN_GAP_RECOVERY_FRAMES,
    final_jump_pass: bool = DEFAULT_FINAL_JUMP_PASS,
    tag_size_mm: float = DEFAULT_TAG_SIZE_MM,
    clf_logits: np.ndarray[Any, np.dtype[Any]] | None = None,
    clf_codebook: np.ndarray[Any, np.dtype[Any]] | None = None,
    clf_verify_min_run: int = DEFAULT_CLF_VERIFY_MIN_RUN,
    clf_verify_max_hamming: int = DEFAULT_CLF_VERIFY_MAX_HAMMING,
    clf_verify_min_support: int = DEFAULT_CLF_VERIFY_MIN_SUPPORT,
    clf_min_margin: float = DEFAULT_CLF_MIN_MARGIN,
    clf_verify_window: int = DEFAULT_CLF_VERIFY_WINDOW,
    clf_max_rounds: int = DEFAULT_CLF_MAX_ROUNDS,
    clf_seed_min_reads: int = DEFAULT_CLF_SEED_MIN_READS,
    clf_admit_ids: bool = DEFAULT_CLF_ADMIT_IDS,
    clf_find_unreadable: bool = DEFAULT_CLF_FIND_UNREADABLE,
    same_animal_frac: float = DEFAULT_SAME_ANIMAL_FRAC,
    max_speed_frac: float = DEFAULT_MAX_SPEED_FRAC,
    debug_snapshot_dir: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray[Any, np.dtype[Any]], CleaningMetrics]:
    """Clean, interpolate, and validate raw AprilTag tracking data.

    Processing steps
    ----------------
    1. Remove tag IDs seen in fewer than *min_detection_frac* of the
       recording's frames (or fewer than *min_detections* frames, when
       that absolute override is given).
    2. Stamp ``ass_type`` provenance codes (ORIGINAL / NONE).
    3. Fill short gaps via linear interpolation.
    4. Compute frame-to-frame distances.
    5. Delete unrealistic jumps (distance > *max_jump_distance*), then
       drop step 3's interpolation: it serves the jump check only, and
       every later step works on real positions.
    6. *(Optional, when undecoded_df provided)*:
       a. YOLO-fill — forward+backward chain matching to undecoded boxes.
          Search radius: ``tag_size_px * tag_size_multiplier`` where
          ``tag_size_px`` is the median tag side length in pixels.
       b. Detect *ambiguity* events (same ``(frame, box_id)`` claimed by
          two or more different tags — typically forward+backward
          cross-pass collisions where both chains matched the same
          shared YOLO box).  For each tag involved, clear every
          non-ORIGINAL cell between the surrounding ORIGINALs and add
          the ambiguous box to that tag's forbidden set.
       c. Re-chain on the pruned state with per-tag forbidden sets;
          *rechain_affected_only* restricts candidates to tags that
          had cells pruned in step b.
       With *clf_logits*, *clf_codebook* and a ``clf_bit_margin`` column
       on *undecoded_df* all present, a-c are replaced by the tracklet
       registry (:mod:`yoto.fill_tracklets`): each chain life becomes a
       numbered tracklet, is read by the classifier, cut where identity or
       trajectory breaks, and placed under one-box / one-animal / speed
       rules before anything is written.  Without them, a-c run unchanged.
       e. Recompute distances.
       f. Final jump deletion (safety net for residual mistakes).
    7. *(Optional, experimental — gated by* ``recover_long_gaps`` *)*:
       For each tag with a NaN gap longer than *min_gap_recovery_frames*,
       match each gap frame to the closest unclaimed undecoded YOLO box
       within ``tag_size_px * tag_size_multiplier`` of the gap's leading
       OR trailing anchor (fixed anchors — no drift).  Targets ants
       whose AprilTag was temporarily un-decodable but YOLO still saw
       the ant.  Operates on raw NaN gaps before interpolation.
    8. *(Optional, experimental — gated by* ``final_jump_pass`` *)*:
       One more ``_delete_jump_blocks`` round on YOLO-only data before
       interpolation, for A/B comparison.
    9. Final re-interpolation of remaining short gaps and distance
       recompute.  Always runs last so all gaps created by steps 7–8
       are bridged and the output distances are fresh.  On the registry
       path, interpolated cells that break the speed or same-animal rule
       are then removed.

    Parameters
    ----------
    frame_data : pd.DataFrame
        Raw tracking DataFrame produced by the detection pipeline.
    min_detections : int | None
        Absolute override: minimum non-NaN detections to keep a tag ID.
        ``None`` (default) derives it from *min_detection_frac*.
    min_detection_frac : float
        Share of the recording a tag must be seen in to be kept.  Scales
        the threshold with the recording's length so the same colony
        filmed for ten minutes and for two hours loses the same tags.
    nb_tags : int | None
        How many tags the recording actually contains.  Reporting only --
        it changes no filtering -- but it turns the kept-ID count and the
        per-frame occupancy into fractions of a known total, and makes the
        shortfall an explicit number instead of a silent one.
    interpolation_limit : int
        Maximum gap length (frames) for linear interpolation.
    max_jump_distance : float
        Pixel-distance threshold for jump detection.
    undecoded_df : pd.DataFrame | None
        Undecoded YOLO box sidecar.  Columns must include ``center_x``
        and ``center_y``; index is frame number.
    yolo_fill_limit : int
        Hard cap on chain length without anchor refresh.  ``0`` disables.
    tag_size_multiplier : float
        Multiplier applied to the median tag side length (px) to obtain the
        maximum distance a YOLO box can be from a tag's anchor to be accepted.
        Constant — does not scale with gap age.
    max_consecutive_misses : int
        Chain breaks after this many consecutive missed frames.
    rechain_affected_only : bool
        When True, restrict re-chain candidates (step 6c) to tags that
        had cells pruned in step 6b.  Default False (all tags compete).
    recover_long_gaps : bool
        Experimental.  When True, run the step-8 long-gap recovery.
    min_gap_recovery_frames : int
        Minimum gap length (frames) for step 8 to fire on a given gap.
    final_jump_pass : bool
        Experimental.  When True, run an extra ``_delete_jump_blocks``
        round at step 9 on the fully-recovered data.
    clf_logits : np.ndarray | None
        ``(n_boxes, nbits + 1)`` classifier logits, row-aligned with
        *undecoded_df*: bit logits then the presence logit.  Selects the
        registry path together with *clf_codebook*; either one missing, or
        malformed, runs the legacy fill.
    clf_codebook : np.ndarray | None
        ``(n_ids, nbits)`` codeword matrix indexed by real tag id.
    clf_verify_min_run : int
        Shortest tracklet the classifier will judge, in frames.
    clf_verify_max_hamming : int
        Largest bit disagreement that still counts as agreement.  Bounded
        by the codebook's minimum separation — see
        ``DEFAULT_CLF_VERIFY_MAX_HAMMING`` before raising it.
    clf_verify_min_support : int
        Fewest legible boxes a tracklet needs before its verdict is acted on.
    clf_min_margin : float
        Bit-margin floor for a box to count as legible.
    clf_verify_window : int
        Legible frames pooled per rolling identity window.
    clf_max_rounds : int
        Classify / cut / place / re-chain rounds before the registry stops.
    clf_seed_min_reads : int
        Registry only: after the rounds, grow chains from free boxes that
        legibly read as a tag missing at that frame; such a tracklet needs
        this many legible reads for a verdict.  0 turns seeding off.
    clf_admit_ids : bool
        Step 1: keep an id below the decode floor when the classifier reads
        it as one coherent animal -- at least one decode, enough legible
        reads, almost never two at once, never faster than the speed bound.
        With *nb_tags*, at most the missing number are admitted.
    clf_find_unreadable : bool
        Registry only, with *nb_tags*: when ids are still missing after
        step 6, look for tags that look like a tag but never read (a covered
        code) and write each, up to the missing number, under a placeholder
        id from ``PLACEHOLDER_TAG_ID_BASE``.  See :mod:`yoto.fill_unreadable`.
    same_animal_frac : float
        Two tags closer than this many tag widths are one animal.
    max_speed_frac : float
        Fastest believable non-decoded movement, in tag widths per frame.

    Returns
    -------
    tuple[pd.DataFrame, ndarray, CleaningMetrics]
        ``(cleaned_dataframe, id_list, metrics_dict)``

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.read_pickle("raw_tracking.pkl")  # doctest: +SKIP
    >>> cleaned, ids, metrics = clean_tracking_data(df)  # doctest: +SKIP
    >>> print(f"Error rate: {metrics['error_pct']:.2f}%")  # doctest: +SKIP
    """
    frame_data = _ensure_wide(frame_data)
    input_attrs = dict(frame_data.attrs)

    if frame_data.empty or frame_data.shape[1] == 0:
        raise EmptyTrackingError("Input tracking DataFrame is empty (no detections).")

    # Measure imaging scale from decoded tag corners *before* any tags
    # are filtered out — broader sample, more robust median.
    median_tag_side_px, mm_per_px, scale_sample_count = compute_pixel_scale(
        frame_data, tag_size_mm=tag_size_mm
    )

    id_list = np.unique(frame_data.columns.get_level_values(0))
    n_input_ids = len(id_list)
    clf_margins = _usable_margins(undecoded_df, clf_logits, clf_codebook)

    # --- Step 1: remove low-count IDs ---
    # The threshold is a share of the recording, not a frame count: a tag
    # seen in 0.5% of a two-hour video is as spurious as one seen in 0.5%
    # of a one-minute clip, and a fixed count calls one of those wrong.
    # At least one detection is always required, so a clip short enough to
    # round the threshold to zero still drops empty columns.
    if min_detections is None:
        min_detections = max(1, int(round(min_detection_frac * len(frame_data.index))))
    # What fell below the floor is kept, ranked, rather than discarded
    # silently.  With nb_tags known the shortfall is a real quantity, and
    # the strongest of these are its likeliest explanation: a tag seen 81
    # times against a floor of 90 is a different animal from one seen once.
    counts_by_id = {
        int(t): int(frame_data[t][COL_CENTER_X].notna().sum()) for t in id_list
    }
    admitted: list[dict[str, Any]] = []
    if clf_admit_ids and not np.isfinite(median_tag_side_px):
        # The speed check is what tells one animal from scattered misreads;
        # without a measured tag size it cannot run, so nothing is admitted.
        logger.warning("no tag size measured -- not admitting ids on classifier reads")
    elif clf_admit_ids and clf_margins is not None and undecoded_df is not None:
        admitted = _admit_by_reads(
            counts_by_id,
            min_detections,
            undecoded_df,
            clf_logits,
            clf_codebook,
            clf_margins,
            n_frames=len(frame_data.index),
            nb_tags=nb_tags,
            min_margin=clf_min_margin,
            max_hamming=clf_verify_max_hamming,
            v_max=max_speed_frac * median_tag_side_px,
        )
    admitted_ids = {a["tag_id"] for a in admitted}
    below_floor: list[tuple[int, int]] = []
    for tag_id in id_list:
        non_na_x = counts_by_id[int(tag_id)]
        if non_na_x < min_detections and int(tag_id) not in admitted_ids:
            below_floor.append((int(tag_id), int(non_na_x)))
            columns_to_drop = [col for col in frame_data.columns if col[0] == tag_id]
            frame_data = frame_data.drop(columns=columns_to_drop)
    below_floor.sort(key=lambda kv: -kv[1])

    frame_data.columns = frame_data.columns.remove_unused_levels()
    id_list = np.unique(frame_data.columns.get_level_values(0))
    n_decoded_ids = len(id_list) - len(admitted_ids & {int(t) for t in id_list})

    if len(id_list) == 0:
        raise EmptyTrackingError(
            f"No tag reached the min_detections={min_detections} threshold "
            f"({min_detection_frac:.3%} of {len(frame_data.index)} frames; "
            f"{n_input_ids} raw ID(s) in input)."
        )

    # The count the user gave against the count the floor produced.  Said
    # out loud because the two disagreeing is the single most useful signal
    # the stage has: it means either a tagged animal is missing from the
    # output, or something was decoded that cannot be in the colony.  The
    # number changes no filtering, so this is a report, never a correction.
    if nb_tags:
        if len(id_list) < nb_tags:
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
        elif len(id_list) > nb_tags:
            logger.warning(
                "%d tags kept but the recording is said to hold %d: %d ID(s) "
                "are decoding spuriously and will be tracked as real tags.",
                len(id_list),
                nb_tags,
                len(id_list) - nb_tags,
            )

    # Baseline metrics (before any cleaning).
    total_samples = int(len(frame_data.index) * len(id_list))
    original_non_na = frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna()
    original_good_count = int(original_non_na.values.sum())
    original_missing_count = total_samples - original_good_count

    # --- Step 2: stamp ass_type column ---
    new_cols = pd.MultiIndex.from_tuples(
        [(tag_id, COL_ASS_TYPE) for tag_id in id_list],
        names=frame_data.columns.names,
    )
    new_data = pd.DataFrame(
        ASS_TYPE_NONE,
        index=frame_data.index,
        columns=new_cols,
    )
    frame_data = pd.concat([frame_data, new_data], axis=1)
    for tag_id in id_list:
        frame_data.loc[
            frame_data[tag_id][COL_CENTER_X].notna(),
            (tag_id, COL_ASS_TYPE),
        ] = ASS_TYPE_ORIGINAL

    max_move_px = _compute_max_move_px(frame_data, id_list)

    # --- Step 3: interpolate short gaps ---
    frame_data = _interpolate_data(frame_data, limit=interpolation_limit)
    for tag_id in id_list:
        mask = (frame_data[(tag_id, COL_ASS_TYPE)] == ASS_TYPE_NONE) & frame_data[
            (tag_id, COL_CENTER_X)
        ].notna()
        frame_data.loc[mask, (tag_id, COL_ASS_TYPE)] = ASS_TYPE_INTERPOLATED

    # --- Step 4: compute distances ---
    frame_data = _compute_distances(frame_data, id_list)

    # --- Step 5: delete jump blocks (pre-YOLO) ---
    jump_deleted_count = 0
    before_5 = (
        frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna().values.copy()
    )
    for tag_id in id_list:
        frame_data, _ = _delete_jump_blocks(
            frame_data, tag_id, max_distance=max_jump_distance
        )
    after_5 = frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna().values
    jump_deleted_count += int((before_5 & ~after_5).sum())

    # Step 3's interpolation exists for the jump check above and nothing
    # else: it is drawn before any YOLO box is known, and a gap longer than
    # the limit gets a stub at each end that closes nothing.  Drop it here
    # so every later step sees only real positions; step 9 interpolates
    # again, closing short gaps only.
    for tag_id in id_list:
        interp = frame_data[(tag_id, COL_ASS_TYPE)] == ASS_TYPE_INTERPOLATED
        if interp.any():
            frame_data.loc[
                interp,
                [
                    (tag_id, COL_CENTER_X),
                    (tag_id, COL_CENTER_Y),
                    (tag_id, COL_DISTANCE),
                ],
            ] = np.nan
            frame_data.loc[interp, (tag_id, COL_ASS_TYPE)] = ASS_TYPE_NONE

    tag_size_px: float = float("inf")
    yolo_filled_count = 0
    yolo_pruned_count = 0
    yolo_rechained_count = 0
    clf_counts: dict[str, int] = {}
    clf_candidates: list[dict[str, Any]] = []
    unreadable: list[dict[str, Any]] = []
    unreadable_counts: dict[str, int] = {}
    use_registry = False

    if undecoded_df is not None:
        tag_size_px = (
            median_tag_side_px if np.isfinite(median_tag_side_px) else float("inf")
        )
        dist_max = tag_size_px * tag_size_multiplier
        by_frame = _build_box_lookup(undecoded_df)

        margins = clf_margins
        use_registry = margins is not None

        if use_registry:
            # --- Step 6 (classifier): the tracklet registry ---
            # Replaces 6a-6c: every chain life is a numbered tracklet, read
            # by the classifier, cut where identity or trajectory breaks, and
            # placed under one-box / one-animal / speed rules before anything
            # is written.  See yoto.fill_tracklets.
            from yoto.fill_tracklets import registry_table, run_registry_fill

            assert margins is not None and clf_logits is not None
            assert clf_codebook is not None
            registry = run_registry_fill(
                frame_data,
                id_list,
                undecoded_df,
                by_frame,
                clf_logits=np.asarray(clf_logits, dtype=np.float32),
                clf_codebook=np.asarray(clf_codebook, dtype=np.float32),
                margins=margins,
                tag_size_px=tag_size_px,
                tag_size_multiplier=tag_size_multiplier,
                max_consecutive_misses=max_consecutive_misses,
                yolo_fill_limit=yolo_fill_limit,
                max_move_px=max_move_px,
                min_run=clf_verify_min_run,
                max_hamming=clf_verify_max_hamming,
                min_support=clf_verify_min_support,
                min_margin=clf_min_margin,
                window=clf_verify_window,
                max_rounds=clf_max_rounds,
                seed_min_reads=clf_seed_min_reads,
                same_animal_frac=same_animal_frac,
                max_speed_frac=max_speed_frac,
            )
            clf_counts = dict(registry.counts)
            clf_candidates = registry.candidates
            yolo_filled_count = clf_counts["fill_cells_assigned"]
            _maybe_save_snapshot(frame_data, debug_snapshot_dir, "step6_registry")
            if debug_snapshot_dir:
                os.makedirs(debug_snapshot_dir, exist_ok=True)
                registry_table(
                    registry.tracklets, frame_data.index.to_numpy(), id_list
                ).to_csv(
                    os.path.join(debug_snapshot_dir, "registry_tracklets.csv"),
                    index=False,
                )

            # --- Step 6 (classifier, last stretch): unreadable tags ---
            # Ids still missing after the registry may be tags whose code
            # never reads.  Each one found becomes a placeholder tag here, so
            # 6e-9 (jump check, interpolation and its guard) treat it like
            # every other tag.
            n_still_missing = int(nb_tags) - len(id_list) if nb_tags else 0
            if clf_find_unreadable and n_still_missing > 0:
                from yoto.fill_unreadable import (
                    find_unreadable_tracks,
                    write_unreadable_tracks,
                )

                tracks, unreadable_counts = find_unreadable_tracks(
                    frame_data,
                    id_list,
                    undecoded_df,
                    clf_logits=np.asarray(clf_logits, dtype=np.float32),
                    clf_codebook=np.asarray(clf_codebook, dtype=np.float32),
                    margins=margins,
                    n_missing=n_still_missing,
                    tag_size_px=tag_size_px,
                    dist_max=dist_max,
                    max_misses=max_consecutive_misses,
                    min_margin=clf_min_margin,
                    same_animal_frac=same_animal_frac,
                    max_speed_frac=max_speed_frac,
                )
                frames_index = frame_data.index.to_numpy()
                for tr in tracks:
                    info = tr.summary(len(frames_index))
                    info["first_frame"] = int(frames_index[info.pop("first_pos")])
                    info["last_frame"] = int(frames_index[info.pop("last_pos")])
                    unreadable.append(info)
                frame_data, id_list = write_unreadable_tracks(
                    frame_data, id_list, tracks, undecoded_df
                )
                for tr in tracks:
                    logger.info(
                        "unreadable tag found: id %d, %d cells (%.0f%%), never "
                        "read; pooled bits nearest tag %d (%d bits off, next %d)",
                        tr.tag_id,
                        len(tr.pos),
                        100 * len(tr.pos) / len(frames_index),
                        tr.nearest_id,
                        tr.nearest_hamming,
                        tr.second_hamming,
                    )
                # The new columns count as samples, like every kept tag's.
                added = len(tracks) * len(frames_index)
                total_samples += added
                original_missing_count += added
                _maybe_save_snapshot(frame_data, debug_snapshot_dir, "step6_unreadable")
        else:
            # --- Step 6a: initial YOLO-fill (all tags, no forbidden) ---
            yolo_filled_count, claims = _fill_via_yolo(
                frame_data,
                id_list,
                undecoded_df,
                tag_size_px=tag_size_px,
                tag_size_multiplier=tag_size_multiplier,
                yolo_fill_limit=yolo_fill_limit,
                max_consecutive_misses=max_consecutive_misses,
            )
            _maybe_save_snapshot(frame_data, debug_snapshot_dir, "step6a_after_fill")

            # --- Step 6b: prune ambiguous tracklets ---
            # Detect (frame, box_id) entries claimed by 2+ tags in the
            # merged forward+backward claims (forward gives box B to tag
            # A; backward independently gives the same box to tag B —
            # both end up at the same exact centroid).  For each tag
            # involved, clear every non-ORIGINAL cell between the
            # surrounding ORIGINALs and forbid the ambiguous box from
            # the next chain pass.
            per_tag_forbidden, ambig_pruned, affected_tag_indices = (
                _prune_ambiguous_tracklets(frame_data, id_list, claims)
            )
            yolo_pruned_count += ambig_pruned
            _maybe_save_snapshot(frame_data, debug_snapshot_dir, "step6b_after_prune")

            # --- Step 6c: re-chain on current state (no reset) ---
            # Keeps all existing YOLO_INFERRED; only fills new gaps and
            # excludes the per-tag forbidden boxes from step 6b.
            candidate_tag_indices: set[int] | None = (
                affected_tag_indices if rechain_affected_only else None
            )
            x_arr, y_arr, t_arr = _extract_tag_arrays(frame_data, id_list)
            frames_arr = frame_data.index.to_numpy()

            # Pre-populate claimed_per_frame from existing YOLO_INFERRED
            # cells so the re-chain can't snap a tag onto a position
            # another tag already occupies.  A YOLO_INFERRED centroid is
            # bit-for-bit equal to its source box's centroid in
            # by_frame, so the position match is exact.
            claimed_per_frame: dict[int, set[int]] = {}
            yolo_mask = t_arr == ASS_TYPE_YOLO_INFERRED
            for i_pos in range(t_arr.shape[0]):
                if not yolo_mask[i_pos].any():
                    continue
                f_label = int(frames_arr[i_pos])
                entry = by_frame.get(f_label)
                if entry is None:
                    continue
                boxes_f, box_ids_f = entry
                for j_tag in np.where(yolo_mask[i_pos])[0]:
                    match = np.where(
                        (boxes_f[:, 0] == x_arr[i_pos, j_tag])
                        & (boxes_f[:, 1] == y_arr[i_pos, j_tag])
                    )[0]
                    for m in match:
                        claimed_per_frame.setdefault(f_label, set()).add(
                            int(box_ids_f[m])
                        )

            yolo_rechained_count, _ = _run_chain_pair(
                x_arr,
                y_arr,
                t_arr,
                frames_arr,
                by_frame,
                dist_max=dist_max,
                max_consecutive_misses=max_consecutive_misses,
                yolo_fill_limit=yolo_fill_limit,
                per_tag_forbidden=per_tag_forbidden if per_tag_forbidden else None,
                candidate_tag_indices=candidate_tag_indices,
                claimed_per_frame=claimed_per_frame,
            )
            _writeback_tag_arrays(frame_data, id_list, x_arr, y_arr, t_arr)
            _maybe_save_snapshot(frame_data, debug_snapshot_dir, "step6c_after_rechain")

        # --- Step 6e: recompute distances after re-chain ---
        existing_dist = [
            (tid, COL_DISTANCE)
            for tid in id_list
            if (tid, COL_DISTANCE) in frame_data.columns
        ]
        if existing_dist:
            frame_data = frame_data.drop(columns=existing_dist)
        frame_data = _compute_distances(frame_data, id_list)

        # --- Step 6f: final jump deletion ---
        before_6f = (
            frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna().values.copy()
        )
        for tag_id in id_list:
            frame_data, _ = _delete_jump_blocks(
                frame_data, tag_id, max_distance=max_jump_distance
            )
        after_6f = frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna().values
        jump_deleted_count += int((before_6f & ~after_6f).sum())
        _maybe_save_snapshot(frame_data, debug_snapshot_dir, "step6f_after_jump")

    # --- Step 7 (experimental): long-gap recovery ---
    # Runs on raw NaN gaps (no prior interpolation), so the gap boundaries
    # are the genuine ORIGINAL/YOLO_INFERRED cells produced by step 6 —
    # not linear-interp guesses.
    long_gap_recovered_count = 0
    if recover_long_gaps and undecoded_df is not None and np.isfinite(tag_size_px):
        long_gap_recovered_count = _recover_long_gaps(
            frame_data,
            id_list,
            undecoded_df,
            tag_size_px=tag_size_px,
            tag_size_multiplier=tag_size_multiplier,
            min_gap_frames=min_gap_recovery_frames,
        )
        _maybe_save_snapshot(frame_data, debug_snapshot_dir, "step7_after_recovery")

    # --- Step 8 (experimental): one more jump-block pass ---
    # Always recompute distances first so the jump check sees the
    # post-recovery state.  Operates on YOLO_INFERRED / ORIGINAL only —
    # no INTERPOLATED cells exist yet at this point.
    final_jump_deleted_count = 0
    if final_jump_pass:
        existing_dist = [
            (tid, COL_DISTANCE)
            for tid in id_list
            if (tid, COL_DISTANCE) in frame_data.columns
        ]
        if existing_dist:
            frame_data = frame_data.drop(columns=existing_dist)
        frame_data = _compute_distances(frame_data, id_list)

        before = (
            frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna().values.copy()
        )
        for tag_id in id_list:
            frame_data, _ = _delete_jump_blocks(
                frame_data, tag_id, max_distance=max_jump_distance
            )
        after = frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna().values
        final_jump_deleted_count = int((before & ~after).sum())
        jump_deleted_count += final_jump_deleted_count
        _maybe_save_snapshot(frame_data, debug_snapshot_dir, "step8_after_final_jump")

    # --- Step 9: final interpolation and distance recompute ---
    # Always runs last so interpolation fills any gaps created by step 8
    # and ALL distances are fresh in the output.  Unlike step 3, only whole
    # gaps are closed: nothing checks positions after this step, so a stub
    # into a long gap would stay in the output as a tag on empty floor.
    # Step 3's interpolation was dropped after step 5, so every
    # interpolated cell in the output comes from here.
    frame_data = _interpolate_data(
        frame_data, limit=interpolation_limit, whole_gaps_only=True
    )
    for tag_id in id_list:
        mask = (frame_data[(tag_id, COL_ASS_TYPE)] == ASS_TYPE_NONE) & frame_data[
            (tag_id, COL_CENTER_X)
        ].notna()
        frame_data.loc[mask, (tag_id, COL_ASS_TYPE)] = ASS_TYPE_INTERPOLATED

    # Corners only mean something on an ORIGINAL decode.  Jump deletion
    # (step 5/8) clears center_x/y but not the quad, and YOLO-fill gives a
    # row a center with no quad of its own, so drop every corner that no
    # longer belongs to the row's provenance.
    for tag_id in id_list:
        corner_cols = [
            (tag_id, c) for c in CORNER_COLS if (tag_id, c) in frame_data.columns
        ]
        if corner_cols:
            stale = frame_data[(tag_id, COL_ASS_TYPE)] != ASS_TYPE_ORIGINAL
            frame_data.loc[stale, corner_cols] = np.nan

    # Interpolation has run after the last jump check, so on the registry
    # path the line it drew is tested here: a bridge faster than an ant, or
    # a guess sitting on another tag, is removed.  The legacy path keeps
    # today's behaviour.
    if use_registry:
        from yoto.fill_tracklets import guard_interpolation

        clf_counts.update(
            guard_interpolation(
                frame_data,
                id_list,
                tag_size_px,
                same_animal_frac=same_animal_frac,
                max_speed_frac=max_speed_frac,
            )
        )

    existing_dist = [
        (tid, COL_DISTANCE)
        for tid in id_list
        if (tid, COL_DISTANCE) in frame_data.columns
    ]
    if existing_dist:
        frame_data = frame_data.drop(columns=existing_dist)
    frame_data = _compute_distances(frame_data, id_list)

    # --- Metrics ---
    from yoto.fill_tracklets import empty_counts as empty_fill_counts

    # How many tags are actually located on a given frame.  Reported
    # against nb_tags when it is known, because the bare count says
    # nothing: 27 located is good out of 30 and poor out of 60.
    located_per_frame = (
        frame_data.xs(COL_CENTER_X, axis=1, level=1)[id_list].notna().sum(axis=1)
    )
    occupancy_mean = float(located_per_frame.mean())
    occupancy_median = float(located_per_frame.median())
    occupancy_min = int(located_per_frame.min())
    occupancy_max = int(located_per_frame.max())

    ass_types_after = frame_data.xs(COL_ASS_TYPE, axis=1, level=1)[id_list]
    filled_count = int((ass_types_after == ASS_TYPE_INTERPOLATED).values.sum())
    yolo_inferred_count = int((ass_types_after == ASS_TYPE_YOLO_INFERRED).values.sum())
    final_count = int((ass_types_after != ASS_TYPE_NONE).values.sum())

    total_gaps = original_missing_count + jump_deleted_count
    total_detections = original_good_count + jump_deleted_count

    metrics: CleaningMetrics = {
        "min_detections": int(min_detections),
        "n_input_ids": int(n_input_ids),
        "n_kept_ids": int(len(id_list)),
        "nb_tags": int(nb_tags or 0),
        "n_missing_ids": (max(0, int(nb_tags) - int(len(id_list))) if nb_tags else 0),
        "occupancy_mean": occupancy_mean,
        "occupancy_median": occupancy_median,
        "occupancy_min": occupancy_min,
        "occupancy_max": occupancy_max,
        "occupancy_frac": (occupancy_mean / nb_tags) if nb_tags else 0.0,
        "total_samples": total_samples,
        # The colony's cells, not only the tracked tags': with 20 of 40 tags
        # found, coverage over the 20 alone would read as nearly complete.
        "expected_samples": max(
            total_samples, int(len(frame_data.index)) * int(nb_tags or 0)
        ),
        "total_detections": total_detections,
        "final_count": final_count,
        "original_good_count": original_good_count,
        "original_bad_count": jump_deleted_count,
        "original_missing_count": original_missing_count,
        "total_gaps": total_gaps,
        "error_pct": (
            (100.0 * jump_deleted_count / total_detections) if total_detections else 0.0
        ),
        "original_bad_pct": (
            (100.0 * jump_deleted_count / total_samples) if total_samples else 0.0
        ),
        "original_missing_pct": (
            (100.0 * original_missing_count / total_samples) if total_samples else 0.0
        ),
        "filled_count": filled_count,
        "filled_pct_of_total": (
            (100.0 * filled_count / total_samples) if total_samples else 0.0
        ),
        "filled_pct_of_gaps": (
            (100.0 * filled_count / total_gaps) if total_gaps else 0.0
        ),
        "yolo_inferred_count": yolo_inferred_count,
        "yolo_inferred_pct_of_gaps": (
            (100.0 * yolo_inferred_count / total_gaps) if total_gaps else 0.0
        ),
        "yolo_pruned_count": yolo_pruned_count,
        "yolo_rechained_count": yolo_rechained_count,
        "clf_runs_checked": clf_counts.get("clf_runs_checked", 0),
        "clf_segments_wrong": clf_counts.get("clf_segments_wrong", 0),
        "clf_cells_reassigned": clf_counts.get("clf_cells_reassigned", 0),
        "clf_cells_rejected": clf_counts.get("clf_cells_rejected", 0),
        "clf_cells_refilled": clf_counts.get("clf_cells_refilled", 0),
        "clf_runs_no_opinion": clf_counts.get("clf_runs_no_opinion", 0),
        "clf_candidates": len(clf_candidates),
        "clf_ids_admitted": len(admitted),
        "n_decoded_ids": int(n_decoded_ids),
        "clf_unreadable_found": len(unreadable),
        "clf_unreadable_cells": int(sum(u["cells"] for u in unreadable)),
        # The registry's counts, at zero on the legacy path, so the key set
        # does not depend on which path ran.
        **{
            k: int(clf_counts.get(k, 0))
            for k in empty_fill_counts()
            if not k.startswith("clf_")
        },
        "long_gap_recovered_count": long_gap_recovered_count,
        "final_jump_deleted_count": final_jump_deleted_count,
        "tag_size_px": tag_size_px,
        "max_move_px": max_move_px,
    }

    from datetime import datetime, timezone

    from yoto import __version__

    # Restore detect-stage provenance (lost by .drop/.join) and overlay
    # clean-stage fields on top.
    frame_data.attrs.update(input_attrs)
    detect_version = input_attrs.get("yoto_version")
    if detect_version is not None:
        frame_data.attrs["yoto_detect_version"] = detect_version
    frame_data.attrs["yoto_version"] = __version__
    frame_data.attrs["yoto_stage"] = "clean"
    frame_data.attrs["yoto_cleaned_utc"] = datetime.now(timezone.utc).isoformat()
    frame_data.attrs["yoto_nb_tags"] = int(nb_tags) if nb_tags else None
    frame_data.attrs["yoto_below_floor_ids"] = below_floor
    frame_data.attrs["yoto_tag_size_px"] = tag_size_px
    frame_data.attrs["yoto_tag_size_multiplier"] = tag_size_multiplier
    frame_data.attrs["yoto_max_move_px"] = max_move_px
    frame_data.attrs["yoto_yolo_fill_limit"] = yolo_fill_limit
    frame_data.attrs["yoto_max_consecutive_misses"] = max_consecutive_misses
    frame_data.attrs["yoto_yolo_filled_count"] = yolo_filled_count
    frame_data.attrs["yoto_yolo_pruned_count"] = yolo_pruned_count
    frame_data.attrs["yoto_yolo_rechained_count"] = yolo_rechained_count
    frame_data.attrs["yoto_rechain_affected_only"] = rechain_affected_only
    frame_data.attrs["yoto_clf_verify"] = use_registry
    frame_data.attrs["yoto_clf_verify_min_run"] = clf_verify_min_run
    frame_data.attrs["yoto_clf_verify_max_hamming"] = clf_verify_max_hamming
    frame_data.attrs["yoto_clf_verify_min_support"] = clf_verify_min_support
    frame_data.attrs["yoto_clf_min_margin"] = clf_min_margin
    frame_data.attrs["yoto_clf_verify_window"] = clf_verify_window
    frame_data.attrs.update({f"yoto_{k}": v for k, v in clf_counts.items()})
    # A summary only: the box arrays are large and mean nothing once the
    # cells they describe have been written or dropped.
    frame_data.attrs["yoto_clf_candidates"] = list(clf_candidates)
    if use_registry:
        frame_data.attrs["yoto_clf_max_rounds"] = clf_max_rounds
        frame_data.attrs["yoto_clf_seed_min_reads"] = clf_seed_min_reads
        frame_data.attrs["yoto_same_animal_frac"] = same_animal_frac
        frame_data.attrs["yoto_max_speed_frac"] = max_speed_frac
    frame_data.attrs["yoto_clf_admitted_ids"] = admitted
    frame_data.attrs["yoto_clf_find_unreadable"] = clf_find_unreadable
    frame_data.attrs["yoto_clf_unreadable_tracks"] = unreadable
    frame_data.attrs.update({f"yoto_{k}": v for k, v in unreadable_counts.items()})
    frame_data.attrs["yoto_recover_long_gaps"] = recover_long_gaps
    frame_data.attrs["yoto_min_gap_recovery_frames"] = min_gap_recovery_frames
    frame_data.attrs["yoto_long_gap_recovered_count"] = long_gap_recovered_count
    frame_data.attrs["yoto_final_jump_pass"] = final_jump_pass
    frame_data.attrs["yoto_final_jump_deleted_count"] = final_jump_deleted_count
    frame_data.attrs["yoto_tag_size_mm"] = tag_size_mm
    frame_data.attrs["yoto_median_tag_side_px"] = median_tag_side_px
    frame_data.attrs["yoto_mm_per_px"] = mm_per_px
    frame_data.attrs["yoto_scale_sample_count"] = scale_sample_count

    return frame_data, id_list, metrics


def coverage_line(metrics: CleaningMetrics) -> str:
    """The summary's ``raw -> final`` line, over the whole colony.

    With ``--nb-tags`` above the tags found, the denominator is every tag the
    colony holds, and the share of the tracked tags alone follows in brackets.
    """
    n = int(metrics["expected_samples"])
    tracked = int(metrics["total_samples"])
    raw, final = int(metrics["total_detections"]), int(metrics["final_count"])

    def pct(k: int, d: int) -> float:
        return 100.0 * k / d if d else 0.0

    line = (
        f"  raw: {raw}/{n} ({pct(raw, n):.1f}%)"
        f"  →  final: {final}/{n} ({pct(final, n):.1f}%)"
    )
    if n > tracked:
        nb = int(metrics["nb_tags"])
        n_tracked = round(tracked * nb / n)
        line += (
            f" of {nb} tags  [{pct(final, tracked):.1f}% of the {n_tracked} tracked]"
        )
    return line


def clean_video(
    pkl_path: str,
    output_path: str | None = None,
    data_suffix: str = "_apriltagDetect14",
    yolo_fill: bool = True,
    min_detections: int | None = None,
    min_detection_frac: float = MIN_DETECTION_FRAC,
    nb_tags: int | None = None,
    interp_limit: int = DEFAULT_INTERPOLATION_LIMIT,
    max_jump: float = DEFAULT_MAX_JUMP_DISTANCE,
    yolo_fill_limit: int = DEFAULT_YOLO_FILL_LIMIT,
    tag_size_multiplier: float = DEFAULT_TAG_SIZE_MULTIPLIER,
    max_consecutive_misses: int = DEFAULT_MAX_CONSECUTIVE_MISSES,
    rechain_affected_only: bool = DEFAULT_RECHAIN_AFFECTED_ONLY,
    recover_long_gaps: bool = DEFAULT_RECOVER_LONG_GAPS,
    min_gap_recovery_frames: int = DEFAULT_MIN_GAP_RECOVERY_FRAMES,
    final_jump_pass: bool = DEFAULT_FINAL_JUMP_PASS,
    tag_size_mm: float = DEFAULT_TAG_SIZE_MM,
) -> pd.DataFrame:
    """Clean a single raw detection pickle, mirroring ``yoto clean``.

    Accepts the path to a raw ``.pkl`` written by ``run_detection_fast`` /
    ``run_detection_simple``, or a video file path (the raw pickle is then
    discovered automatically via ``tracking/raw_data/<stem><data_suffix>.pkl``).

    The ``_yolo.pkl`` sidecar is discovered automatically next to the raw
    pickle.  The cleaned DataFrame is written to
    ``<recording>/tracking/clean_data/<stem>_clean.pkl`` by default and
    returned.

    Parameters
    ----------
    pkl_path : str
        Path to the raw detection pickle, or to the source video file.
    output_path : str | None
        Full path for the output clean pickle.  When ``None`` (default)
        the file is written to ``<recording>/tracking/clean_data/``,
        matching the behaviour of ``yoto clean``.
    data_suffix : str
        Dataname suffix used to locate the raw pickle when *pkl_path* is
        a video file (e.g. ``"_apriltagDetect14"``).
    yolo_fill : bool
        Whether to use the ``_yolo.pkl`` sidecar to fill tracking gaps.

    Returns
    -------
    pd.DataFrame
        Cleaned tracking DataFrame with ``.attrs`` populated.

    Raises
    ------
    FileNotFoundError
        If the raw pickle (or its auto-discovered path) does not exist.
    EmptyTrackingError
        If the pickle contains no usable tag tracks.
    """
    from yoto.constants import TRACKING_DIR, TRACKING_SUBDIRS

    # Accept a video path — resolve to the raw pickle.
    if not is_pickle(pkl_path):
        stem = os.path.splitext(os.path.basename(pkl_path))[0]
        recording_dir = os.path.dirname(os.path.abspath(pkl_path))
        base = os.path.join(
            recording_dir,
            TRACKING_DIR,
            TRACKING_SUBDIRS["raw_data"],
            f"{stem}{data_suffix}",
        )
        found = find_pickle(base)
        if found is None:
            raise FileNotFoundError(f"Raw pickle not found: {base}[.pkl.zst|.pkl]")
        pkl_path = found

    if not os.path.isfile(pkl_path):
        raise FileNotFoundError(f"Raw pickle not found: {pkl_path}")

    frame_data = pd.read_pickle(pkl_path)

    if frame_data.empty or frame_data.shape[1] == 0:
        raise EmptyTrackingError(f"No tag detections in {pkl_path}")

    # Auto-discover the _yolo.pkl sidecar.
    undecoded_df = None
    if yolo_fill:
        yolo_path = find_pickle(strip_pickle_ext(pkl_path) + "_yolo")
        if yolo_path is not None:
            yolo_df = pd.read_pickle(yolo_path)
            undecoded_df = yolo_df[~yolo_df["decoded"].astype(bool)].copy()
            print(
                f"YOLO-fill source: {os.path.basename(yolo_path)} "
                f"(filtered to {len(undecoded_df)} undecoded boxes)"
            )

    # Resolve output path — default: <recording>/tracking/clean_data/.
    if output_path is None:
        abs_pkl = os.path.abspath(pkl_path)
        pkl_parent = os.path.dirname(abs_pkl)
        pkl_grandparent = os.path.dirname(pkl_parent)
        if (
            os.path.basename(pkl_parent) in TRACKING_SUBDIRS.values()
            and os.path.basename(pkl_grandparent) == TRACKING_DIR
        ):
            recording_dir = os.path.dirname(pkl_grandparent)
        else:
            recording_dir = pkl_parent
        clean_dir = os.path.join(
            recording_dir, TRACKING_DIR, TRACKING_SUBDIRS["clean_data"]
        )
        os.makedirs(clean_dir, exist_ok=True)
        # strip_pickle_ext, not splitext: splitext leaves the '.pkl' of a
        # '.pkl.zst' name behind, producing '<stem>.pkl_clean.pkl.zst'.
        stem = strip_pickle_ext(os.path.basename(pkl_path))
        output_path = os.path.join(clean_dir, f"{stem}_clean{PICKLE_EXT}")

    cleaned, _id_list, metrics = clean_tracking_data(
        frame_data,
        min_detections=min_detections,
        min_detection_frac=min_detection_frac,
        nb_tags=nb_tags,
        interpolation_limit=interp_limit,
        max_jump_distance=max_jump,
        undecoded_df=undecoded_df,
        yolo_fill_limit=yolo_fill_limit,
        tag_size_multiplier=tag_size_multiplier,
        max_consecutive_misses=max_consecutive_misses,
        rechain_affected_only=rechain_affected_only,
        recover_long_gaps=recover_long_gaps,
        min_gap_recovery_frames=min_gap_recovery_frames,
        final_jump_pass=final_jump_pass,
        tag_size_mm=tag_size_mm,
    )

    cleaned.to_pickle(output_path)
    print(f"Cleaned: {output_path}")

    _mm_per_px = cleaned.attrs.get("yoto_mm_per_px", float("nan"))
    _side_px = cleaned.attrs.get("yoto_median_tag_side_px", float("nan"))
    _n_scale = cleaned.attrs.get("yoto_scale_sample_count", 0)
    if _n_scale:
        print(
            f"  scale: {_mm_per_px:.5f} mm/px "
            f"(median tag side {_side_px:.2f} px, n={_n_scale})"
        )
    print(coverage_line(metrics))
    print(
        f"    errors={metrics['original_bad_count']} ({metrics['error_pct']:.2f}%)"
        f" | interp={metrics['filled_count']}"
        f" | yolo={metrics['yolo_inferred_count']}/{metrics['total_gaps']} gaps"
        f" ({metrics['yolo_inferred_pct_of_gaps']:.1f}%)"
        f" | pruned={metrics['yolo_pruned_count']}"
        f" | rechained={metrics['yolo_rechained_count']}"
        f" | recovered={metrics['long_gap_recovered_count']}"
        f" | jump_del={metrics['final_jump_deleted_count']}"
        f" | max_move={metrics['max_move_px']:.1f}px"
    )

    return cleaned
