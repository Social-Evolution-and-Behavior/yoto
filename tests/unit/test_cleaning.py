"""Unit tests for yoto.cleaning."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from yoto.cleaning import (
    _cut_between,
    _fill_via_yolo,
    _interpolate_data,
    clean_tracking_data,
    compute_pixel_scale,
)
from yoto.fill_tracklets import empty_counts as empty_fill_counts
from yoto.io import load_corners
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
    COL_FRAME,
    CORNER_COLS,
    PLACEHOLDER_TAG_ID_BASE,
)


class TestInterpolateData:
    """Tests for the internal _interpolate_data helper."""

    def test_fills_small_gaps(self) -> None:
        data = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan, np.nan, 6.0]})
        result = _interpolate_data(data.copy(), limit=2)
        assert result["a"].notna().all()

    def test_respects_limit(self) -> None:
        # Gap of 7 NaNs; limit=2 fills 2 from each end, leaving 3 NaN.
        data = pd.DataFrame({"a": [1.0] + [np.nan] * 7 + [9.0]})
        result = _interpolate_data(data.copy(), limit=2)
        assert result["a"].isna().sum() > 0

    def test_does_not_extrapolate(self) -> None:
        data = pd.DataFrame({"a": [np.nan, np.nan, 3.0, 4.0, np.nan, np.nan]})
        result = _interpolate_data(data.copy(), limit=5)
        # Leading and trailing NaNs should remain
        assert pd.isna(result["a"].iloc[0])
        assert pd.isna(result["a"].iloc[-1])

    def test_whole_gaps_only_fills_short_gap_completely(self) -> None:
        data = pd.DataFrame({"a": [1.0, np.nan, np.nan, 4.0]})
        result = _interpolate_data(data.copy(), limit=2, whole_gaps_only=True)
        assert result["a"].tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_whole_gaps_only_leaves_long_gap_untouched(self) -> None:
        # The default fills 2 frames from each end of this 7-frame gap: a
        # stub at each side that closes nothing (tag 143, f10736-10740).
        data = pd.DataFrame({"a": [1.0] + [np.nan] * 7 + [9.0, np.nan, 11.0]})
        result = _interpolate_data(data.copy(), limit=2, whole_gaps_only=True)
        assert result["a"].iloc[1:8].isna().all()
        assert result["a"].iloc[9] == pytest.approx(10.0)

    def test_whole_gaps_only_does_not_extrapolate(self) -> None:
        data = pd.DataFrame({"a": [np.nan, 2.0, 3.0, np.nan]})
        result = _interpolate_data(data.copy(), limit=5, whole_gaps_only=True)
        assert pd.isna(result["a"].iloc[0])
        assert pd.isna(result["a"].iloc[-1])


class TestCleanTrackingData:
    """Tests for the clean_tracking_data function."""

    def test_removes_sparse_ids(self, sample_tracking_sparse: pd.DataFrame) -> None:
        cleaned, id_list, metrics = clean_tracking_data(
            sample_tracking_sparse, min_detections=100
        )
        # Tag 10 only has 50 detections — should be removed
        assert 10 not in id_list
        assert 20 in id_list

    def test_keeps_ids_above_threshold(
        self, sample_tracking_sparse: pd.DataFrame
    ) -> None:
        cleaned, id_list, metrics = clean_tracking_data(
            sample_tracking_sparse, min_detections=40
        )
        # Both should survive with threshold=40
        assert 10 in id_list
        assert 20 in id_list

    def test_threshold_defaults_to_a_fraction_of_the_recording(
        self, sample_tracking_sparse: pd.DataFrame
    ) -> None:
        # 200 frames x the 0.005 default = 1 detection, so both tags stay.
        _, id_list, metrics = clean_tracking_data(sample_tracking_sparse)
        assert metrics["min_detections"] == 1
        assert 10 in id_list and 20 in id_list

    def test_fraction_scales_with_recording_length(
        self, sample_tracking_sparse: pd.DataFrame
    ) -> None:
        # 30% of 200 frames = 60; tag 10 has 50 detections, tag 20 has 200.
        _, id_list, metrics = clean_tracking_data(
            sample_tracking_sparse, min_detection_frac=0.3
        )
        assert metrics["min_detections"] == 60
        assert 10 not in id_list
        assert 20 in id_list

    def test_absolute_override_beats_the_fraction(
        self, sample_tracking_sparse: pd.DataFrame
    ) -> None:
        _, id_list, metrics = clean_tracking_data(
            sample_tracking_sparse, min_detections=100, min_detection_frac=0.001
        )
        assert metrics["min_detections"] == 100
        assert 10 not in id_list

    def test_threshold_never_rounds_below_one(
        self, sample_tracking_sparse: pd.DataFrame
    ) -> None:
        # A fraction this small rounds to zero, which would keep columns
        # that hold no detection at all.
        _, _, metrics = clean_tracking_data(
            sample_tracking_sparse, min_detection_frac=0.0
        )
        assert metrics["min_detections"] == 1

    def test_reports_the_id_counts(self, sample_tracking_sparse: pd.DataFrame) -> None:
        _, id_list, metrics = clean_tracking_data(
            sample_tracking_sparse, min_detection_frac=0.3
        )
        assert metrics["n_input_ids"] == 2
        assert metrics["n_kept_ids"] == len(id_list) == 1

    def test_creates_ass_type_column(
        self, sample_tracking_dataframe: pd.DataFrame
    ) -> None:
        cleaned, id_list, _ = clean_tracking_data(
            sample_tracking_dataframe, min_detections=1
        )
        for tag_id in id_list:
            assert (tag_id, COL_ASS_TYPE) in cleaned.columns

    def test_original_detections_marked_correctly(
        self, sample_tracking_dataframe: pd.DataFrame
    ) -> None:
        cleaned, id_list, _ = clean_tracking_data(
            sample_tracking_dataframe, min_detections=1
        )
        # Tag 1 has all frames detected originally
        assert (cleaned[(1, COL_ASS_TYPE)] == ASS_TYPE_ORIGINAL).all()

    def test_interpolated_frames_marked(
        self, sample_tracking_dataframe: pd.DataFrame
    ) -> None:
        cleaned, id_list, _ = clean_tracking_data(
            sample_tracking_dataframe, min_detections=1
        )
        # Tag 2 had NaN at frames 5 and 6, gap=2 <= default limit=5
        # so they should be interpolated
        interp_mask = cleaned[(2, COL_ASS_TYPE)] == ASS_TYPE_INTERPOLATED
        assert interp_mask.sum() >= 2

    def test_distance_column_created(
        self, sample_tracking_dataframe: pd.DataFrame
    ) -> None:
        cleaned, id_list, _ = clean_tracking_data(
            sample_tracking_dataframe, min_detections=1
        )
        for tag_id in id_list:
            assert (tag_id, COL_DISTANCE) in cleaned.columns

    def test_metrics_structure(self, sample_tracking_dataframe: pd.DataFrame) -> None:
        _, _, metrics = clean_tracking_data(sample_tracking_dataframe, min_detections=1)
        expected_keys = {
            "min_detections",
            "n_input_ids",
            "n_kept_ids",
            "nb_tags",
            "n_missing_ids",
            "occupancy_mean",
            "occupancy_median",
            "occupancy_min",
            "occupancy_max",
            "occupancy_frac",
            "total_samples",
            "expected_samples",
            "total_detections",
            "final_count",
            "original_good_count",
            "original_bad_count",
            "original_missing_count",
            "total_gaps",
            "error_pct",
            "original_bad_pct",
            "original_missing_pct",
            "filled_count",
            "filled_pct_of_total",
            "filled_pct_of_gaps",
            "yolo_inferred_count",
            "yolo_inferred_pct_of_gaps",
            "yolo_pruned_count",
            "yolo_rechained_count",
            "clf_runs_checked",
            "clf_segments_wrong",
            "clf_cells_reassigned",
            "clf_cells_rejected",
            "clf_cells_refilled",
            "clf_runs_no_opinion",
            "clf_candidates",
            "clf_ids_admitted",
            "n_decoded_ids",
            "clf_unreadable_found",
            "clf_unreadable_cells",
            *empty_fill_counts().keys(),
            "long_gap_recovered_count",
            "final_jump_deleted_count",
            "tag_size_px",
            "max_move_px",
        }
        assert set(metrics.keys()) == expected_keys

    def test_metrics_total_samples(
        self, sample_tracking_dataframe: pd.DataFrame
    ) -> None:
        cleaned, id_list, metrics = clean_tracking_data(
            sample_tracking_dataframe, min_detections=1
        )
        # total_samples = n_frames * n_ids
        assert metrics["total_samples"] == len(cleaned.index) * len(id_list)

    def test_runs_on_sliced_index_not_starting_at_zero(
        self, sample_tracking_dataframe: pd.DataFrame
    ) -> None:
        # Regression: clean_tracking_data used `frame_data.loc[1:, ...]`
        # for distance recompute, which silently selected ALL rows
        # when the frame index didn't start at 0 (e.g. notebook
        # windowing).  That tripped a length-mismatch ValueError on
        # the distance assignment.
        sliced = sample_tracking_dataframe.iloc[5:].copy()
        cleaned, _, _ = clean_tracking_data(sliced, min_detections=1)
        assert (1, COL_DISTANCE) in cleaned.columns

    @pytest.mark.parametrize("max_jump", [50.0, 100.0, 2000.0])
    def test_jump_detection_respects_threshold(
        self,
        sample_tracking_dataframe: pd.DataFrame,
        max_jump: float,
    ) -> None:
        _, _, metrics = clean_tracking_data(
            sample_tracking_dataframe,
            min_detections=1,
            max_jump_distance=max_jump,
        )
        # The fixture's synthetic jump is ~673 px.  Above that, no jump
        # should be flagged.
        if max_jump >= 2000.0:
            assert metrics["original_bad_count"] == 0


def _make_tracking_df(
    tag_xy: dict[int, tuple[list[float], list[float]]],
) -> pd.DataFrame:
    """Build a MultiIndex tracking DataFrame from per-tag (x, y) lists."""
    n_frames = max(len(xy[0]) for xy in tag_xy.values())
    data: dict[tuple[Any, str], list[Any]] = {(COL_FRAME, ""): list(range(n_frames))}
    for tag_id, (xs, ys) in tag_xy.items():
        data[(tag_id, COL_CENTER_X)] = xs
        data[(tag_id, COL_CENTER_Y)] = ys
    df = pd.DataFrame(data)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df = df.set_index(COL_FRAME)
    return df


def _attach_ass_type(df: pd.DataFrame) -> pd.DataFrame:
    """Add ass_type=ORIGINAL where center_x is not NaN, NONE otherwise."""
    id_list = sorted({c[0] for c in df.columns if isinstance(c[0], int)})
    for tag_id in id_list:
        types = np.where(
            df[(tag_id, COL_CENTER_X)].notna(),
            ASS_TYPE_ORIGINAL,
            ASS_TYPE_NONE,
        )
        df[(tag_id, COL_ASS_TYPE)] = types
    return df


class TestFillViaYolo:
    """Tests for _fill_via_yolo (forward + backward chain, constant snap)."""

    @staticmethod
    def _undecoded(rows: list[tuple[int, float, float]]) -> pd.DataFrame:
        """Build an undecoded sidecar DataFrame from (frame, cx, cy) rows."""
        df = pd.DataFrame(
            rows, columns=[COL_FRAME, COL_CENTER_X, COL_CENTER_Y]
        ).set_index(COL_FRAME)
        return df

    def test_forward_chain_fills_consecutive_close_boxes(self) -> None:
        # ORIGINAL at frame 0; YOLO boxes at frames 1, 2 close to anchor.
        xs = [0.0, np.nan, np.nan, 30.0]
        ys = [0.0, np.nan, np.nan, 0.0]
        df = _attach_ass_type(_make_tracking_df({1: (xs, ys)}))
        undecoded = self._undecoded([(1, 10.0, 0.0), (2, 20.0, 0.0)])
        filled, _claims = _fill_via_yolo(
            df,
            np.array([1]),
            undecoded,
            tag_size_px=15.0,
            tag_size_multiplier=1.0,
        )
        assert filled == 2
        assert df.loc[1, (1, COL_ASS_TYPE)] == ASS_TYPE_YOLO_INFERRED
        assert df.loc[2, (1, COL_ASS_TYPE)] == ASS_TYPE_YOLO_INFERRED

    def test_constant_threshold_rejects_far_boxes(self) -> None:
        # A box 500 px away must NOT snap, regardless of any other state.
        xs = [0.0, np.nan, 20.0]
        ys = [0.0, np.nan, 0.0]
        df = _attach_ass_type(_make_tracking_df({1: (xs, ys)}))
        undecoded = self._undecoded([(1, 500.0, 500.0)])
        filled, _claims = _fill_via_yolo(
            df,
            np.array([1]),
            undecoded,
            tag_size_px=10.0,
            tag_size_multiplier=2.0,
        )
        assert filled == 0
        assert pd.isna(df.loc[1, (1, COL_CENTER_X)])

    def test_backward_pass_fills_leading_edge(self) -> None:
        # Tag's first ORIGINAL is at frame 3.  YOLO boxes at frames 0,1,2
        # close to that position.  Forward pass can't help (no anchor
        # yet); backward pass must walk back from frame 3 and fill them.
        xs = [np.nan, np.nan, np.nan, 0.0, 10.0]
        ys = [np.nan, np.nan, np.nan, 0.0, 0.0]
        df = _attach_ass_type(_make_tracking_df({1: (xs, ys)}))
        undecoded = self._undecoded([(0, 0.0, 0.0), (1, 0.0, 0.0), (2, 0.0, 0.0)])
        filled, _claims = _fill_via_yolo(
            df,
            np.array([1]),
            undecoded,
            tag_size_px=5.0,
            tag_size_multiplier=1.0,
        )
        assert filled == 3
        for f in (0, 1, 2):
            assert df.loc[f, (1, COL_ASS_TYPE)] == ASS_TYPE_YOLO_INFERRED

    def test_chain_breaks_after_consecutive_misses(self) -> None:
        # Anchor at frame 0.  Frames 1-3 have boxes near the anchor →
        # snap.  Frames 4-6 have boxes far away → 3 misses → chain
        # breaks.  Frame 7 has a box again, but no anchor, so no fill.
        xs = [0.0] + [np.nan] * 7
        ys = [0.0] + [np.nan] * 7
        df = _attach_ass_type(_make_tracking_df({1: (xs, ys)}))
        undecoded = self._undecoded(
            [
                (1, 0.0, 0.0),
                (2, 0.0, 0.0),
                (3, 0.0, 0.0),
                (4, 500.0, 0.0),  # too far
                (5, 500.0, 0.0),
                (6, 500.0, 0.0),
                (7, 0.0, 0.0),  # would match but chain is broken
            ]
        )
        filled, _claims = _fill_via_yolo(
            df,
            np.array([1]),
            undecoded,
            tag_size_px=10.0,
            tag_size_multiplier=1.0,
            max_consecutive_misses=3,
        )
        assert filled == 3
        assert pd.isna(df.loc[7, (1, COL_CENTER_X)])

    def test_yolo_fill_limit_zero_means_unlimited(self) -> None:
        # 9-frame gap with perfect boxes; with limit=0 (default) and
        # high miss tolerance, everything fills.
        xs = [0.0] + [np.nan] * 9 + [100.0]
        ys = [0.0] + [np.nan] * 9 + [0.0]
        df = _attach_ass_type(_make_tracking_df({1: (xs, ys)}))
        undecoded = self._undecoded([(i, i * 10.0, 0.0) for i in range(1, 10)])
        filled, _claims = _fill_via_yolo(
            df,
            np.array([1]),
            undecoded,
            tag_size_px=15.0,
            tag_size_multiplier=1.0,
            yolo_fill_limit=0,
        )
        assert filled == 9

    def test_per_frame_conflict_resolved_by_closest(self) -> None:
        # Two tags, both at gap frame 1.  Two YOLO boxes available, each
        # closer to a different tag → greedy global-min assigns the
        # closest pair to its tag.
        df = _attach_ass_type(
            _make_tracking_df(
                {
                    1: ([0.0, np.nan, 0.0], [0.0, np.nan, 0.0]),
                    2: ([100.0, np.nan, 100.0], [0.0, np.nan, 0.0]),
                }
            )
        )
        undecoded = self._undecoded(
            [
                (1, 102.0, 0.0),  # closer to tag 2's anchor
                (1, 1.0, 0.0),  # closer to tag 1's anchor
            ]
        )
        filled, _claims = _fill_via_yolo(
            df,
            np.array([1, 2]),
            undecoded,
            tag_size_px=10.0,
            tag_size_multiplier=2.0,
        )
        assert filled == 2
        assert df.loc[1, (1, COL_CENTER_X)] == pytest.approx(1.0)
        assert df.loc[1, (2, COL_CENTER_X)] == pytest.approx(102.0)


class TestCleanTrackingDataWithYoloFill:
    """End-to-end checks that clean_tracking_data uses the undecoded sidecar."""

    def test_undecoded_box_replaces_interpolation(
        self, sample_tracking_dataframe: pd.DataFrame
    ) -> None:
        # Tag 2 has gaps at frames 5, 6.  Provide an undecoded box on
        # frame 5 near the linear-interp midpoint.
        x5 = (
            sample_tracking_dataframe[(2, COL_CENTER_X)].iloc[4]
            + sample_tracking_dataframe[(2, COL_CENTER_X)].iloc[7]
        ) / 2.0
        y5 = (
            sample_tracking_dataframe[(2, COL_CENTER_Y)].iloc[4]
            + sample_tracking_dataframe[(2, COL_CENTER_Y)].iloc[7]
        ) / 2.0
        undecoded = pd.DataFrame(
            [{COL_FRAME: 5, COL_CENTER_X: x5, COL_CENTER_Y: y5}]
        ).set_index(COL_FRAME)

        cleaned, _, metrics = clean_tracking_data(
            sample_tracking_dataframe,
            min_detections=1,
            undecoded_df=undecoded,
        )
        assert metrics["yolo_inferred_count"] >= 1
        assert cleaned.loc[5, (2, COL_ASS_TYPE)] == ASS_TYPE_YOLO_INFERRED

    def test_step3_interpolation_never_reaches_the_output(self) -> None:
        # Tag 80, f88-f110: YOLO loses the ant for a 20-frame gap.  Step 3
        # stubs 5 frames into each end for the jump check; with no box to
        # replace them they used to survive into the output, drawn on the
        # line toward the far decode.  A short gap is still closed.
        n = 60
        xs = [float(i) for i in range(n)]
        ys = [0.0] * n
        for i in list(range(10, 30)) + [45, 46]:
            xs[i] = np.nan
            ys[i] = np.nan
        df = _make_tracking_df({1: (xs, ys)})
        undecoded = pd.DataFrame(
            [{COL_FRAME: 50, COL_CENTER_X: 500.0, COL_CENTER_Y: 500.0}]
        ).set_index(COL_FRAME)

        cleaned, _, _ = clean_tracking_data(
            df, min_detections=1, undecoded_df=undecoded
        )

        assert (cleaned[(1, COL_ASS_TYPE)].iloc[10:30] == ASS_TYPE_NONE).all()
        assert cleaned[(1, COL_CENTER_X)].iloc[10:30].isna().all()
        assert (cleaned[(1, COL_ASS_TYPE)].iloc[45:47] == ASS_TYPE_INTERPOLATED).all()

    def test_no_undecoded_no_yolo_filled(
        self, sample_tracking_dataframe: pd.DataFrame
    ) -> None:
        _, _, metrics = clean_tracking_data(sample_tracking_dataframe, min_detections=1)
        assert metrics["yolo_inferred_count"] == 0
        # No YOLO input → prune/rechain counters stay at 0.
        assert metrics["yolo_pruned_count"] == 0
        assert metrics["yolo_rechained_count"] == 0

    def test_yolo_fill_jump_prune_then_rechain(self) -> None:
        # Tag 1 has a long gap.  Two undecoded boxes are available:
        # one that creates a jump (far from the anchor trajectory) and
        # one that lies on the natural trajectory.  The initial fill
        # might pick the bad box; step 6c prunes it and step 6d re-chains
        # using the good one.  This exercises the prune+rechain loop
        # without asserting on which box wins (the goal is just that
        # the pruning/re-chain pipeline runs).
        df = _make_tracking_df(
            {
                1: (
                    [0.0, 10.0, np.nan, np.nan, np.nan, 50.0, 60.0],
                    [0.0, 10.0, np.nan, np.nan, np.nan, 50.0, 60.0],
                ),
            }
        )
        undecoded = pd.DataFrame(
            [
                {COL_FRAME: 2, COL_CENTER_X: 20.0, COL_CENTER_Y: 20.0},
                {COL_FRAME: 3, COL_CENTER_X: 30.0, COL_CENTER_Y: 30.0},
                {COL_FRAME: 4, COL_CENTER_X: 40.0, COL_CENTER_Y: 40.0},
            ]
        ).set_index(COL_FRAME)
        _, _, metrics = clean_tracking_data(
            df,
            min_detections=1,
            interpolation_limit=2,
            undecoded_df=undecoded,
            tag_size_multiplier=5.0,
        )
        # Counters exist and are non-negative.
        assert metrics["yolo_pruned_count"] >= 0
        assert metrics["yolo_rechained_count"] >= 0


class TestCornerProvenance:
    """Corners must survive only on ORIGINAL rows.

    A quad is a measurement of where the tag physically was.  Interpolating
    one, or leaving one behind after a jump block is deleted, produces an
    outline that no longer matches its own center_x / center_y — before this
    was enforced, interpolated quads drifted hundreds of pixels away from
    their tag centre.
    """

    @staticmethod
    def _raw(n_frames: int, missing: range) -> pd.DataFrame:
        """Two tags walking right at 1 px/frame; tag 1 absent on *missing*.

        Tag 2 is present on every frame so the wide index still covers the
        gap — otherwise there would be no row for tag 1 to interpolate into.
        """
        rows = []
        for f in range(n_frames):
            for tag_id, y in ((1, 100.0), (2, 300.0)):
                if tag_id == 1 and f in missing:
                    continue
                cx, cy = 100.0 + f, y
                rows.append(
                    {
                        COL_FRAME: f,
                        "tag_id": tag_id,
                        COL_CENTER_X: cx,
                        COL_CENTER_Y: cy,
                        "c0x": cx - 5.0,
                        "c0y": cy - 5.0,
                        "c1x": cx + 5.0,
                        "c1y": cy - 5.0,
                        "c2x": cx + 5.0,
                        "c2y": cy + 5.0,
                        "c3x": cx - 5.0,
                        "c3y": cy + 5.0,
                    }
                )
        return pd.DataFrame(rows).set_index(COL_FRAME)

    def test_interpolated_rows_have_no_corners(self) -> None:
        cleaned, _, _ = clean_tracking_data(
            self._raw(40, range(10, 13)), min_detections=1, interpolation_limit=5
        )
        ass = cleaned[(1, COL_ASS_TYPE)]
        assert (ass.iloc[10:13] == ASS_TYPE_INTERPOLATED).all()
        quads = load_corners(cleaned, tag_id=1)
        filled = ass == ASS_TYPE_ORIGINAL
        assert np.isnan(quads[~filled.to_numpy()]).all()
        assert np.isfinite(quads[filled.to_numpy()]).all()

    def test_surviving_corners_still_match_their_centre(self) -> None:
        cleaned, _, _ = clean_tracking_data(
            self._raw(40, range(10, 13)), min_detections=1, interpolation_limit=5
        )
        quads = load_corners(cleaned, tag_id=1)
        keep = np.isfinite(quads).all(axis=(1, 2))
        centroid_x = quads[keep, :, 0].mean(axis=1)
        assert centroid_x == pytest.approx(cleaned[(1, COL_CENTER_X)].to_numpy()[keep])

    def test_legacy_corners_column_input_is_also_masked(self) -> None:
        raw = self._raw(40, range(10, 13))
        flat = raw[list(CORNER_COLS)].to_numpy().reshape(-1, 4, 2)
        raw = raw.drop(columns=list(CORNER_COLS))
        raw[COL_CORNERS] = pd.Series(list(flat), index=raw.index, dtype=object)
        cleaned, _, _ = clean_tracking_data(
            raw, min_detections=1, interpolation_limit=5
        )
        ass = cleaned[(1, COL_ASS_TYPE)]
        quads = load_corners(cleaned, tag_id=1)
        assert np.isnan(quads[(ass != ASS_TYPE_ORIGINAL).to_numpy()]).all()


class TestComputePixelScale:
    """Tests for compute_pixel_scale."""

    @staticmethod
    def _square(cx: float, cy: float, side: float) -> np.ndarray:
        """Return an (lb, rb, rt, lt) corner array for an axis-aligned square."""
        h = side / 2.0
        return np.array(
            [
                [cx - h, cy - h],  # lb
                [cx + h, cy - h],  # rb
                [cx + h, cy + h],  # rt
                [cx - h, cy + h],  # lt
            ],
            dtype=float,
        )

    def _build_df(
        self, n_frames: int, tag_ids: list[int], sides: dict[int, float]
    ) -> pd.DataFrame:
        index = pd.Index(range(n_frames), name=COL_FRAME)
        per_tag_frames: dict[tuple[int, str], pd.Series] = {}
        for tag_id in tag_ids:
            side = sides[tag_id]
            per_tag_frames[(tag_id, COL_CENTER_X)] = pd.Series(
                [100.0] * n_frames, index=index, dtype=float
            )
            per_tag_frames[(tag_id, COL_CENTER_Y)] = pd.Series(
                [100.0] * n_frames, index=index, dtype=float
            )
            per_tag_frames[(tag_id, COL_CORNERS)] = pd.Series(
                [self._square(100.0, 100.0, side) for _ in range(n_frames)],
                index=index,
                dtype=object,
            )
        df = pd.concat(per_tag_frames, axis=1)
        df.columns = pd.MultiIndex.from_tuples(
            df.columns.to_list(), names=["id", "metric"]
        )
        return df

    def test_recovers_known_scale(self) -> None:
        df = self._build_df(20, [1, 2, 3], {1: 50.0, 2: 50.0, 3: 50.0})
        side_px, mm_per_px, n = compute_pixel_scale(df, tag_size_mm=0.4)
        assert side_px == pytest.approx(50.0)
        assert mm_per_px == pytest.approx(0.4 / 50.0)
        assert n > 0

    def test_robust_to_outlier_id(self) -> None:
        # One tag with grossly miscalibrated corners shouldn't move the median.
        df = self._build_df(50, [1, 2, 3], {1: 50.0, 2: 50.0, 3: 500.0})
        side_px, _, _ = compute_pixel_scale(df, tag_size_mm=0.4)
        assert side_px == pytest.approx(50.0, rel=0.01)

    def test_returns_nan_when_no_corners(self) -> None:
        cols = pd.MultiIndex.from_product(
            [[1], [COL_CENTER_X, COL_CENTER_Y]], names=["id", "metric"]
        )
        df = pd.DataFrame({c: [1.0, 2.0] for c in cols})
        side_px, mm_per_px, n = compute_pixel_scale(df)
        assert np.isnan(side_px)
        assert np.isnan(mm_per_px)
        assert n == 0

    def test_attrs_set_on_clean_output(self) -> None:
        df = self._build_df(150, [1, 2], {1: 40.0, 2: 40.0})
        cleaned, _, _ = clean_tracking_data(df, min_detections=1, tag_size_mm=0.4)
        assert cleaned.attrs["yoto_tag_size_mm"] == 0.4
        assert cleaned.attrs["yoto_median_tag_side_px"] == pytest.approx(40.0)
        assert cleaned.attrs["yoto_mm_per_px"] == pytest.approx(0.4 / 40.0)
        assert cleaned.attrs["yoto_scale_sample_count"] > 0


class TestCutBetween:
    """Tests for locating a switch inside an illegible stretch."""

    def test_picks_the_frame_the_track_jumped(self) -> None:
        # Walking at 1 px/frame with one 40 px hop at position 6.
        x = np.arange(12, dtype=float)
        x[6:] += 40.0
        y = np.zeros(12)
        assert _cut_between(x, y, 2, 10, max_move_px=12.0) == 6

    def test_falls_back_to_the_evidence_edge_when_no_step_stands_out(
        self,
    ) -> None:
        # Smooth motion: nothing to localise, so the cut stays tight
        # against the last proven-wrong frame rather than guessing.
        x = np.arange(12, dtype=float)
        y = np.zeros(12)
        assert _cut_between(x, y, 2, 10, max_move_px=12.0) == 3

    def test_a_jump_below_real_ant_speed_is_not_a_switch(self) -> None:
        x = np.arange(12, dtype=float)
        x[6:] += 5.0
        y = np.zeros(12)
        assert _cut_between(x, y, 2, 10, max_move_px=12.0) == 3

    def test_adjacent_segments_need_no_cut(self) -> None:
        x = np.arange(12, dtype=float)
        y = np.zeros(12)
        assert _cut_between(x, y, 4, 5, max_move_px=12.0) == 5


class TestNbTags:
    """Tests for --nb-tags: the known size of the colony.

    It must stay purely informational.  A count the user typed is not
    evidence about any particular tag, so nothing it reports is allowed to
    change which tags survive step 1.
    """

    @staticmethod
    def _df(counts: dict[int, int], n_frames: int = 100) -> pd.DataFrame:
        """One tag per entry, seen on the first ``count`` frames."""
        tag_xy = {}
        for tag_id, n in counts.items():
            xs = [float(i) for i in range(n)] + [np.nan] * (n_frames - n)
            tag_xy[tag_id] = (xs, [0.0] * n_frames)
        return _make_tracking_df(tag_xy)

    def test_reports_the_shortfall(self) -> None:
        df = self._df({1: 100, 2: 100, 3: 100})
        _, _, m = clean_tracking_data(df, min_detections=1, nb_tags=5)
        assert m["nb_tags"] == 5
        assert m["n_kept_ids"] == 3
        assert m["n_missing_ids"] == 2

    def test_coverage_counts_the_missing_tags_too(self) -> None:
        # 3 of 5 tags found over 100 frames: the colony is 500 cells, not
        # the 300 of the tags that happen to be tracked.
        df = self._df({1: 100, 2: 100, 3: 100})
        _, _, m = clean_tracking_data(df, min_detections=1, nb_tags=5)
        assert m["total_samples"] == 300
        assert m["expected_samples"] == 500

    def test_coverage_without_nb_tags_is_the_tracked_tags(self) -> None:
        df = self._df({1: 100, 2: 100, 3: 100})
        _, _, m = clean_tracking_data(df, min_detections=1)
        assert m["expected_samples"] == m["total_samples"] == 300

    def test_summary_line_is_over_the_whole_colony(self) -> None:
        from yoto.cleaning import coverage_line

        df = self._df({1: 100, 2: 100, 3: 50})
        _, _, m = clean_tracking_data(df, min_detections=1, nb_tags=5)
        line = coverage_line(m)
        assert f"/{m['expected_samples']} " in line and "of 5 tags" in line
        assert "of the 3 tracked" in line

    def test_summary_line_unchanged_when_nothing_is_missing(self) -> None:
        from yoto.cleaning import coverage_line

        df = self._df({1: 100, 2: 100})
        _, _, m = clean_tracking_data(df, min_detections=1, nb_tags=2)
        line = coverage_line(m)
        assert "tracked" not in line and f"/{m['total_samples']} " in line

    def test_no_shortfall_when_all_found(self) -> None:
        df = self._df({1: 100, 2: 100})
        _, _, m = clean_tracking_data(df, min_detections=1, nb_tags=2)
        assert m["n_missing_ids"] == 0

    def test_never_reports_a_negative_shortfall(self) -> None:
        # More tags decoded than the colony holds means spurious decodes,
        # not negative tags.
        df = self._df({1: 100, 2: 100, 3: 100})
        _, _, m = clean_tracking_data(df, min_detections=1, nb_tags=2)
        assert m["n_missing_ids"] == 0

    def test_does_not_change_which_ids_are_kept(self) -> None:
        # The whole safety property: a number the user typed must not
        # rescue or drop a tag.
        df = self._df({1: 100, 2: 100, 3: 5})
        without, ids_a, m_a = clean_tracking_data(df.copy(), min_detections=50)
        with_nb, ids_b, m_b = clean_tracking_data(
            df.copy(), min_detections=50, nb_tags=10
        )
        assert list(ids_a) == list(ids_b) == [1, 2]
        assert m_a["n_kept_ids"] == m_b["n_kept_ids"] == 2
        pd.testing.assert_frame_equal(without, with_nb)

    def test_below_floor_ids_are_recorded_best_first(self) -> None:
        df = self._df({1: 100, 2: 40, 3: 5, 4: 20})
        cleaned, _, _ = clean_tracking_data(df, min_detections=50, nb_tags=4)
        assert cleaned.attrs["yoto_below_floor_ids"] == [(2, 40), (4, 20), (3, 5)]

    def test_occupancy_counts_located_tags_per_frame(self) -> None:
        # Tag 1 on every frame, tag 2 on half: 1.5 located per frame once
        # the gap is too long to interpolate.
        df = self._df({1: 100, 2: 50})
        _, _, m = clean_tracking_data(
            df, min_detections=1, interpolation_limit=1, nb_tags=4
        )
        assert m["occupancy_max"] == 2
        assert m["occupancy_min"] == 1
        assert m["occupancy_mean"] == pytest.approx(1.5)
        assert m["occupancy_frac"] == pytest.approx(1.5 / 4)

    def test_occupancy_fraction_is_zero_without_nb_tags(self) -> None:
        df = self._df({1: 100, 2: 100})
        _, _, m = clean_tracking_data(df, min_detections=1)
        assert m["nb_tags"] == 0
        assert m["occupancy_frac"] == 0.0
        assert m["occupancy_mean"] == pytest.approx(2.0)

    def test_warns_when_fewer_tags_than_expected(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        df = self._df({1: 100, 2: 100, 3: 5})
        with caplog.at_level("WARNING"):
            clean_tracking_data(df, min_detections=50, nb_tags=4)
        assert "2 of 4 tags found -- 2 missing" in caplog.text
        assert "tag 3 (5)" in caplog.text

    def test_warns_when_more_tags_than_expected(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        df = self._df({1: 100, 2: 100, 3: 100})
        with caplog.at_level("WARNING"):
            clean_tracking_data(df, min_detections=1, nb_tags=2)
        assert "decoding spuriously" in caplog.text

    def test_silent_when_the_counts_agree(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        df = self._df({1: 100, 2: 100})
        with caplog.at_level("WARNING"):
            clean_tracking_data(df, min_detections=1, nb_tags=2)
        assert "tags found" not in caplog.text
        assert "spuriously" not in caplog.text


class TestRegistryDispatch:
    """Which fill ``clean_tracking_data`` runs.

    The legacy fill must run whenever the classifier is off or its inputs
    are unusable -- that path must never change -- and the registry only
    when all of logits, codebook and margin column are there.
    """

    CODEBOOK = np.array(
        [[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]],
        dtype=np.float32,
    )

    def _inputs(self, margin_col: bool = True) -> dict[str, Any]:
        n = 40
        xs = [0.0] + [np.nan] * (n - 2) + [390.0]
        df = _make_tracking_df({1: (xs, [0.0] * n)})
        und = pd.DataFrame(
            [(f, 10.0 * f, 0.0) for f in range(1, n - 1)],
            columns=[COL_FRAME, COL_CENTER_X, COL_CENTER_Y],
        ).set_index(COL_FRAME)
        if margin_col:
            und[COL_CLF_BIT_MARGIN] = 5.0
        logits = np.zeros((len(und), 5), dtype=np.float32)
        logits[:, :4] = np.where(self.CODEBOOK[1] > 0.5, 5.0, -5.0)
        return dict(
            frame_data=df,
            min_detections=1,
            undecoded_df=und,
            clf_logits=logits,
            clf_codebook=self.CODEBOOK,
        )

    @staticmethod
    def _forbid_registry(monkeypatch: pytest.MonkeyPatch) -> None:
        import yoto.fill_tracklets as ft

        def boom(*_a: Any, **_k: Any) -> None:
            raise AssertionError("the registry ran on the legacy path")

        monkeypatch.setattr(ft, "run_registry_fill", boom)
        monkeypatch.setattr(ft, "guard_interpolation", boom)

    def test_no_classifier_never_touches_the_registry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._forbid_registry(monkeypatch)
        kw = self._inputs()
        kw.pop("clf_logits")
        kw.pop("clf_codebook")
        cleaned, _ids, metrics = clean_tracking_data(**kw)
        assert cleaned.attrs["yoto_clf_verify"] is False
        assert metrics["fill_tracklets_total"] == 0

    def test_a_missing_margin_column_falls_back_to_the_legacy_fill(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._forbid_registry(monkeypatch)
        cleaned, _ids, _m = clean_tracking_data(**self._inputs(margin_col=False))
        assert cleaned.attrs["yoto_clf_verify"] is False

    def test_mismatched_logits_fall_back_to_the_legacy_fill(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._forbid_registry(monkeypatch)
        kw = self._inputs()
        kw["clf_logits"] = kw["clf_logits"][:, :3]
        cleaned, _ids, _m = clean_tracking_data(**kw)
        assert cleaned.attrs["yoto_clf_verify"] is False

    def test_full_inputs_run_the_registry(self) -> None:
        cleaned, _ids, metrics = clean_tracking_data(**self._inputs())
        assert cleaned.attrs["yoto_clf_verify"] is True
        assert metrics["fill_tracklets_total"] >= 1
        filled = cleaned[(1, COL_ASS_TYPE)] == ASS_TYPE_YOLO_INFERRED
        assert int(filled.sum()) == 38


class TestAdmitByReads:
    """Step 1 keeping an id the decode floor would drop, on classifier reads."""

    CODEBOOK = np.array(
        [[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]],
        dtype=np.float32,
    )

    def _inputs(self, teleport: bool = False) -> dict[str, Any]:
        # Tag 1 is decoded on every frame.  Tag 2 is decoded 5 times (below
        # the 50 floor) and read 200 times; tag 0 is a one-off misdecode.
        n = 400
        tag_xy: dict[int, tuple[list[float], list[float]]] = {
            1: ([1000.0] * n, [0.0] * n),
            2: ([np.nan] * n, [np.nan] * n),
            0: ([np.nan] * n, [np.nan] * n),
        }
        for f in range(5):
            tag_xy[2][0][f], tag_xy[2][1][f] = float(f), 0.0
        tag_xy[0][0][7], tag_xy[0][1][7] = 3000.0, 0.0
        df = _make_tracking_df(tag_xy)
        # Corners on tag 1's decodes give a measured tag side of 20 px, which
        # the admission's speed check needs.
        for c, v in zip(CORNER_COLS, (990, 10, 1010, 10, 1010, -10, 990, -10)):
            df[(1, c)] = float(v)
        rows = []
        for f in range(100, 300):
            x = (2000.0 if f % 2 else 0.0) if teleport else 5.0 + 0.5 * f
            rows.append((f, x, 0.0))
        und = pd.DataFrame(rows, columns=[COL_FRAME, COL_CENTER_X, COL_CENTER_Y])
        und = und.set_index(COL_FRAME)
        und[COL_CLF_BIT_MARGIN] = 5.0
        logits = np.zeros((len(und), 5), dtype=np.float32)
        logits[:, :4] = np.where(self.CODEBOOK[2] > 0.5, 5.0, -5.0)
        return dict(
            frame_data=df,
            min_detections=50,
            undecoded_df=und,
            clf_logits=logits,
            clf_codebook=self.CODEBOOK,
            clf_admit_ids=True,
        )

    def test_off_by_default(self) -> None:
        kw = self._inputs()
        kw.pop("clf_admit_ids")
        _c, ids, metrics = clean_tracking_data(**kw)
        assert list(ids) == [1]
        assert metrics["clf_ids_admitted"] == 0

    def test_a_coherently_read_id_is_admitted_and_a_misdecode_is_not(self) -> None:
        cleaned, ids, metrics = clean_tracking_data(**self._inputs())
        assert sorted(int(t) for t in ids) == [1, 2]
        assert metrics["clf_ids_admitted"] == 1
        (a,) = cleaned.attrs["yoto_clf_admitted_ids"]
        assert a["tag_id"] == 2 and a["decodes"] == 5 and a["reads"] == 200

    def test_reads_that_teleport_are_not_one_animal(self) -> None:
        _c, ids, _m = clean_tracking_data(**self._inputs(teleport=True))
        assert list(ids) == [1]

    def test_nothing_is_admitted_without_a_measured_tag_size(self) -> None:
        kw = self._inputs()
        df = kw["frame_data"]
        kw["frame_data"] = df.drop(columns=[(1, c) for c in CORNER_COLS])
        _c, ids, _m = clean_tracking_data(**kw)
        assert list(ids) == [1]

    def test_never_more_than_the_missing_count(self) -> None:
        _c, ids, _m = clean_tracking_data(**self._inputs(), nb_tags=1)
        assert list(ids) == [1]


class TestUnreadableSearch:
    """Step 6's last stretch: a tag that never reads, under a placeholder id."""

    CODEBOOK = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.float32)

    def _inputs(self) -> dict[str, Any]:
        # Tag 1 is decoded on every frame; a second animal is boxed on every
        # frame but its code never reads (presence high, bits silent).
        n = 400
        df = _make_tracking_df({1: ([1000.0] * n, [0.0] * n)})
        for c, v in zip(CORNER_COLS, (990, 10, 1010, 10, 1010, -10, 990, -10)):
            df[(1, c)] = float(v)
        und = pd.DataFrame(
            [(f, 100.0 + 0.5 * f, 500.0) for f in range(n)],
            columns=[COL_FRAME, COL_CENTER_X, COL_CENTER_Y],
        ).set_index(COL_FRAME)
        und[COL_CLF_BIT_MARGIN] = 0.2
        logits = np.full((n, 5), 0.1, dtype=np.float32)
        logits[:, 4] = 20.0
        return dict(
            frame_data=df,
            min_detections=50,
            undecoded_df=und,
            clf_logits=logits,
            clf_codebook=self.CODEBOOK,
            nb_tags=2,
            clf_find_unreadable=True,
        )

    def test_off_by_default(self) -> None:
        kw = self._inputs()
        kw.pop("clf_find_unreadable")
        _c, ids, metrics = clean_tracking_data(**kw)
        assert list(ids) == [1]
        assert metrics["clf_unreadable_found"] == 0

    def test_the_silent_animal_gets_a_placeholder_id(self) -> None:
        cleaned, ids, metrics = clean_tracking_data(**self._inputs())
        assert [int(t) for t in ids] == [1, PLACEHOLDER_TAG_ID_BASE]
        assert metrics["n_decoded_ids"] == 1
        assert metrics["clf_unreadable_found"] == 1
        assert metrics["n_missing_ids"] == 0
        (u,) = cleaned.attrs["yoto_clf_unreadable_tracks"]
        assert u["tag_id"] == PLACEHOLDER_TAG_ID_BASE and u["cells"] == 400
        col = cleaned[PLACEHOLDER_TAG_ID_BASE]
        assert (col[COL_ASS_TYPE] == ASS_TYPE_YOLO_INFERRED).sum() == 400
        assert col[list(CORNER_COLS)].isna().all().all()

    def test_nothing_without_a_missing_id(self) -> None:
        _c, ids, _m = clean_tracking_data(**{**self._inputs(), "nb_tags": 1})
        assert list(ids) == [1]
