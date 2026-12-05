"""Unit tests for per-tag crop video export (yoto.crops).

Clip segmentation, crop geometry and the manifest are exercised against
pre-decoded frames, so the bulk of the suite needs no ffmpeg.  The tests
that actually encode are marked ``slow``.
"""

from __future__ import annotations

import csv
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from yoto.constants import (
    ASS_TYPE_INTERPOLATED,
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
)
from yoto.crops import (
    DEFAULT_ANT_SIZE_MM,
    MANIFEST_COLUMNS,
    PARTS_SUBDIR,
    crop_centred,
    export_tag_crop_videos,
    rebuild_manifest,
    resolve_crop_size,
    tag_track,
)


def _frame_data(
    tracks: dict[int, list[tuple[float, float, int]]],
    *,
    attrs: dict | None = None,
) -> pd.DataFrame:
    """Build a clean-shaped DataFrame from per-tag (x, y, ass_type) rows."""
    n = len(next(iter(tracks.values())))
    cols = {}
    for tag_id, rows in tracks.items():
        cols[(tag_id, COL_CENTER_X)] = [r[0] for r in rows]
        cols[(tag_id, COL_CENTER_Y)] = [r[1] for r in rows]
        cols[(tag_id, COL_ASS_TYPE)] = [r[2] for r in rows]
    df = pd.DataFrame(cols, index=pd.RangeIndex(n, name="frame"))
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df.attrs.update(attrs or {})
    return df


def _track(n: int, *, x: float = 50.0, y: float = 50.0, ass: int = ASS_TYPE_ORIGINAL):
    return [(x, y, ass)] * n


# ---------------------------------------------------------------------------
# resolve_crop_size
# ---------------------------------------------------------------------------


class TestResolveCropSize:
    def test_uses_mm_per_px_when_present(self) -> None:
        # 3 mm animal at 0.05 mm/px = 60 px.
        df = _frame_data({1: _track(4)}, attrs={"yoto_mm_per_px": 0.05})
        assert resolve_crop_size(df) == 60

    def test_falls_back_to_measured_tag_side(self) -> None:
        # No scale, but a 20 px tag that is 0.4 mm wide -> 3/0.4 * 20 = 150.
        df = _frame_data({1: _track(4)}, attrs={"yoto_median_tag_side_px": 20.0})
        assert resolve_crop_size(df) == 150

    def test_result_is_always_even(self) -> None:
        # H.264 in YUV420 cannot encode an odd dimension.
        df = _frame_data({1: _track(4)}, attrs={"yoto_median_tag_side_px": 3.0})
        size = resolve_crop_size(df)  # 3 * 7.5 = 22.5 -> 23 -> 24
        assert size == 24
        assert size % 2 == 0

    def test_explicit_override_wins_and_is_evened(self) -> None:
        df = _frame_data({1: _track(4)}, attrs={"yoto_mm_per_px": 0.05})
        assert resolve_crop_size(df, crop_size_px=255) == 256

    def test_raises_without_any_scale(self) -> None:
        df = _frame_data({1: _track(4)})
        with pytest.raises(ValueError, match="neither 'yoto_mm_per_px'"):
            resolve_crop_size(df)

    def test_raises_on_nonfinite_scale(self) -> None:
        df = _frame_data({1: _track(4)}, attrs={"yoto_mm_per_px": float("nan")})
        with pytest.raises(ValueError, match="neither"):
            resolve_crop_size(df)

    def test_ant_size_scales_the_window(self) -> None:
        df = _frame_data({1: _track(4)}, attrs={"yoto_mm_per_px": 0.05})
        assert resolve_crop_size(df, ant_size_mm=6.0) == 120
        assert resolve_crop_size(df, ant_size_mm=DEFAULT_ANT_SIZE_MM) == 60


# ---------------------------------------------------------------------------
# crop_centred
# ---------------------------------------------------------------------------


class TestCropCentred:
    def test_interior_window_is_centred(self) -> None:
        frame = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
        out = crop_centred(frame, 50, 50, 10)
        assert out.shape == (10, 10, 3)
        np.testing.assert_array_equal(out, frame[45:55, 45:55])

    def test_edge_window_is_padded_not_shifted(self) -> None:
        # The tag must stay at the centre, so the missing half is black
        # rather than the window sliding back inside the frame.
        frame = np.full((100, 100, 3), 7, dtype=np.uint8)
        out = crop_centred(frame, 2, 50, 10)
        assert out.shape == (10, 10, 3)
        assert (out[:, :3] == 0).all()  # padded left of x=0
        assert (out[:, 3:] == 7).all()  # real pixels from x=0 on

    def test_window_entirely_outside_is_black(self) -> None:
        frame = np.full((100, 100, 3), 7, dtype=np.uint8)
        out = crop_centred(frame, -500, -500, 10)
        assert out.shape == (10, 10, 3)
        assert (out == 0).all()

    def test_bottom_right_corner(self) -> None:
        frame = np.full((100, 100, 3), 7, dtype=np.uint8)
        out = crop_centred(frame, 99, 99, 10)
        assert (out[6:, :] == 0).all()
        assert (out[:5, :5] == 7).all()


# ---------------------------------------------------------------------------
# tag_track
# ---------------------------------------------------------------------------


def _segs(df, tag_id: int = 1, **kwargs):
    """tag_track's segments, for tests that do not need the coordinates."""
    return tag_track(df, tag_id, **kwargs)[2]


class TestTagTrack:
    def test_one_unbroken_track_is_one_segment(self) -> None:
        df = _frame_data({1: _track(100)})
        assert _segs(df, min_segment_frames=10) == [(0, 99, 0, 0)]

    def test_a_gap_splits_the_track_in_two(self) -> None:
        rows = _track(50) + _track(10, ass=ASS_TYPE_NONE) + _track(40)
        df = _frame_data({1: rows})
        segs = _segs(df, min_segment_frames=10)
        # Two clips, and the gap frames belong to neither.
        assert [(s[0], s[1]) for s in segs] == [(0, 49), (60, 99)]

    def test_nan_coordinates_also_cut(self) -> None:
        rows = _track(30) + [(float("nan"), float("nan"), ASS_TYPE_ORIGINAL)] * 5
        rows += _track(30)
        df = _frame_data({1: rows})
        segs = _segs(df, min_segment_frames=10)
        assert [(s[0], s[1]) for s in segs] == [(0, 29), (35, 64)]

    def test_short_runs_are_dropped(self) -> None:
        rows = _track(5) + _track(10, ass=ASS_TYPE_NONE) + _track(80)
        df = _frame_data({1: rows})
        segs = _segs(df, min_segment_frames=64)
        # The 5-frame run cannot fill one 64-frame training window.
        assert [(s[0], s[1]) for s in segs] == [(15, 94)]

    def test_interpolated_frames_do_not_cut_but_are_counted(self) -> None:
        # An interpolated position is a usable window: the animal is there.
        rows = _track(40) + _track(20, ass=ASS_TYPE_INTERPOLATED) + _track(40)
        df = _frame_data({1: rows})
        segs = _segs(df, min_segment_frames=10)
        assert len(segs) == 1
        assert (segs[0][0], segs[0][1]) == (0, 99)
        assert segs[0][2] == 20  # n_interpolated

    def test_no_data_at_all_is_no_segments(self) -> None:
        df = _frame_data({1: _track(100, ass=ASS_TYPE_NONE)})
        assert _segs(df, min_segment_frames=10) == []

    def test_unknown_tag_is_no_segments(self) -> None:
        df = _frame_data({1: _track(100)})
        assert _segs(df, 99, min_segment_frames=10) == []

    def test_track_ending_at_the_last_frame_closes(self) -> None:
        # The run-length encoding must not drop a run that never ends.
        df = _frame_data({1: _track(10, ass=ASS_TYPE_NONE) + _track(90)})
        assert _segs(df, min_segment_frames=10) == [(10, 99, 0, 0)]

    def test_works_without_an_ass_type_column(self) -> None:
        # A raw pickle has no provenance column; finite coordinates decide.
        df = pd.DataFrame(
            {(1, COL_CENTER_X): [10.0] * 50, (1, COL_CENTER_Y): [10.0] * 50},
            index=pd.RangeIndex(50),
        )
        df.columns = pd.MultiIndex.from_tuples(df.columns)
        assert _segs(df, min_segment_frames=10) == [(0, 49, 0, 0)]

    def test_returned_coordinates_match_the_frame(self) -> None:
        df = _frame_data({1: _track(10, x=12.0, y=34.0)})
        xs, ys, _ = tag_track(df, 1, min_segment_frames=5)
        assert xs.tolist() == [12.0] * 10
        assert ys.tolist() == [34.0] * 10


# ---------------------------------------------------------------------------
# Gap bridging
# ---------------------------------------------------------------------------


def _gapped(before: int, gap: int, after: int, *, dx: float = 0.0, dy: float = 0.0):
    """A track that vanishes for *gap* frames and returns offset by (dx, dy)."""
    return (
        _track(before, x=100.0, y=100.0)
        + _track(gap, ass=ASS_TYPE_NONE)
        + _track(after, x=100.0 + dx, y=100.0 + dy)
    )


class TestBridging:
    def test_off_by_default(self) -> None:
        # The default must not quietly interpolate: a gap still cuts.
        df = _frame_data({1: _gapped(30, 10, 30)})
        assert len(_segs(df, min_segment_frames=10, crop_size=100)) == 2

    def test_return_well_inside_the_window_joins_the_clip(self) -> None:
        df = _frame_data({1: _gapped(30, 10, 30, dx=20.0)})
        segs = _segs(df, min_segment_frames=10, crop_size=100, bridge_fraction=0.75)
        assert segs == [(0, 69, 0, 10)]  # one clip, 10 frames bridged

    def test_return_near_the_border_still_cuts(self) -> None:
        # 45 px of a 100 px window is outside the middle three quarters.
        df = _frame_data({1: _gapped(30, 10, 30, dx=45.0)})
        segs = _segs(df, min_segment_frames=10, crop_size=100, bridge_fraction=0.75)
        assert [(s[0], s[1]) for s in segs] == [(0, 29), (40, 69)]

    def test_each_axis_is_tested(self) -> None:
        # Inside on x, outside on y: the animal left the window vertically.
        df = _frame_data({1: _gapped(30, 10, 30, dx=10.0, dy=45.0)})
        assert (
            len(_segs(df, min_segment_frames=10, crop_size=100, bridge_fraction=0.75))
            == 2
        )

    def test_the_fraction_sets_the_box(self) -> None:
        # 45 px passes once the whole window is accepted.
        df = _frame_data({1: _gapped(30, 10, 30, dx=45.0)})
        assert (
            len(_segs(df, min_segment_frames=10, crop_size=100, bridge_fraction=1.0))
            == 1
        )

    def test_bridged_positions_are_linear(self) -> None:
        df = _frame_data({1: _gapped(2, 3, 2, dx=20.0, dy=-8.0)})
        xs, ys, _ = tag_track(
            df, 1, min_segment_frames=1, crop_size=100, bridge_fraction=0.75
        )
        # Frames 2-4 sit evenly between frame 1 (100) and frame 5 (120).
        assert xs[2:5].tolist() == [105.0, 110.0, 115.0]
        assert ys[2:5].tolist() == [98.0, 96.0, 94.0]
        # The measured endpoints are untouched.
        assert (xs[1], xs[5]) == (100.0, 120.0)

    def test_two_short_runs_can_merge_into_an_exportable_one(self) -> None:
        # The length filter must run after bridging, or 40 + 40 frames of
        # the same animal are thrown away for being 64 frames apart.
        df = _frame_data({1: _gapped(40, 10, 40, dx=5.0)})
        segs = _segs(df, min_segment_frames=64, crop_size=100, bridge_fraction=0.75)
        assert segs == [(0, 89, 0, 10)]

    def test_successive_gaps_both_bridge(self) -> None:
        rows = (
            _track(20, x=100.0, y=100.0)
            + _track(5, ass=ASS_TYPE_NONE)
            + _track(20, x=110.0, y=100.0)
            + _track(5, ass=ASS_TYPE_NONE)
            + _track(20, x=120.0, y=100.0)
        )
        df = _frame_data({1: rows})
        segs = _segs(df, min_segment_frames=10, crop_size=100, bridge_fraction=0.75)
        assert segs == [(0, 69, 0, 10)]

    def test_a_long_gap_is_bridged_on_position_alone(self) -> None:
        # clean has already refused to interpolate this gap; the only
        # question here is whether the animal stayed in the window.
        df = _frame_data({1: _gapped(20, 500, 20, dx=5.0)})
        segs = _segs(df, min_segment_frames=10, crop_size=100, bridge_fraction=0.75)
        assert segs == [(0, 539, 0, 500)]


# ---------------------------------------------------------------------------
# export_tag_crop_videos
# ---------------------------------------------------------------------------


def _frames(n: int, size: int = 200, value: int = 9):
    for _ in range(n):
        yield np.full((size, size, 3), value, dtype=np.uint8)


def _read_manifest(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


ffmpeg_required = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="needs ffmpeg"
)


class TestExport:
    def test_refuses_when_nothing_is_long_enough(self, tmp_path) -> None:
        df = _frame_data({1: _track(10)}, attrs={"yoto_mm_per_px": 0.05})
        with pytest.raises(ValueError, match="consecutive tracked frames"):
            export_tag_crop_videos(
                "fake.mp4", df, [1], str(tmp_path), frames=_frames(10)
            )

    @ffmpeg_required
    @pytest.mark.slow
    def test_one_clip_per_gap_free_run(self, tmp_path) -> None:
        rows = _track(20) + _track(5, ass=ASS_TYPE_NONE) + _track(20)
        df = _frame_data({7: rows}, attrs={"yoto_mm_per_px": 0.1})
        manifest = export_tag_crop_videos(
            "rec/000003.mp4",
            df,
            [7],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(45),
        )

        entries = _read_manifest(manifest)
        assert [e["clip"] for e in entries] == [
            "tag0007__000003__f000000-000019.mp4",
            "tag0007__000003__f000025-000044.mp4",
        ]
        # Every exported frame is a real observation: 20 + 20, not 45.
        assert [e["n_frames"] for e in entries] == ["20", "20"]
        assert all(e["source_video"] == "000003.mp4" for e in entries)
        # The encoded file must really hold the frames the manifest claims,
        # since a frame-label toolkit requires one label per decoded frame.
        for entry in entries:
            cap = cv2.VideoCapture(str(tmp_path / "clips" / entry["clip"]))
            decoded = 0
            while cap.read()[0]:
                decoded += 1
            cap.release()
            assert decoded == int(entry["n_frames"])

    @ffmpeg_required
    @pytest.mark.slow
    def test_bridging_exports_one_clip_across_the_gap(self, tmp_path) -> None:
        rows = (
            _track(20, x=100.0, y=100.0)
            + _track(5, ass=ASS_TYPE_NONE)
            + _track(20, x=110.0, y=100.0)
        )
        df = _frame_data({7: rows}, attrs={"yoto_mm_per_px": 0.1})
        manifest = export_tag_crop_videos(
            "rec/000003.mp4",
            df,
            [7],
            str(tmp_path),
            min_segment_frames=10,
            bridge_fraction=0.75,
            fps=10.0,
            frames=_frames(45),
        )

        entries = _read_manifest(manifest)
        assert len(entries) == 1
        assert entries[0]["clip"] == "tag0007__000003__f000000-000044.mp4"
        # The gap's frames are in the clip now, and counted as bridged.
        assert entries[0]["n_frames"] == "45"
        assert entries[0]["n_bridged"] == "5"
        cap = cv2.VideoCapture(str(tmp_path / "clips" / entries[0]["clip"]))
        decoded = 0
        while cap.read()[0]:
            decoded += 1
        cap.release()
        assert decoded == 45

    @ffmpeg_required
    def test_decoding_stops_after_the_last_clip(self, tmp_path) -> None:
        # A tag tracked only at the start of a long video must not cost a
        # decode of the whole thing.
        rows = _track(20) + _track(180, ass=ASS_TYPE_NONE)
        df = _frame_data({1: rows}, attrs={"yoto_mm_per_px": 0.1})
        seen = 0

        def counted():
            nonlocal seen
            for frame in _frames(200):
                seen += 1
                yield frame

        export_tag_crop_videos(
            "fake.mp4",
            df,
            [1],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            frames=counted(),
        )
        assert seen == 20

    @ffmpeg_required
    def test_a_progress_bar_is_shown(self, tmp_path, capsys) -> None:
        # A sequential run has no status files; the only progress the user
        # sees is this bar, so its absence is silent.
        df = _frame_data({1: _track(30)}, attrs={"yoto_mm_per_px": 0.1})
        export_tag_crop_videos(
            "fake.mp4",
            df,
            [1],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(30),
        )
        assert "Cropping fake.mp4" in capsys.readouterr().err

    @ffmpeg_required
    def test_the_bar_is_silenced_for_parallel_workers(
        self, tmp_path, capsys, monkeypatch
    ) -> None:
        monkeypatch.setenv("YOTO_NO_PROGRESS", "1")
        df = _frame_data({1: _track(30)}, attrs={"yoto_mm_per_px": 0.1})
        export_tag_crop_videos(
            "fake.mp4",
            df,
            [1],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(30),
        )
        assert "Cropping" not in capsys.readouterr().err

    @ffmpeg_required
    def test_progress_is_published_for_a_parallel_run(
        self, tmp_path, monkeypatch
    ) -> None:
        # Without this a crops export shows as queued in progress.txt for
        # its whole run: it never enters the overlay render loop that
        # normally reports.
        status_dir = tmp_path / "status"
        status_dir.mkdir()
        monkeypatch.setenv("YOTO_STATUS_DIR", str(status_dir))
        df = _frame_data({1: _track(30)}, attrs={"yoto_mm_per_px": 0.1})
        export_tag_crop_videos(
            "fake.mp4",
            df,
            [1],
            str(tmp_path / "out"),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(30),
        )
        written = list(status_dir.glob("*.status"))
        assert len(written) == 1
        current, total = written[0].read_text().split("\t")[:2]
        assert (int(current), int(total)) == (30, 30)

    @ffmpeg_required
    @pytest.mark.slow
    def test_manifest_has_the_documented_columns(self, tmp_path) -> None:
        df = _frame_data({3: _track(30)}, attrs={"yoto_mm_per_px": 0.1})
        manifest = export_tag_crop_videos(
            "a.mp4",
            df,
            [3],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(30),
        )
        with open(manifest, newline="") as handle:
            assert next(csv.reader(handle)) == MANIFEST_COLUMNS

    @ffmpeg_required
    @pytest.mark.slow
    def test_clips_dir_holds_only_videos(self, tmp_path) -> None:
        # The clips folder is handed to tools that require a folder of
        # nothing but videos, so the manifest must sit outside it.
        df = _frame_data({3: _track(30)}, attrs={"yoto_mm_per_px": 0.1})
        export_tag_crop_videos(
            "a.mp4",
            df,
            [3],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(30),
        )
        assert all(p.suffix == ".mp4" for p in (tmp_path / "clips").iterdir())
        assert (tmp_path / "manifest.csv").exists()

    @ffmpeg_required
    @pytest.mark.slow
    def test_two_tags_share_one_decode_pass(self, tmp_path) -> None:
        df = _frame_data(
            {1: _track(30, x=40, y=40), 2: _track(30, x=160, y=160)},
            attrs={"yoto_mm_per_px": 0.1},
        )
        manifest = export_tag_crop_videos(
            "a.mp4",
            df,
            [1, 2],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(30),
        )
        entries = _read_manifest(manifest)
        assert sorted(e["tag_id"] for e in entries) == ["1", "2"]

    @ffmpeg_required
    @pytest.mark.slow
    def test_tag_ids_filter(self, tmp_path) -> None:
        df = _frame_data({1: _track(30), 2: _track(30)}, attrs={"yoto_mm_per_px": 0.1})
        manifest = export_tag_crop_videos(
            "a.mp4",
            df,
            [1, 2],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            tag_ids={2},
            frames=_frames(30),
        )
        assert [e["tag_id"] for e in _read_manifest(manifest)] == ["2"]

    @ffmpeg_required
    @pytest.mark.slow
    def test_second_video_appends_to_the_same_manifest(self, tmp_path) -> None:
        # A recording's chunks must build one index, not overwrite it.
        df = _frame_data({1: _track(30)}, attrs={"yoto_mm_per_px": 0.1})
        for name in ("000000.mp4", "000001.mp4"):
            export_tag_crop_videos(
                name,
                df,
                [1],
                str(tmp_path),
                min_segment_frames=10,
                fps=10.0,
                frames=_frames(30),
            )
        entries = _read_manifest(tmp_path / "manifest.csv")
        assert [e["source_video"] for e in entries] == [
            "000000.mp4",
            "000001.mp4",
        ]

    @ffmpeg_required
    @pytest.mark.slow
    def test_source_shorter_than_the_track_keeps_what_was_written(
        self, tmp_path
    ) -> None:
        df = _frame_data({1: _track(100)}, attrs={"yoto_mm_per_px": 0.1})
        manifest = export_tag_crop_videos(
            "a.mp4",
            df,
            [1],
            str(tmp_path),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(40),  # video ends early
        )
        entry = _read_manifest(manifest)[0]
        assert entry["n_frames"] == "40"
        assert entry["end_frame"] == "39"


# ---------------------------------------------------------------------------
# Re-running an export
# ---------------------------------------------------------------------------


class TestIdempotence:
    """A second export of the same video must replace its output.

    Appending duplicated a video's rows whenever a run was interrupted
    and restarted, and left the clips of the first attempt behind as
    orphans -- which matters because a frame-label toolkit is pointed at
    the clips folder, not at the manifest.
    """

    def _export(self, out_dir, df, video="rec/000003.mp4", **kw):
        return export_tag_crop_videos(
            video,
            df,
            list({c[0] for c in df.columns}),
            str(out_dir),
            min_segment_frames=10,
            fps=10.0,
            frames=_frames(45),
            **kw,
        )

    @ffmpeg_required
    @pytest.mark.slow
    def test_re_export_does_not_duplicate_rows(self, tmp_path) -> None:
        df = _frame_data({7: _track(45)}, attrs={"yoto_mm_per_px": 0.1})
        self._export(tmp_path, df)
        manifest = self._export(tmp_path, df)
        entries = _read_manifest(manifest)
        assert len(entries) == 1
        assert len({e["clip"] for e in entries}) == 1

    @ffmpeg_required
    @pytest.mark.slow
    def test_re_export_removes_the_previous_clips(self, tmp_path) -> None:
        # Fewer clips the second time: the extra file must not survive.
        rows = _track(20) + _track(5, ass=ASS_TYPE_NONE) + _track(20)
        self._export(tmp_path, _frame_data({7: rows}, attrs={"yoto_mm_per_px": 0.1}))
        assert len(list((tmp_path / "clips").glob("*.mp4"))) == 2

        self._export(
            tmp_path, _frame_data({7: _track(45)}, attrs={"yoto_mm_per_px": 0.1})
        )
        on_disk = {p.name for p in (tmp_path / "clips").glob("*.mp4")}
        assert on_disk == {"tag0007__000003__f000000-000044.mp4"}
        assert {e["clip"] for e in _read_manifest(tmp_path / "manifest.csv")} == on_disk

    @ffmpeg_required
    @pytest.mark.slow
    def test_a_sibling_videos_clips_are_untouched(self, tmp_path) -> None:
        df = _frame_data({7: _track(45)}, attrs={"yoto_mm_per_px": 0.1})
        self._export(tmp_path, df, video="rec/000003.mp4")
        self._export(tmp_path, df, video="rec/000004.mp4")
        self._export(tmp_path, df, video="rec/000003.mp4")  # re-run one
        entries = _read_manifest(tmp_path / "manifest.csv")
        assert sorted(e["source_video"] for e in entries) == [
            "000003.mp4",
            "000004.mp4",
        ]
        assert len(list((tmp_path / "clips").glob("*.mp4"))) == 2

    def test_rebuild_keeps_rows_of_a_video_with_no_part(self, tmp_path) -> None:
        # An index written before per-video parts existed must survive a
        # rebuild, or re-exporting one video would drop all the others.
        legacy = (
            ",".join(MANIFEST_COLUMNS)
            + "\n"
            + "tag0001__000009__f000000-000099.mp4,1,000009.mp4,0,99,100,0,0,90\n"
        )
        (tmp_path / "manifest.csv").write_text(legacy)
        rebuild_manifest(str(tmp_path))
        entries = _read_manifest(tmp_path / "manifest.csv")
        assert [e["source_video"] for e in entries] == ["000009.mp4"]

    def test_a_part_wins_over_stale_legacy_rows(self, tmp_path) -> None:
        # Same video in both places: the part is the current truth, so
        # the old monolithic rows for it must not come back.
        legacy = (
            ",".join(MANIFEST_COLUMNS)
            + "\n"
            + "tag0001__000009__f000000-000099.mp4,1,000009.mp4,0,99,100,0,0,90\n"
        )
        (tmp_path / "manifest.csv").write_text(legacy)
        parts = tmp_path / PARTS_SUBDIR
        parts.mkdir()
        (parts / "000009.csv").write_text(
            ",".join(MANIFEST_COLUMNS)
            + "\n"
            + "tag0001__000009__f000000-000049.mp4,1,000009.mp4,0,49,50,0,0,90\n"
        )
        rebuild_manifest(str(tmp_path))
        entries = _read_manifest(tmp_path / "manifest.csv")
        assert [e["clip"] for e in entries] == ["tag0001__000009__f000000-000049.mp4"]

    def test_the_duplicates_an_old_export_left_are_collapsed(self, tmp_path) -> None:
        row = "tag0001__000009__f000000-000099.mp4,1,000009.mp4,0,99,100,0,0,90\n"
        (tmp_path / "manifest.csv").write_text(
            ",".join(MANIFEST_COLUMNS) + "\n" + row + row
        )
        rebuild_manifest(str(tmp_path))
        assert len(_read_manifest(tmp_path / "manifest.csv")) == 1
