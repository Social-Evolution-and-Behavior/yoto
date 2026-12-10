"""Unit tests for yoto.cli."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from yoto.cli import (
    TRACKING_DIR,
    TRACKING_SUBDIRS,
    _build_worker_cmd,
    _find_pickle_for_video,
    _format_duration,
    _recording_dir_for_pickle,
    _recording_dir_for_video,
    _resolve_pickle_paths,
    _resolve_video_paths,
    _run_build_testset,
    _tracking_layout,
    main,
)


class TestCLI:
    """Tests for the CLI entry point."""

    def test_no_args_prints_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc_info:
            with patch("sys.argv", ["yoto"]):
                main()
        assert exc_info.value.code == 1

    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc_info:
            with patch("sys.argv", ["yoto", "--version"]):
                main()
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        from yoto import __version__

        assert __version__ in captured.out

    def test_detect_subcommand_requires_video(self) -> None:
        with pytest.raises(SystemExit):
            with patch("sys.argv", ["yoto", "detect"]):
                main()

    def test_clean_subcommand_requires_input(self) -> None:
        with pytest.raises(SystemExit):
            with patch("sys.argv", ["yoto", "clean"]):
                main()

    def test_render_subcommand_requires_video(self) -> None:
        with pytest.raises(SystemExit):
            with patch("sys.argv", ["yoto", "render"]):
                main()


class TestResolveVideoPaths:
    """Tests for _resolve_video_paths."""

    def test_single_file(self, tmp_path: object) -> None:
        p = tmp_path / "video.mp4"  # type: ignore[operator]
        p.touch()
        assert _resolve_video_paths(str(p)) == [str(p)]

    def test_directory_with_videos(self, tmp_path: object) -> None:
        d = tmp_path  # type: ignore[assignment]
        (d / "000000.mp4").touch()
        (d / "000001.mp4").touch()
        (d / "data.pkl").touch()  # not a video
        result = _resolve_video_paths(str(d))
        assert len(result) == 2
        assert all(r.endswith(".mp4") for r in result)

    def test_directory_with_subfolders(self, tmp_path: object) -> None:
        d = tmp_path  # type: ignore[assignment]
        sub1 = d / "rec1"
        sub1.mkdir()
        (sub1 / "000000.mp4").touch()
        sub2 = d / "rec2"
        sub2.mkdir()
        (sub2 / "000000.mp4").touch()
        (sub2 / "000001.avi").touch()
        result = _resolve_video_paths(str(d))
        assert len(result) == 3

    def test_nonexistent_path_passes_through(self) -> None:
        result = _resolve_video_paths("/nonexistent/video.mp4")
        assert result == ["/nonexistent/video.mp4"]

    def test_empty_directory(self, tmp_path: object) -> None:
        result = _resolve_video_paths(str(tmp_path))
        assert result == []


class TestBuildWorkerCmd:
    """Tests for _build_worker_cmd (the per-video command that GNU parallel runs)."""

    def _make_args(self, **overrides: object) -> object:
        import argparse

        defaults = {
            "output_dir": None,
            "yoloweights": "detect14.pt",
            "dataname": "_apriltagDetect14",
            "use_nvdec": True,
            "debug": False,
            "save_yolo": True,
            "save_quads": False,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_minimal(self) -> None:
        args = self._make_args()
        cmd = _build_worker_cmd("/vids/a.mp4", args)  # type: ignore[arg-type]
        assert "detect" in cmd
        assert "/vids/a.mp4" in cmd
        assert "--yoloweights" in cmd
        # --use-nvdec is always forwarded with its bool value.
        assert "--use-nvdec" in cmd
        assert cmd[cmd.index("--use-nvdec") + 1] == "True"
        assert "--debug" not in cmd

    def test_use_nvdec_false_and_debug_forwarded(self) -> None:
        args = self._make_args(use_nvdec=False, debug=True)
        cmd = _build_worker_cmd("/vids/a.mp4", args)  # type: ignore[arg-type]
        assert "--use-nvdec" in cmd
        assert cmd[cmd.index("--use-nvdec") + 1] == "False"
        assert "--debug" in cmd

    def test_output_dir_forwarded(self) -> None:
        args = self._make_args(output_dir="/out")
        cmd = _build_worker_cmd("/vids/a.mp4", args)  # type: ignore[arg-type]
        # positional video then positional output_dir
        i_video = cmd.index("/vids/a.mp4")
        assert cmd[i_video + 1] == "/out"


class TestResolvePicklePaths:
    """Tests for _resolve_pickle_paths."""

    def test_single_file(self, tmp_path: object) -> None:
        p = tmp_path / "raw.pkl"  # type: ignore[operator]
        p.touch()
        assert _resolve_pickle_paths(str(p)) == [str(p)]

    def test_directory_filters_clean_suffix(self, tmp_path: object) -> None:
        d = tmp_path  # type: ignore[assignment]
        (d / "000000_apriltagDetect14.pkl").touch()
        (d / "000001_apriltagDetect14.pkl").touch()
        (d / "000000_apriltagDetect14_clean.pkl").touch()  # should be skipped
        (d / "notes.txt").touch()  # not a pickle
        result = _resolve_pickle_paths(str(d))
        assert len(result) == 2
        assert all(not r.endswith("_clean.pkl") for r in result)

    def test_directory_with_subfolders(self, tmp_path: object) -> None:
        d = tmp_path  # type: ignore[assignment]
        sub1 = d / "rec1"
        sub1.mkdir()
        (sub1 / "raw1.pkl").touch()
        sub2 = d / "rec2"
        sub2.mkdir()
        (sub2 / "raw2.pkl").touch()
        (sub2 / "raw2_clean.pkl").touch()  # skipped
        result = _resolve_pickle_paths(str(d))
        assert len(result) == 2

    def test_empty_directory(self, tmp_path: object) -> None:
        assert _resolve_pickle_paths(str(tmp_path)) == []

    def test_prefers_tracking_raw_data(self, tmp_path: object) -> None:
        rec = tmp_path  # type: ignore[assignment]
        # Also place a stray pkl at the recording root — should be ignored
        # because tracking/raw_data/ exists.
        (rec / "stray.pkl").touch()
        raw_dir = rec / TRACKING_DIR / "raw_data"
        raw_dir.mkdir(parents=True)
        (raw_dir / "000000_apriltagDetect14.pkl").touch()
        (raw_dir / "000001_apriltagDetect14.pkl").touch()
        result = _resolve_pickle_paths(str(rec))
        assert len(result) == 2
        assert all(TRACKING_DIR in r for r in result)


class TestTrackingLayout:
    """Tests for _tracking_layout."""

    def test_returns_four_subdirs(self, tmp_path: object) -> None:
        layout = _tracking_layout(str(tmp_path))  # type: ignore[arg-type]
        assert set(layout.keys()) == set(TRACKING_SUBDIRS.keys())
        for name, path in layout.items():
            assert path.endswith(os.path.join(TRACKING_DIR, TRACKING_SUBDIRS[name]))

    def test_paths_not_created(self, tmp_path: object) -> None:
        layout = _tracking_layout(str(tmp_path))  # type: ignore[arg-type]
        for p in layout.values():
            assert not os.path.exists(p)


class TestRecordingDirForVideo:
    """Tests for _recording_dir_for_video."""

    def test_returns_parent(self, tmp_path: object) -> None:
        v = tmp_path / "000000.mp4"  # type: ignore[operator]
        v.touch()
        assert _recording_dir_for_video(str(v)) == os.path.abspath(str(tmp_path))


class TestRecordingDirForPickle:
    """Tests for _recording_dir_for_pickle."""

    def test_pickle_inside_tracking_raw(self, tmp_path: object) -> None:
        rec = tmp_path  # type: ignore[assignment]
        raw = rec / TRACKING_DIR / "raw_data"
        raw.mkdir(parents=True)
        pkl = raw / "000000_apriltagDetect14.pkl"
        pkl.touch()
        assert _recording_dir_for_pickle(str(pkl)) == os.path.abspath(str(rec))

    def test_pickle_inside_tracking_clean(self, tmp_path: object) -> None:
        rec = tmp_path  # type: ignore[assignment]
        clean = rec / TRACKING_DIR / "clean_data"
        clean.mkdir(parents=True)
        pkl = clean / "000000_apriltagDetect14_clean.pkl"
        pkl.touch()
        assert _recording_dir_for_pickle(str(pkl)) == os.path.abspath(str(rec))

    def test_pickle_next_to_video(self, tmp_path: object) -> None:
        pkl = tmp_path / "000000_apriltagDetect14.pkl"  # type: ignore[operator]
        pkl.touch()
        assert _recording_dir_for_pickle(str(pkl)) == os.path.abspath(
            str(tmp_path)
        )  # type: ignore[arg-type]


class TestFindPickleForVideo:
    """Tests for _find_pickle_for_video."""

    def test_prefers_clean_over_raw(self, tmp_path: object) -> None:
        rec = tmp_path  # type: ignore[assignment]
        video = rec / "000000.mp4"
        video.touch()
        raw_dir = rec / TRACKING_DIR / "raw_data"
        raw_dir.mkdir(parents=True)
        (raw_dir / "000000_apriltagDetect14.pkl").touch()
        clean_dir = rec / TRACKING_DIR / "clean_data"
        clean_dir.mkdir(parents=True)
        clean_pkl = clean_dir / "000000_apriltagDetect14_clean.pkl"
        clean_pkl.touch()
        assert _find_pickle_for_video(str(video), "_apriltagDetect14") == str(clean_pkl)

    def test_falls_back_to_raw(self, tmp_path: object) -> None:
        rec = tmp_path  # type: ignore[assignment]
        video = rec / "000000.mp4"
        video.touch()
        raw_dir = rec / TRACKING_DIR / "raw_data"
        raw_dir.mkdir(parents=True)
        raw_pkl = raw_dir / "000000_apriltagDetect14.pkl"
        raw_pkl.touch()
        assert _find_pickle_for_video(str(video), "_apriltagDetect14") == str(raw_pkl)

    def test_falls_back_to_legacy(self, tmp_path: object) -> None:
        rec = tmp_path  # type: ignore[assignment]
        video = rec / "000000.mp4"
        video.touch()
        legacy = rec / "000000_apriltagDetect14.pkl"
        legacy.touch()
        assert _find_pickle_for_video(str(video), "_apriltagDetect14") == str(legacy)

    def test_returns_none_if_nothing_found(self, tmp_path: object) -> None:
        video = tmp_path / "000000.mp4"  # type: ignore[operator]
        video.touch()
        assert _find_pickle_for_video(str(video), "_apriltagDetect14") is None


class TestFormatDuration:
    """Tests for _format_duration."""

    def test_sub_minute(self) -> None:
        assert _format_duration(3.5) == "3.5s"
        assert _format_duration(59.9) == "59.9s"

    def test_minutes(self) -> None:
        assert _format_duration(60.0) == "1m 00s"
        assert _format_duration(125.0) == "2m 05s"

    def test_hours(self) -> None:
        assert _format_duration(3600.0) == "1h 00m 00s"
        assert _format_duration(3665.0) == "1h 01m 05s"


class TestBuildTestsetVideoNb:
    """--video-nb must select videos before ground truth is looked up.

    The lookup fails the whole command on the first video with no pickle, so
    filtering afterwards refused a selection whose own pickles were present.
    """

    N_VIDEOS = 40
    SELECTED = (38, 39)

    def _make_recording(self, tmp_path, with_sidecars=SELECTED):
        rec = tmp_path / "rec"
        rec.mkdir()
        for i in range(self.N_VIDEOS):
            (rec / f"{i:06d}.mp4").touch()
        raw = rec / TRACKING_DIR / "raw_data"
        raw.mkdir(parents=True)
        for i in with_sidecars:
            (raw / f"{i:06d}_New_v0.11_yolo.pkl.zst").touch()
        return rec

    def _make_args(self, rec, out_dir, **overrides):
        import argparse

        defaults = {
            "videos": [str(rec)],
            "pickles": None,
            "dataname": "New_v0.11",
            "gt_source": "auto",
            "video_nb": "38-39",
            "parallel": None,
            "out_dir": str(out_dir),
            "yoloweights": "detect14.pt",
            "sample_per_video": 5,
            "top_n": 100,
            "min_detection_frac": 0.0,
            "pad_ratio": 0.34,
            "conf_thresh": 0.25,
            "batch_size": 8,
            "sample_strategy": "top",
            "force": False,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def _run(self, args):
        """Run the handler with build_testset stubbed; return its call args."""
        calls: list[tuple[str, str, str]] = []

        def _record(video, pickle, out_dir, weights, **kwargs):
            calls.append((video, pickle, kwargs["gt_source"]))

        with patch("yoto.tuning.build_testset", _record):
            _run_build_testset(args)  # type: ignore[arg-type]
        return calls

    def test_selected_videos_build_when_others_lack_pickles(self, tmp_path) -> None:
        # Only 38 and 39 have sidecars; 0-37 have none.  Before the fix this
        # raised SystemExit naming 000000.mp4, a video the user never asked for.
        rec = self._make_recording(tmp_path)
        calls = self._run(self._make_args(rec, tmp_path / "out"))

        assert [os.path.basename(c[0]) for c in calls] == [
            "000038.mp4",
            "000039.mp4",
        ]
        # Each selected video is paired with its own sidecar, in yolo mode.
        assert [os.path.basename(c[1]) for c in calls] == [
            "000038_New_v0.11_yolo.pkl.zst",
            "000039_New_v0.11_yolo.pkl.zst",
        ]
        assert {c[2] for c in calls} == {"yolo"}

    def test_still_fails_when_a_selected_video_lacks_a_pickle(self, tmp_path) -> None:
        # The error must survive for videos that ARE selected — 39 has no
        # sidecar here, so the command has nothing to build from.
        rec = self._make_recording(tmp_path, with_sidecars=(38,))
        with pytest.raises(SystemExit) as excinfo:
            self._run(self._make_args(rec, tmp_path / "out"))
        assert "000039.mp4" in str(excinfo.value)

    def test_explicit_pickles_stay_paired_with_their_videos(self, tmp_path) -> None:
        # --pickles counts against the FULL resolved list, so it must be
        # sliced by the same indices or every video gets the wrong pickle.
        rec = self._make_recording(tmp_path, with_sidecars=())
        pickles = [f"/gt/{i:06d}_clean.pkl.zst" for i in range(self.N_VIDEOS)]
        calls = self._run(self._make_args(rec, tmp_path / "out", pickles=pickles))

        assert [c[1] for c in calls] == [
            "/gt/000038_clean.pkl.zst",
            "/gt/000039_clean.pkl.zst",
        ]
        assert {c[2] for c in calls} == {"clean"}

    def test_bad_spec_is_rejected_before_any_lookup(self, tmp_path) -> None:
        rec = self._make_recording(tmp_path, with_sidecars=())
        with pytest.raises(SystemExit) as excinfo:
            self._run(self._make_args(rec, tmp_path / "out", video_nb="99"))
        assert "out of range" in str(excinfo.value)


class TestRenderSkipsUntrackedVideos:
    """render works from the tracking that exists, the way clean does.

    A recording is routinely tracked in part -- a subset of its chunks
    detected, or a run still in progress -- and walking every video only
    to report a missing pickle per video buries the ones that did work.
    """

    FIRST, LAST = 20, 50
    TRACKED = (41, 42, 43)

    def _make_recording(self, tmp_path, tracked=TRACKED):
        rec = tmp_path / "rec"
        rec.mkdir()
        for i in range(self.FIRST, self.LAST):
            (rec / f"{i:06d}.mp4").touch()
        clean = rec / TRACKING_DIR / TRACKING_SUBDIRS["clean_data"]
        clean.mkdir(parents=True)
        for i in tracked:
            (clean / f"{i:06d}_New_v1.0.1_clean.pkl.zst").touch()
        return rec

    def _render(self, rec, *extra):
        argv = ["yoto", "render", str(rec), "--dataname", "New_v1.0.1", *extra]
        with patch("yoto.cli._render_single_video") as stub:
            stub.side_effect = lambda **kw: (kw["vpath"], None)
            with patch("sys.argv", argv):
                main()
        return [c.kwargs["vpath"] for c in stub.call_args_list]

    def test_only_videos_with_a_pickle_are_rendered(self, tmp_path) -> None:
        rec = self._make_recording(tmp_path)
        rendered = self._render(rec)
        assert [os.path.basename(v) for v in rendered] == [
            f"{i:06d}.mp4" for i in self.TRACKED
        ]

    def test_the_skip_is_reported(
        self, tmp_path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rec = self._make_recording(tmp_path)
        self._render(rec)
        out = capsys.readouterr().out
        n_skipped = (self.LAST - self.FIRST) - len(self.TRACKED)
        assert f"Skipping {n_skipped} video(s)" in out

    def test_a_fully_tracked_recording_reports_no_skip(self, tmp_path) -> None:
        rec = self._make_recording(tmp_path, tracked=range(self.FIRST, self.LAST))
        rendered = self._render(rec)
        assert len(rendered) == self.LAST - self.FIRST

    def test_nothing_tracked_exits_without_rendering(self, tmp_path) -> None:
        rec = self._make_recording(tmp_path, tracked=())
        with pytest.raises(SystemExit) as exc:
            self._render(rec)
        assert exc.value.code == 1

    def test_raw_mode_looks_for_raw_pickles_only(self, tmp_path) -> None:
        # A clean pickle must not qualify a video for --raw, which reads
        # the un-interpolated detections.
        rec = self._make_recording(tmp_path)
        raw = rec / TRACKING_DIR / TRACKING_SUBDIRS["raw_data"]
        raw.mkdir(parents=True)
        (raw / "000045_New_v1.0.1.pkl.zst").touch()
        rendered = self._render(rec, "--raw")
        assert [os.path.basename(v) for v in rendered] == ["000045.mp4"]

    def test_explicit_pkl_bypasses_the_filter(self, tmp_path) -> None:
        # --pkl names the pickle outright, so the lookup never runs.
        rec = self._make_recording(tmp_path, tracked=())
        pkl = tmp_path / "elsewhere.pkl.zst"
        pkl.touch()
        rendered = self._render(rec, "--video-nb", "0", "--pkl", str(pkl))
        assert [os.path.basename(v) for v in rendered] == ["000020.mp4"]


class TestParallelCropManifestRebuild:
    """The crop index is rebuilt once after a parallel render, and only there.

    Workers each rebuild the index after writing their own part, so two
    finishing at once can leave the last rebuild one part short.  The
    authoritative pass belongs to the command that writes crops --
    `detect` has no --crops flag, and reaching for one there crashes a
    run whose real work had already finished.
    """

    def _make_recording(self, tmp_path, *, tracked=(41, 42)):
        rec = tmp_path / "rec"
        rec.mkdir()
        for i in tracked:
            (rec / f"{i:06d}.mp4").touch()
        clean = rec / TRACKING_DIR / TRACKING_SUBDIRS["clean_data"]
        clean.mkdir(parents=True)
        for i in tracked:
            (clean / f"{i:06d}_New_v1.0.1_clean.pkl.zst").touch()
        return rec

    def _run(self, argv):
        with patch("yoto.cli._run_parallel_gnu") as gnu:
            gnu.side_effect = lambda **kw: (
                [(v, None) for v in kw["video_paths"]],
                {},
                1.0,
            )
            with patch("yoto.crops.rebuild_manifest") as rebuild:
                with patch("sys.argv", argv):
                    main()
        return [c.args[0] for c in rebuild.call_args_list]

    def test_parallel_detect_does_not_reach_for_a_crops_flag(self, tmp_path) -> None:
        rec = self._make_recording(tmp_path)
        argv = [
            "yoto",
            "detect",
            str(rec),
            "--dataname",
            "New_v1.0.1",
            "--parallel",
            "2",
        ]
        assert self._run(argv) == []

    def test_parallel_render_rebuilds_each_crop_index_once(self, tmp_path) -> None:
        rec = self._make_recording(tmp_path)
        out_dir = rec / TRACKING_DIR / TRACKING_SUBDIRS["crop_video"] / "New_v1.0.1"
        out_dir.mkdir(parents=True)
        argv = [
            "yoto",
            "render",
            str(rec),
            "--dataname",
            "New_v1.0.1",
            "--parallel",
            "2",
            "--crops",
        ]
        # Both videos share one output directory: one rebuild, not two.
        assert self._run(argv) == [str(out_dir)]

    def test_a_parallel_render_without_crops_rebuilds_nothing(self, tmp_path) -> None:
        rec = self._make_recording(tmp_path)
        argv = [
            "yoto",
            "render",
            str(rec),
            "--dataname",
            "New_v1.0.1",
            "--parallel",
            "2",
        ]
        assert self._run(argv) == []


def _train_classifier_args(*argv: str):
    import argparse

    from yoto import cli

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    cli._add_train_parser(sub)
    return parser.parse_args(["train", "train-classifier", *argv])


def test_train_classifier_defaults() -> None:
    a = _train_classifier_args("/rec")
    assert a.stages == "pool,train,calibrate"
    assert a.epochs == 40 and a.seeds == "101" and a.arch == "stn-bitcnn"
    assert a.pool_size == 900_000 and a.negative_frac == 0.08
    assert a.overwrite is False and a.reference_clean is None


def test_train_classifier_rejects_an_unknown_stage(capsys) -> None:
    from yoto import cli

    a = _train_classifier_args("/rec", "--stages", "pool,fit")
    with pytest.raises(SystemExit):
        cli._run_train_classifier(a)
    assert "unknown stage" in capsys.readouterr().out


def test_train_stage_alone_without_a_pool_says_what_to_run(tmp_path, capsys) -> None:
    from yoto import cli

    a = _train_classifier_args(
        str(tmp_path),
        "--stages",
        "train",
        "--out-dir",
        str(tmp_path / "o"),
        "--device",
        "cpu",
    )
    with pytest.raises(SystemExit):
        cli._run_train_classifier(a)
    assert "run with --stages pool" in capsys.readouterr().out


def test_train_classifier_dataname_defaults_like_every_command() -> None:
    a = _train_classifier_args("/rec")
    assert a.dataname == "_apriltagDetect14"


def test_calibrate_needs_a_dataname(tmp_path, capsys) -> None:
    from yoto import cli

    a = _train_classifier_args(
        str(tmp_path),
        "--stages",
        "calibrate",
        "--out-dir",
        str(tmp_path / "o"),
        "--dataname",
        "",
    )
    with pytest.raises(SystemExit):
        cli._run_train_classifier(a)
    assert "--dataname" in capsys.readouterr().out


def test_train_classifier_turns_on_progress_logging(monkeypatch) -> None:
    from yoto import cli

    called: list[bool] = []
    monkeypatch.setattr(
        cli, "_configure_logging", lambda debug=False: called.append(debug)
    )
    a = _train_classifier_args("/rec", "--stages", "fit")
    with pytest.raises(SystemExit):
        cli._run_train_classifier(a)
    assert called == [False]


@pytest.mark.parametrize(
    "argv",
    [
        ["detect"],
        ["clean"],
        ["render"],
        ["train"],
        *[
            ["train", t]
            for t in (
                "build-testset",
                "subsample-testset",
                "optimize-preset",
                "compare-presets",
                "build-yolo-dataset",
                "build-crop-dataset",
                "train-classifier",
            )
        ],
    ],
)
def test_every_help_page_renders(monkeypatch, capsys, argv) -> None:
    # argparse %-formats help text, so a bare "%" (as in "12% of") crashes
    # --help instead of printing it.
    from yoto import cli

    monkeypatch.setattr("sys.argv", ["yoto", *argv, "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


def _clean_args(*argv: str):
    import argparse

    from yoto import cli

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    cli._add_clean_parser(sub)
    return parser.parse_args(["clean", "/x.pkl", *argv])


def test_clean_mode_defaults_to_default() -> None:
    a = _clean_args()
    assert a.clean_mode == "default"
    assert a.use_classifier is True
    assert a.clf_long_gaps is None


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], []),
        (["--tag-size-multiplier", "10"], ["--tag-size-multiplier"]),
        (["--clf-verify", "True"], ["--clf-verify"]),
        (["--clean-mode", "prototype", "--tag-size-multiplier", "10"], []),
        (["--clean-mode", "prototype", "--clf-verify", "True"], []),
        (["--clean-mode", "legacy", "--tag-size-multiplier", "10"], []),
        (["--clean-mode", "legacy", "--clf-long-gaps", "True"], ["--clf-long-gaps"]),
        (["--clf-long-gaps", "False"], []),
    ],
)
def test_clean_mode_conflicts(argv, expected) -> None:
    from yoto import cli

    assert cli._clean_mode_conflicts(_clean_args(*argv)) == expected


def test_clean_refuses_a_flag_its_mode_ignores(capsys) -> None:
    from yoto import cli

    with pytest.raises(SystemExit):
        cli._run_clean(_clean_args("--tag-size-multiplier", "10"))
    out = capsys.readouterr().out
    assert "--clean-mode default does not use --tag-size-multiplier" in out


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], 10),
        (["--clean-mode", "prototype"], 5),
        (["--clean-mode", "legacy"], 5),
        (["--interp-limit", "7"], 7),
        (["--clean-mode", "legacy", "--interp-limit", "7"], 7),
    ],
)
def test_interp_limit_default_depends_on_the_mode(
    tmp_path, monkeypatch, argv, expected
) -> None:
    from yoto import cli

    seen = {}

    def fake(**kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(cli, "_clean_one_pickle", fake)
    pkl = tmp_path / "000000_x.pkl"
    pkl.write_bytes(b"")
    args = _clean_args(*argv)
    args.input_pkl = str(pkl)
    with pytest.raises(RuntimeError):
        cli._run_clean(args)
    assert seen["interp_limit"] == expected


def _write_recording(tmp_path):
    """A raw pickle and its _yolo sidecar: one tag walking right, a 10-frame
    gap covered by undecoded YOLO boxes."""
    import pandas as pd

    rows, boxes = [], []
    for f in range(200):
        x, y = 100.0 + 2.0 * f, 300.0
        if 50 <= f < 60:
            boxes.append(
                {
                    "frame": f,
                    "center_x": x,
                    "center_y": y,
                    "decoded": False,
                    "tag_id": -1,
                }
            )
            continue
        h = 5.0
        rows.append(
            {
                "frame": f,
                "tag_id": 7,
                "center_x": x,
                "center_y": y,
                "c0x": x - h,
                "c0y": y + h,
                "c1x": x + h,
                "c1y": y + h,
                "c2x": x + h,
                "c2y": y - h,
                "c3x": x - h,
                "c3y": y - h,
            }
        )
        boxes.append(
            {"frame": f, "center_x": x, "center_y": y, "decoded": True, "tag_id": 7}
        )
    raw_dir = tmp_path / "rec" / "tracking" / "raw_data"
    raw_dir.mkdir(parents=True)
    raw = raw_dir / "000000_t.pkl.zst"
    pd.DataFrame(rows).set_index("frame").to_pickle(raw)
    pd.DataFrame(boxes).set_index("frame").to_pickle(raw_dir / "000000_t_yolo.pkl.zst")
    return raw


@pytest.mark.parametrize("mode", ["default", "prototype", "legacy"])
def test_clean_one_pickle_runs_every_mode(tmp_path, mode, capsys) -> None:
    import pandas as pd

    from yoto import cli

    raw = _write_recording(tmp_path)
    out = tmp_path / f"out_{mode}.pkl.zst"
    path, err = cli._clean_one_pickle(
        pkl_path=str(raw),
        output_path=str(out),
        min_detections=None,
        min_detection_frac=0.005,
        nb_tags=None,
        interp_limit=5,
        max_jump=100.0,
        clean_mode=mode,
    )
    assert err is None, err
    cleaned = pd.read_pickle(out)
    assert cleaned.attrs["yoto_clean_mode"] == mode
    assert (cleaned[(7, "ass_type")].loc[50:59] == 3).all()  # YOLO-filled
    assert f"clean mode: {mode}" in capsys.readouterr().out
    if mode == "default":
        assert (7, "heading") in cleaned.columns
