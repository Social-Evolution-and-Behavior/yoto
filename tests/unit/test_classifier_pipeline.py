"""Unit tests for yoto.tuning.classifier_pipeline (CPU, synthetic data)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from yoto.constants import ASS_TYPE_ORIGINAL, ASS_TYPE_YOLO_INFERRED

from yoto.tuning import classifier_pipeline as cp
from yoto.tuning import synth_crops as sc


def _manifests(root: Path, videos: list[str], **over: dict[str, Any]) -> Path:
    for v in videos:
        d = root / v
        d.mkdir(parents=True)
        m = {
            "video_key": v,
            "pickle_path": "x",
            "pad_ratio": 0.34,
            "tag_family": "tag36ARTag",
            "frames": [],
        }
        m.update(over.get(v, {}))
        (d / "manifest.json").write_text(json.dumps(m))
    return root


def _fake_donors(videos: list[str]) -> list[sc.Donor]:
    out = []
    for i, v in enumerate(videos):
        for k in range(4):
            d = sc.procedural_donor(np.random.default_rng(10 * i + k), 19.0, 44)
            out.append(sc.Donor(d.image, d.quad, 5 + k, v, frame=k))
    return out


def test_testset_meta_reads_family_and_pad(tmp_path) -> None:
    root = _manifests(tmp_path / "ts", ["v0", "v1"])
    meta = cp.read_testset_meta(root)
    assert meta == {"family": "tag36ARTag", "pad_ratio": 0.34, "videos": ["v0", "v1"]}


def test_testset_meta_refuses_disagreeing_manifests(tmp_path) -> None:
    root = _manifests(tmp_path / "ts", ["v0", "v1"], v1={"pad_ratio": 0.5})
    with pytest.raises(cp.StageInputError, match="pad_ratio"):
        cp.read_testset_meta(root)


def test_testset_meta_names_an_old_manifest(tmp_path) -> None:
    root = _manifests(tmp_path / "ts", ["v0"])
    m = json.loads((root / "v0" / "manifest.json").read_text())
    del m["pad_ratio"]
    (root / "v0" / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(cp.StageInputError, match="v0.*pad_ratio"):
        cp.read_testset_meta(root)


def test_pool_stage_writes_the_layout(tmp_path, monkeypatch) -> None:
    videos = ["v0", "v1", "v2", "v3", "v4"]
    root = _manifests(tmp_path / "ts", videos)
    monkeypatch.setattr(cp, "harvest_donors", lambda _d: _fake_donors(videos))
    res = cp.pool_stage(root, tmp_path / "out", pool_size=30, val_size=10, probe=False)
    pool = tmp_path / "out" / "pool"
    for sub in ("train", "val", "real_train", "real_val"):
        assert (pool / sub / "images.npy").is_file()
    assert json.loads((pool / "split.json").read_text())["val"] == ["v4"]
    assert json.loads((pool / "testset.json").read_text())["pad_ratio"] == 0.34
    assert res["n_real_val"] == 4
    assert not (tmp_path / "out" / "pool.tmp").exists()


def test_pool_stage_refuses_to_overwrite(tmp_path, monkeypatch) -> None:
    root = _manifests(tmp_path / "ts", ["v0", "v1"])
    monkeypatch.setattr(cp, "harvest_donors", lambda _d: _fake_donors(["v0", "v1"]))
    cp.pool_stage(root, tmp_path / "out", pool_size=10, val_size=5, probe=False)
    with pytest.raises(cp.StageInputError, match="--overwrite True"):
        cp.pool_stage(root, tmp_path / "out", pool_size=10, val_size=5, probe=False)
    cp.pool_stage(
        root, tmp_path / "out", pool_size=12, val_size=5, probe=False, overwrite=True
    )
    assert np.load(tmp_path / "out" / "pool" / "train" / "images.npy").shape[0] == 12


def test_a_leftover_partial_pool_is_not_a_pool(tmp_path) -> None:
    (tmp_path / "out" / "pool.tmp" / "train").mkdir(parents=True)
    with pytest.raises(cp.StageInputError, match="run with --stages pool"):
        cp.require_pool(tmp_path / "out")


def test_no_donors_stops(tmp_path, monkeypatch) -> None:
    root = _manifests(tmp_path / "ts", ["v0"])
    monkeypatch.setattr(cp, "harvest_donors", lambda _d: [])
    with pytest.raises(cp.StageInputError, match="no donor"):
        cp.pool_stage(root, tmp_path / "out", pool_size=10, val_size=5, probe=False)


def _tiny_pool(tmp_path: Path, monkeypatch) -> Path:
    videos = ["v0", "v1"]
    root = _manifests(tmp_path / "ts", videos)
    out = tmp_path / "out"
    with monkeypatch.context() as m:
        m.setattr(cp, "harvest_donors", lambda _d: _fake_donors(videos))
        cp.pool_stage(root, out, pool_size=64, val_size=32, probe=False)
    return out


def test_train_stage_stamps_each_model(tmp_path, monkeypatch) -> None:
    import torch

    out = _tiny_pool(tmp_path, monkeypatch)
    res = cp.train_stage(
        out, seeds=(7,), arch="smallcnn", epochs=1, batch=16, device="cpu", fast=False
    )
    assert len(res) == 1
    ck = torch.load(cp.model_path(out, 7), map_location="cpu", weights_only=False)
    assert ck["crop_mode"] == "box" and ck["crop_pad_ratio"] == 0.34
    assert ck["seed"] == 7 and ck["donor_ids"] == [5, 6, 7, 8]


def test_train_stage_needs_a_pool(tmp_path) -> None:
    with pytest.raises(cp.StageInputError, match="run with --stages pool"):
        cp.train_stage(tmp_path / "nothing", seeds=(1,), device="cpu")


def test_train_stage_checks_every_seed_before_training(tmp_path, monkeypatch) -> None:
    out = _tiny_pool(tmp_path, monkeypatch)
    cp.models_dir(out).mkdir()
    cp.model_path(out, 202).write_bytes(b"x")
    called: list[int] = []
    monkeypatch.setattr(cp, "train_classifier", lambda *a, **k: called.append(1))
    with pytest.raises(cp.StageInputError, match="model_s202.pt"):
        cp.train_stage(out, seeds=(101, 202), device="cpu")
    assert called == []


def test_cuda_without_a_gpu_stops(tmp_path, monkeypatch) -> None:
    import torch

    out = _tiny_pool(tmp_path, monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(cp.StageInputError, match="no CUDA GPU"):
        cp.train_stage(out, seeds=(1,), device="cuda")


def test_a_short_budget_warns(tmp_path, monkeypatch, caplog) -> None:
    out = _tiny_pool(tmp_path, monkeypatch)
    cp.train_stage(
        out, seeds=(3,), arch="smallcnn", epochs=1, batch=16, device="cpu", fast=False
    )
    assert "not comparable" in caplog.text


def _clean(frames: int, cells: dict[int, tuple[float, float, int]]) -> pd.DataFrame:
    data = {}
    for t, (x, y, k) in cells.items():
        data[(t, "center_x")] = [x] * frames
        data[(t, "center_y")] = [y] * frames
        data[(t, "ass_type")] = [k] * frames
    df = pd.DataFrame(data, index=pd.RangeIndex(frames, name="frame"))
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def test_match_reference_takes_the_nearest_cell_within_radius() -> None:
    clean = _clean(
        3,
        {
            5: (100.0, 100.0, ASS_TYPE_YOLO_INFERRED),
            6: (300.0, 100.0, ASS_TYPE_ORIGINAL),
        },
    )
    ids, kinds = cp.match_reference(
        np.array([0, 1, 2]),
        np.array([104.0, 296.0, 200.0]),
        np.array([100.0, 101.0, 100.0]),
        clean,
    )
    assert ids.tolist() == [5, 6, -1]
    assert kinds.tolist() == [ASS_TYPE_YOLO_INFERRED, ASS_TYPE_ORIGINAL, -1]


def test_sweep_finds_the_99_percent_threshold() -> None:
    # 20,000 undecoded boxes on fill cells of tag 5.  Confidence is uniform;
    # a box is right when conf >= 0.7, and wrong below with probability 0.5.
    rng = np.random.default_rng(0)
    n = 20_000
    conf = rng.uniform(0.5, 1.0, n)
    pred = np.where((conf >= 0.7) | (rng.random(n) < 0.5), 5, 9)
    ref_id = np.full(n, 5)
    ref_kind = np.full(n, ASS_TYPE_YOLO_INFERRED)
    r = cp.threshold_sweep(pred, conf, np.ones(n, bool), ref_id, ref_kind, None)
    # precision(t) = 1 - 0.5 * (0.7 - t) / (1 - t) for t < 0.7, = 1 above.
    assert 0.67 < r["threshold"] < 0.70
    assert abs(r["rescued"] - n * (1.0 - r["threshold"]) / 0.5) < 600


def test_no_tag_answers_are_never_scored() -> None:
    n = 5000
    with pytest.raises(cp.StageInputError, match="too few"):
        cp.threshold_sweep(
            np.full(n, 240),
            np.full(n, 0.9),
            np.ones(n, bool),
            np.full(n, 5),
            np.full(n, ASS_TYPE_YOLO_INFERRED),
            240,
        )


def test_decoded_boxes_are_never_scored() -> None:
    n = 5000
    with pytest.raises(cp.StageInputError, match="too few"):
        cp.threshold_sweep(
            np.full(n, 5),
            np.full(n, 0.9),
            np.zeros(n, bool),
            np.full(n, 5),
            np.full(n, ASS_TYPE_YOLO_INFERRED),
            240,
        )


def test_reads_of_untracked_ids_are_not_scored() -> None:
    # Boxes nowhere near a clean cell (ref -1) are answered but never scored.
    n = 6000
    conf = np.full(n, 0.95)
    pred = np.full(n, 227)
    ref_id = np.r_[np.full(3000, 227), np.full(3000, -1)]
    ref_kind = np.r_[np.full(3000, ASS_TYPE_YOLO_INFERRED), np.full(3000, -1)]
    r = cp.threshold_sweep(
        pred, conf, np.ones(n, bool), ref_id, ref_kind, 240, min_ref=1000
    )
    assert r["curve"][0][1] == 1.0
    assert r["curve"][0][2] == n


def _model_file(path: Path, seed: int, crop_mode: str | None = "box") -> None:
    import torch

    from yoto.tag_model import build_model

    m = build_model("smallcnn", 241)
    ck: dict[str, Any] = {
        "state_dict": m.state_dict(),
        "arch": "smallcnn",
        "n_classes": 241,
        "n_ids": 240,
        "no_tag_label": 240,
        "bit_head": False,
        "tta": False,
        "input_px": 48,
        "family": "tag36ARTag",
        "metrics": {},
        "seed": seed,
        "crop_pad_ratio": 0.34,
        "donor_ids": [5],
    }
    if crop_mode is not None:
        ck["crop_mode"] = crop_mode
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, path)


def _video_fixture(tmp_path: Path, n: int = 4000) -> tuple[Any, Any, Any, Any]:
    """Raw detections, YOLO boxes and an injected inference: tag 5 everywhere."""
    frames = np.arange(n)
    raw = pd.DataFrame(
        {"tag_id": 5, "center_x": 100.0, "center_y": 100.0},
        index=pd.Index(frames[::50], name="frame"),
    )
    raw.attrs = {"yoto_video": str(tmp_path / "000000.mp4"), "yoto_n_frames": n}
    yolo = pd.DataFrame(
        {
            "center_x": 100.0 + (frames % 3),
            "center_y": 100.0,
            "decoded": frames % 50 == 0,
            "tag_id": -1,
            "box_x1": 90.0,
            "box_y1": 90.0,
            "box_x2": 110.0,
            "box_y2": 110.0,
        },
        index=pd.Index(frames, name="frame"),
    )
    clean = _clean(n, {5: (100.0, 100.0, ASS_TYPE_YOLO_INFERRED)})
    clean.attrs = {"yoto_video": raw.attrs["yoto_video"], "yoto_n_frames": n}

    def infer(video_path, yolo_df, model, ck, **kw):
        rng = np.random.default_rng(int(ck["seed"]))
        conf = rng.uniform(0.5, 1.0, len(yolo_df))
        good = conf >= (0.6 if ck["seed"] == 2 else 0.8)
        pred = np.where(good | (rng.random(len(yolo_df)) < 0.5), 5, 9)
        out = yolo_df.copy()
        out["pred_tag_id"], out["pred_confidence"] = pred, conf
        return out, {"boxes": len(out)}

    return raw, yolo, clean, infer


def _cpu_load(p: Path) -> tuple[None, dict[str, Any]]:
    import torch

    return None, torch.load(p, map_location="cpu", weights_only=False)


def test_calibrate_picks_the_best_seed_and_stamps_it(tmp_path, monkeypatch) -> None:
    import torch

    out = tmp_path / "out"
    _model_file(cp.model_path(out, 1), 1)
    _model_file(cp.model_path(out, 2), 2)
    raw, yolo, clean, infer = _video_fixture(tmp_path)
    monkeypatch.setattr(cp, "_reference_in_memory", lambda raw_df, und: clean)
    monkeypatch.setattr(cp, "_load_model", _cpu_load)
    res = cp.calibrate_stage(
        out,
        tmp_path / "000000.mp4",
        raw,
        yolo,
        infer=infer,
        min_ref=500,
        flags={"epochs": 40},
    )
    assert res["best_seed"] == 2
    assert res["per_seed"]["2"]["new_cells"] == 0
    ck = torch.load(cp.final_path(out), weights_only=False)
    assert ck["crop_mode"] == "box" and ck["threshold_99"] == res["threshold_99"]
    assert ck["provenance"]["reference"] == "in-memory clean (classifier off)"
    assert set(ck["provenance"]["per_seed"]) == {"1", "2"}
    assert ck["provenance"]["flags"] == {"epochs": 40}
    assert (out / "calibration" / "000000_s1.json").is_file()


def test_a_reference_from_another_video_is_refused(tmp_path) -> None:
    out = tmp_path / "out"
    _model_file(cp.model_path(out, 1), 1)
    raw, yolo, clean, infer = _video_fixture(tmp_path)
    clean.attrs["yoto_video"] = "/elsewhere/000003.mp4"
    with pytest.raises(cp.StageInputError, match="another video"):
        cp.calibrate_stage(
            out,
            tmp_path / "000000.mp4",
            raw,
            yolo,
            reference_clean=clean,
            infer=infer,
            min_ref=500,
        )


def test_a_classifier_made_reference_warns(tmp_path, monkeypatch, caplog) -> None:
    out = tmp_path / "out"
    _model_file(cp.model_path(out, 1), 1)
    raw, yolo, clean, infer = _video_fixture(tmp_path)
    clean.attrs["yoto_clf_verify"] = True
    monkeypatch.setattr(cp, "_load_model", _cpu_load)
    res = cp.calibrate_stage(
        out,
        tmp_path / "000000.mp4",
        raw,
        yolo,
        reference_clean=clean,
        infer=infer,
        min_ref=500,
    )
    assert "rewards agreeing" in caplog.text
    assert res["reference"] == "reference clean (given)"


def test_a_model_without_box_mode_is_refused(tmp_path) -> None:
    out = tmp_path / "out"
    _model_file(cp.model_path(out, 1), 1, crop_mode=None)
    raw, yolo, clean, infer = _video_fixture(tmp_path)
    with pytest.raises(cp.StageInputError, match="retrain"):
        cp.calibrate_stage(
            out,
            tmp_path / "000000.mp4",
            raw,
            yolo,
            reference_clean=clean,
            infer=infer,
            min_ref=500,
        )


def test_calibrate_refuses_to_overwrite(tmp_path) -> None:
    out = tmp_path / "out"
    _model_file(cp.model_path(out, 1), 1)
    cp.final_path(out).write_bytes(b"x")
    raw, yolo, clean, infer = _video_fixture(tmp_path)
    with pytest.raises(cp.StageInputError, match="--overwrite True"):
        cp.calibrate_stage(
            out,
            tmp_path / "000000.mp4",
            raw,
            yolo,
            reference_clean=clean,
            infer=infer,
            min_ref=500,
        )


def test_calibration_without_a_gpu_stops(tmp_path, monkeypatch) -> None:
    import torch

    out = tmp_path / "out"
    _model_file(cp.model_path(out, 1), 1)
    raw, yolo, clean, _infer = _video_fixture(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(cp.StageInputError, match="CUDA GPU with NVDEC"):
        cp.calibrate_stage(
            out, tmp_path / "000000.mp4", raw, yolo, reference_clean=clean, min_ref=500
        )


def test_a_reference_from_another_recording_is_refused(tmp_path) -> None:
    # Every recording has a 000000.mp4 of 18,000 frames: the folder decides.
    out = tmp_path / "out"
    _model_file(cp.model_path(out, 1), 1)
    raw, yolo, clean, infer = _video_fixture(tmp_path)
    clean.attrs["yoto_video"] = "/elsewhere/other_recording/000000.mp4"
    with pytest.raises(cp.StageInputError, match="another video"):
        cp.calibrate_stage(
            out,
            tmp_path / "000000.mp4",
            raw,
            yolo,
            reference_clean=clean,
            infer=infer,
            min_ref=500,
        )


def test_a_model_from_an_older_pool_is_not_calibrated(tmp_path, monkeypatch) -> None:
    import torch

    out = _tiny_pool(tmp_path, monkeypatch)
    _model_file(cp.model_path(out, 1), 1)
    ck = torch.load(cp.model_path(out, 1), weights_only=False)
    ck["pool_id"] = "an-older-pool"
    torch.save(ck, cp.model_path(out, 1))
    raw, yolo, clean, infer = _video_fixture(tmp_path)
    with pytest.raises(cp.StageInputError, match="older pool"):
        cp.calibrate_stage(
            out,
            tmp_path / "000000.mp4",
            raw,
            yolo,
            reference_clean=clean,
            infer=infer,
            min_ref=500,
        )


def test_trained_models_carry_their_pool_id(tmp_path, monkeypatch) -> None:
    import torch

    out = _tiny_pool(tmp_path, monkeypatch)
    cp.train_stage(
        out, seeds=(4,), arch="smallcnn", epochs=1, batch=16, device="cpu", fast=False
    )
    ck = torch.load(cp.model_path(out, 4), map_location="cpu", weights_only=False)
    pool_id = json.loads((cp.pool_dir(out) / "testset.json").read_text())["pool_id"]
    assert ck["pool_id"] == pool_id and len(pool_id) == 32


def test_training_shows_one_bar_not_a_line_per_epoch(
    tmp_path, monkeypatch, caplog, capsys
) -> None:
    out = _tiny_pool(tmp_path, monkeypatch)
    capsys.readouterr()
    with caplog.at_level("INFO"):
        cp.train_stage(
            out,
            seeds=(7,),
            arch="smallcnn",
            epochs=2,
            batch=16,
            device="cpu",
            fast=False,
        )
    assert not [r for r in caplog.records if r.getMessage().startswith("epoch ")]
    assert "train s7" in capsys.readouterr().err


def test_pool_building_shows_a_bar_unless_silenced(
    tmp_path, monkeypatch, capsys
) -> None:
    _tiny_pool(tmp_path / "a", monkeypatch)
    assert "pool train" in capsys.readouterr().err
    monkeypatch.setenv("YOTO_NO_PROGRESS", "1")
    _tiny_pool(tmp_path / "b", monkeypatch)
    assert "pool train" not in capsys.readouterr().err


def test_pool_draws_only_codes_the_family_has(tmp_path, monkeypatch) -> None:
    # tag36h11 has 587 codes; the generic id ceiling for non-ARTag families
    # is 999, so drawing up to it indexed past the codebook.
    videos = ["v0", "v1"]
    over = {v: {"tag_family": "tag36h11"} for v in videos}
    root = _manifests(tmp_path / "ts", videos, **over)
    out = tmp_path / "out"
    monkeypatch.setattr(cp, "harvest_donors", lambda _d: _fake_donors(videos))
    cp.pool_stage(root, out, pool_size=400, val_size=32, probe=False)
    meta = json.loads((cp.pool_dir(out) / "train" / "dataset.json").read_text())
    assert meta["family"] == "tag36h11" and meta["max_tag_id"] == 586
