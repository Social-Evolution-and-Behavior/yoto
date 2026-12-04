"""Unit tests for yoto.tuning.synth_crops -- the v11c-box pool recipe."""

from __future__ import annotations

import json

import cv2
import numpy as np

from yoto.tag_family import load_family
from yoto.tuning import synth_crops as sc


def _donor(side: float = 19.0, px: int = 44, seed: int = 0) -> sc.Donor:
    return sc.procedural_donor(np.random.default_rng(seed), side, px)


def test_box_crop_resizes_the_whole_crop() -> None:
    img = np.tile(np.arange(40, dtype=np.uint8) * 6, (44, 1))
    got = sc._box_crop(img, 48)
    assert got.shape == (48, 48)
    want = cv2.resize(img, (48, 48), interpolation=cv2.INTER_LINEAR)
    assert np.array_equal(got, want)


def test_real_patch_is_the_whole_donor_resized() -> None:
    d = _donor(px=44)
    want = cv2.resize(d.image, (48, 48), interpolation=cv2.INTER_LINEAR)
    assert np.array_equal(sc.real_patch(d, 48), want)


def test_blur_and_motion_rates_are_independent_of_strength() -> None:
    rng = np.random.default_rng(0)
    ps = [sc.scaled_params(0.0, rng) for _ in range(4000)]
    sharp = np.mean([p.blur_sigma < 0.3 and p.motion_len == 0.0 for p in ps])
    # Strength 0 used to mean no blur at all; now a quarter is sharp and the
    # rest blurred whatever the strength.
    assert 0.20 < sharp < 0.32
    blurred = [p for p in ps if p.blur_sigma >= 0.3]
    assert max(p.blur_sigma for p in blurred) <= sc.BLUR_RANGE[1]
    moving = np.mean([p.motion_len > 0 for p in blurred])
    assert 0.44 < moving < 0.56


def test_dirt_is_one_fragment_on_45_percent() -> None:
    rng = np.random.default_rng(1)
    blobs = np.array([sc.scaled_params(0.5, rng).dirt_blobs for _ in range(4000)])
    assert set(np.unique(blobs).tolist()) <= {0, 1}
    assert 0.41 < blobs.mean() < 0.49


def test_dirt_changes_the_tag_and_nothing_without_a_blob() -> None:
    d = _donor(px=48, seed=3)
    p = sc.scaled_params(0.5, np.random.default_rng(4))
    none = sc.DegradeParams(**{**p.__dict__, "dirt_blobs": 0})
    one = sc.DegradeParams(**{**p.__dict__, "dirt_blobs": 1})
    clean = sc._add_dirt(d.image, d.quad, none, np.random.default_rng(5))
    assert np.array_equal(clean, d.image)
    dirty = sc._add_dirt(d.image, d.quad, one, np.random.default_rng(5))
    assert not np.array_equal(dirty, d.image)


def test_samples_are_out_px_square() -> None:
    fam = load_family("tag36ARTag")
    rng = np.random.default_rng(6)
    patch, _ = sc.synth_patch(_donor(px=44), fam, 5, 0.3, rng, 48)
    assert patch.shape == (48, 48) and patch.dtype == np.uint8
    neg, _ = sc.negative_patch(_donor(px=44), 0.3, rng, 48)
    assert neg.shape == (48, 48)


def test_build_pool_records_the_recipe(tmp_path) -> None:
    fam = load_family("tag36ARTag")
    donors = [_donor(px=44, seed=s) for s in range(5)]
    info = sc.build_pool(
        tmp_path / "p", donors, fam, 239, 40, negative_frac=0.1, seed=1
    )
    meta = json.loads((tmp_path / "p" / "dataset.json").read_text())
    assert meta["crop_mode"] == "box" and meta["recipe"] == "v11c-box"
    assert info["n_samples"] == 40
    assert np.load(tmp_path / "p" / "images.npy").shape == (40, 48, 48)


def _donors(
    sources: list[str], per: int = 3, frames: range | None = None
) -> list[sc.Donor]:
    img = np.zeros((44, 44), np.uint8)
    quad = np.zeros((4, 2), np.float32)
    out = []
    for s in sources:
        for k in frames if frames is not None else range(per):
            out.append(sc.Donor(img, quad, 5, s, frame=k))
    return out


def test_split_holds_out_the_last_fifth_of_the_videos() -> None:
    names = [f"rec__{i:06d}" for i in range(21)]
    train, val, info = sc.split_donors(_donors(names))
    assert info["mode"] == "videos"
    assert info["val"] == names[-4:]
    assert {d.source for d in val} == set(names[-4:])
    assert not {d.source for d in train} & {d.source for d in val}


def test_split_keeps_at_least_one_video() -> None:
    _, _, info = sc.split_donors(_donors(["a", "b", "c", "d"]))
    assert info["val"] == ["d"]
    _, _, info2 = sc.split_donors(_donors(["a", "b"]))
    assert info2["val"] == ["b"]


def test_one_video_is_split_by_frame_blocks() -> None:
    train, val, info = sc.split_donors(
        _donors(["only"], frames=range(0, 10000, 7)), frame_block=1000
    )
    assert info["mode"] == "frame_blocks"
    tb = {d.frame // 1000 for d in train}
    vb = {d.frame // 1000 for d in val}
    assert vb and tb and not tb & vb
    assert 0.1 < len(val) / (len(train) + len(val)) < 0.3
