"""``yoto train train-classifier``: pool, train and calibrate a tag classifier.

Three stages, each reading the previous one's output from one folder:

``pool``
    Donor crops from the testset's decoded tags, split by video, then the
    synthetic training and validation pools plus the real crops
    (:mod:`yoto.tuning.synth_crops`, the v11c-box recipe).
``train``
    :func:`yoto.tuning.tag_classifier.train_classifier` once per seed, at the
    shipped budget.
``calibrate``
    Every model over one video's YOLO boxes; the threshold at 99% precision
    against clean's YOLO fills; the best seed stamped and saved as
    ``tag_classifier.pt``.
"""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from yoto.constants import (
    ASS_TYPE_NONE,
    ASS_TYPE_YOLO_INFERRED,
    CLF_CALIB_MATCH_PX,
    CLF_CALIB_MIN_REF,
    CLF_CALIB_PRECISION,
    CLF_CALIB_SPURIOUS_READS,
    CLF_CALIB_SWEEP,
    CLF_TRAIN_ARCH,
    CLF_TRAIN_BATCH,
    CLF_TRAIN_EPOCHS,
    CLF_TRAIN_LR,
    CLF_TRAIN_NEGATIVE_FRAC,
    CLF_TRAIN_POOL_SEED,
    CLF_TRAIN_POOL_SIZE,
    CLF_TRAIN_SEEDS,
    CLF_TRAIN_VAL_POOL_SEED,
    CLF_TRAIN_VAL_POOL_SIZE,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    default_max_tag_id_for_family,
)
from yoto.tag_family import load_family
from yoto.tuning.synth_crops import (
    build_pool,
    harvest_donors,
    save_real_set,
    split_donors,
)
from yoto.tuning.tag_classifier import train_classifier

logger = logging.getLogger(__name__)


class StageInputError(ValueError):
    """A stage's input is missing or inconsistent; the message says what to run."""


def pool_dir(out_dir: str | Path) -> Path:
    return Path(out_dir) / "pool"


def require_pool(out_dir: str | Path) -> Path:
    """The finished pool, or a message naming the stage to run."""
    p = pool_dir(out_dir)
    if not (p / "train" / "dataset.json").is_file():
        raise StageInputError(f"no pool in {p} -- run with --stages pool")
    return p


def read_testset_meta(testset_dir: str | Path) -> dict[str, Any]:
    """Tag family, crop padding and video list, agreed by every manifest."""
    manifests = sorted(Path(testset_dir).glob("*/manifest.json"))
    if not manifests:
        raise StageInputError(
            f"No testset manifests found under {testset_dir}/*/manifest.json. "
            "Run 'yoto train build-testset' first, or pass --testset-dir."
        )
    seen: dict[str, set[Any]] = {"tag_family": set(), "pad_ratio": set()}
    for m in manifests:
        data = json.loads(m.read_text())
        for key in seen:
            if key not in data:
                raise StageInputError(
                    f"{m.parent.name}: manifest has no {key!r} (built by an older "
                    "yoto) -- rebuild it with 'yoto train build-testset'"
                )
            seen[key].add(data[key])
    for key, vals in seen.items():
        if len(vals) > 1:
            raise StageInputError(
                f"testset manifests disagree on {key}: {sorted(map(str, vals))}"
            )
    return {
        "family": str(next(iter(seen["tag_family"]))),
        "pad_ratio": float(next(iter(seen["pad_ratio"]))),
        "videos": [m.parent.name for m in manifests],
    }


def _probe_detector(family: str) -> Any:
    """The AprilTag decoder the pool's probe decode rate is measured with."""
    import apriltag  # type: ignore[import-untyped]

    return apriltag.apriltag(
        family=family,
        threads=4,
        maxhamming=0,
        decimate=1.0,
        blur=0.0,
        refine_edges=1,
        qtp_deglitch=0,
        decode_sharpening=0.25,
    )


def pool_stage(
    testset_dir: str | Path,
    out_dir: str | Path,
    *,
    pool_size: int = CLF_TRAIN_POOL_SIZE,
    val_size: int = CLF_TRAIN_VAL_POOL_SIZE,
    negative_frac: float = CLF_TRAIN_NEGATIVE_FRAC,
    overwrite: bool = False,
    probe: bool = True,
) -> dict[str, Any]:
    """Build the training pool from a testset (see the module docstring).

    The pool is written to ``pool.tmp`` and renamed when complete, so an
    interrupted run never leaves a folder the train stage would accept.
    """
    meta = read_testset_meta(testset_dir)
    final = pool_dir(out_dir)
    if final.exists() and not overwrite:
        raise StageInputError(
            f"{final} already exists -- pass --overwrite True to rebuild it"
        )
    tmp = final.with_name("pool.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    donors = harvest_donors(testset_dir)
    if not donors:
        raise StageInputError(
            f"no donor crops in {testset_dir} (no single-tag ORIGINAL crops with "
            "corners) -- check the testset's clean pickles"
        )
    train_d, val_d, split = split_donors(donors)
    fam = load_family(meta["family"])
    # The generic id ceiling (999 outside tag36ARTag) can exceed the family's
    # codebook -- tag36h11 has 587 codes -- and the pool draws ids from it.
    max_id = min(default_max_tag_id_for_family(meta["family"]), fam.ncodes - 1)
    det = _probe_detector(meta["family"]) if probe else None
    logger.info(
        "donors: %d train / %d val (%s held out: %s)",
        len(train_d),
        len(val_d),
        split["mode"],
        split["val"],
    )
    res: dict[str, Any] = {"split": split}
    res["train"] = build_pool(
        tmp / "train",
        train_d,
        fam,
        max_id,
        pool_size,
        negative_frac=negative_frac,
        seed=CLF_TRAIN_POOL_SEED,
        detector=det,
    )
    res["val"] = build_pool(
        tmp / "val",
        val_d,
        fam,
        max_id,
        val_size,
        negative_frac=negative_frac,
        seed=CLF_TRAIN_VAL_POOL_SEED,
        detector=det,
    )
    res["n_real_train"] = save_real_set(tmp / "real_train", train_d)
    res["n_real_val"] = save_real_set(tmp / "real_val", val_d)
    (tmp / "split.json").write_text(json.dumps(split, indent=1) + "\n")
    (tmp / "testset.json").write_text(
        json.dumps(
            {**meta, "testset_dir": str(testset_dir), "pool_id": uuid.uuid4().hex},
            indent=1,
        )
        + "\n"
    )
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return res


def models_dir(out_dir: str | Path) -> Path:
    return Path(out_dir) / "models"


def model_path(out_dir: str | Path, seed: int) -> Path:
    return models_dir(out_dir) / f"model_s{seed}.pt"


def require_models(out_dir: str | Path) -> list[Path]:
    found = sorted(models_dir(out_dir).glob("model_s*.pt"))
    if not found:
        raise StageInputError(
            f"no models in {models_dir(out_dir)} -- run with --stages train"
        )
    return found


def _check_cuda(device: str) -> None:
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        # train_classifier itself falls back to CPU without a word, which
        # turns a ten-minute run into hours.
        raise StageInputError(
            "no CUDA GPU available -- pass --device cpu to train on the CPU "
            "(much slower)"
        )


def train_stage(
    out_dir: str | Path,
    *,
    seeds: tuple[int, ...] = CLF_TRAIN_SEEDS,
    arch: str = CLF_TRAIN_ARCH,
    epochs: int = CLF_TRAIN_EPOCHS,
    batch: int = CLF_TRAIN_BATCH,
    lr: float = CLF_TRAIN_LR,
    device: str = "cuda",
    overwrite: bool = False,
    fast: bool = True,
) -> list[dict[str, Any]]:
    """Train one model per seed on the pool, at the shipped settings."""
    import torch

    pool = require_pool(out_dir)
    # Every refusal comes before any training, so a clash on the second
    # seed never costs the first seed's run.
    clash = [model_path(out_dir, s) for s in seeds if model_path(out_dir, s).exists()]
    if clash and not overwrite:
        raise StageInputError(
            f"{', '.join(str(p) for p in clash)} already exists -- pass "
            "--overwrite True to retrain"
        )
    _check_cuda(device)
    if epochs < CLF_TRAIN_EPOCHS:
        logger.warning(
            "%d epochs is below the shipped budget of %d: results are not "
            "comparable with the shipped model",
            epochs,
            CLF_TRAIN_EPOCHS,
        )
    testset = json.loads((pool / "testset.json").read_text())
    donor_ids = json.loads((pool / "train" / "dataset.json").read_text())["donor_ids"]
    models_dir(out_dir).mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        out = model_path(out_dir, seed)
        r = train_classifier(
            pool,
            out,
            arch=arch,
            epochs=epochs,
            batch=batch,
            lr=lr,
            real_val_dir=pool / "real_val",
            device_str=device,
            tta=True,
            seed=seed,
            patience=None,
            schedule="onecycle",
            monitor="coverage_at_99",
            fast=fast,
        )
        ck = torch.load(out, map_location="cpu", weights_only=False)
        ck.update(
            crop_mode="box",
            crop_pad_ratio=float(testset["pad_ratio"]),
            donor_ids=[int(i) for i in donor_ids],
            seed=int(seed),
            pool_id=testset.get("pool_id"),
        )
        torch.save(ck, out)
        results.append(r)
    return results


def match_reference(
    frames: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    clean: pd.DataFrame,
    radius: float = CLF_CALIB_MATCH_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """For each box, the id and ``ass_type`` of the nearest clean cell.

    Only cells within *radius* px in the box's frame count; elsewhere both
    are ``-1``.  This is how a box learns whose it is: clean's YOLO fill put
    tag X on it.
    """
    ids = np.array(sorted({int(c[0]) for c in clean.columns}), np.int64)
    cx = np.stack([clean[(i, COL_CENTER_X)].to_numpy(np.float64) for i in ids], 1)
    cy = np.stack([clean[(i, COL_CENTER_Y)].to_numpy(np.float64) for i in ids], 1)
    at = np.stack([clean[(i, COL_ASS_TYPE)].to_numpy(np.float64) for i in ids], 1)
    row = pd.Index(clean.index).get_indexer(frames)
    out_id = np.full(len(frames), -1, np.int64)
    out_kind = np.full(len(frames), -1, np.int64)
    ok = row >= 0
    r = row[ok]
    d = np.hypot(cx[r] - bx[ok, None], cy[r] - by[ok, None])
    d = np.where(np.isfinite(d), d, np.inf)
    j = np.argmin(d, axis=1)
    hit = d[np.arange(len(j)), j] <= radius
    sel = np.flatnonzero(ok)[hit]
    out_id[sel] = ids[j[hit]]
    out_kind[sel] = at[r[hit], j[hit]].astype(np.int64)
    return out_id, out_kind


def threshold_sweep(
    pred: np.ndarray,
    conf: np.ndarray,
    undecoded: np.ndarray,
    ref_id: np.ndarray,
    ref_kind: np.ndarray,
    no_tag: int | None,
    precision: float = CLF_CALIB_PRECISION,
    min_ref: int = CLF_CALIB_MIN_REF,
) -> dict[str, Any]:
    """The confidence threshold reaching *precision* against clean's fills.

    A box is answered when it is undecoded, at or above the threshold and
    not a "no tag" answer; it is scored only where it lies on a YOLO-filled
    clean cell.  The sweep stops once fewer than *min_ref* boxes are scored,
    and the threshold and answered count are interpolated at *precision*.
    """
    named = pred != no_tag if no_tag is not None else np.ones(len(pred), bool)
    ref = undecoded & (ref_kind == ASS_TYPE_YOLO_INFERRED)
    start, stop, step = CLF_CALIB_SWEEP
    curve: list[list[float]] = []
    for t in np.arange(start, stop, step):
        a = undecoded & (conf >= t) & named
        scored = a & ref
        if int(scored.sum()) < min_ref:
            break
        curve.append(
            [float(t), float(np.mean(pred[scored] == ref_id[scored])), int(a.sum())]
        )
    if len(curve) < 3:
        raise StageInputError(
            f"too few boxes on clean's YOLO fills to calibrate (need {min_ref} at "
            "the first threshold) -- the video is too small to calibrate on"
        )
    arr = np.array(curve)
    o = np.argsort(arr[:, 1], kind="stable")
    return {
        "threshold": float(np.interp(precision, arr[o, 1], arr[o, 0])),
        "rescued": float(np.interp(precision, arr[o, 1], arr[o, 2])),
        "curve": curve,
    }


REFERENCE_IN_MEMORY = "in-memory clean (classifier off)"
REFERENCE_GIVEN = "reference clean (given)"


def final_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / "tag_classifier.pt"


def _reference_in_memory(raw_df: pd.DataFrame, und: pd.DataFrame) -> pd.DataFrame:
    """Clean with the classifier off: AprilTag decodes and the chain matcher.

    Independent of every classifier, so a new model is never graded against
    an older one's fills.
    """
    from yoto.cleaning import clean_tracking_data

    cleaned, _ids, _m = clean_tracking_data(raw_df, undecoded_df=und)
    return cleaned


def _check_reference(ref: pd.DataFrame, video_path: Path, n_frames: Any) -> None:
    vid = ref.attrs.get("yoto_video")
    # Every recording has a 000000.mp4, so the recording folder must match
    # too, not only the file name.
    if vid is not None and Path(vid).parts[-2:] != video_path.parts[-2:]:
        raise StageInputError(
            f"--reference-clean belongs to another video ({vid}, calibrating on "
            f"{video_path})"
        )
    if n_frames is not None and len(ref.index) != int(n_frames):
        raise StageInputError(
            f"--reference-clean has {len(ref.index)} frames, the video {n_frames}"
        )
    if ref.attrs.get("yoto_clf_verify"):
        logger.warning(
            "--reference-clean was made with the classifier (--clf-verify True): "
            "the score then rewards agreeing with that classifier"
        )


def _load_model(path: Path) -> tuple[Any, dict[str, Any]]:
    from yoto.tag_decode import load_classifier

    model, ck, _bits = load_classifier(path)
    return model, ck


def calibrate_stage(
    out_dir: str | Path,
    video_path: str | Path,
    raw_df: pd.DataFrame,
    yolo_df: pd.DataFrame,
    *,
    reference_clean: pd.DataFrame | None = None,
    precision: float = CLF_CALIB_PRECISION,
    overwrite: bool = False,
    infer: Any = None,
    min_ref: int = CLF_CALIB_MIN_REF,
    flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calibrate every trained model on one video; save the best, stamped."""
    import torch

    from yoto.tag_decode import crop_px_of

    video_path = Path(video_path)
    models = require_models(out_dir)
    if final_path(out_dir).exists() and not overwrite:
        raise StageInputError(
            f"{final_path(out_dir)} already exists -- pass --overwrite True"
        )
    testset_json = pool_dir(out_dir) / "testset.json"
    pool_id = (
        json.loads(testset_json.read_text()).get("pool_id")
        if testset_json.is_file()
        else None
    )
    current = []
    for p in models:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck.get("crop_mode") != "box":
            raise StageInputError(
                f"{p} is not a box-crop model -- retrain it with "
                "'yoto train train-classifier --stages train'"
            )
        # A model trained on a pool since rebuilt is not this run's model.
        if pool_id is not None and ck.get("pool_id") != pool_id:
            logger.warning("%s was trained on an older pool -- skipped", p.name)
            continue
        current.append(p)
    if not current:
        raise StageInputError(
            f"every model in {models_dir(out_dir)} was trained on an older pool -- "
            "run with --stages train"
        )
    models = current
    if infer is None:
        if not torch.cuda.is_available():
            raise StageInputError(
                "calibration needs a CUDA GPU with NVDEC (PyNvVideoCodec); a CPU "
                "decode path is planned, not built"
            )
        from yoto.tuning.tag_infer import infer_video as infer
    und = yolo_df[~yolo_df["decoded"].astype(bool)]
    if reference_clean is None:
        reference, ref_name = _reference_in_memory(raw_df, und), REFERENCE_IN_MEMORY
    else:
        _check_reference(reference_clean, video_path, raw_df.attrs.get("yoto_n_frames"))
        reference, ref_name = reference_clean, REFERENCE_GIVEN
    clean_ids = {int(c[0]) for c in reference.columns}
    cal_dir = Path(out_dir) / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    per_seed: dict[str, dict[str, Any]] = {}
    for p in models:
        model, ck = _load_model(p)
        pred_df, report = infer(
            video_path,
            yolo_df,
            model,
            ck,
            tta=bool(ck.get("tta")),
            crop_px=crop_px_of(ck),
            pad_ratio=float(ck["crop_pad_ratio"]),
        )
        fr = pred_df.index.to_numpy()
        bx = pred_df[COL_CENTER_X].to_numpy(np.float64)
        by = pred_df[COL_CENTER_Y].to_numpy(np.float64)
        ref_id, ref_kind = match_reference(fr, bx, by, reference)
        pred = pred_df["pred_tag_id"].to_numpy()
        conf = pred_df["pred_confidence"].to_numpy()
        undecoded = ~pred_df["decoded"].to_numpy(bool)
        no_tag = ck.get("no_tag_label")
        sweep = threshold_sweep(
            pred, conf, undecoded, ref_id, ref_kind, no_tag, precision, min_ref
        )
        thr = sweep["threshold"]
        answered = undecoded & (conf >= thr) & (pred != no_tag)
        # A cell new to clean: the tag the model names has nothing at that
        # frame in the reference.
        new_cells = 0
        for pid in sorted({int(i) for i in pred[answered]} & clean_ids):
            sel = answered & (pred == pid)
            at = reference[(pid, COL_ASS_TYPE)].reindex(fr[sel]).to_numpy()
            new_cells += int((at == ASS_TYPE_NONE).sum())
        ids, counts = np.unique(pred[answered], return_counts=True)
        read = {int(i) for i, k in zip(ids, counts) if k >= CLF_CALIB_SPURIOUS_READS}
        donors = {int(i) for i in ck.get("donor_ids", [])}
        entry = {
            "seed": int(ck.get("seed", -1)),
            "threshold_99": thr,
            "rescued_at_99": sweep["rescued"],
            "new_cells": new_cells,
            "spurious_ids": sorted(read - clean_ids),
            "non_donor_reads": sorted(read - donors),
            "curve": sweep["curve"],
            "inference": report,
        }
        name = f"{video_path.stem}_s{entry['seed']}.json"
        (cal_dir / name).write_text(json.dumps(entry, indent=1) + "\n")
        per_seed[str(entry["seed"])] = entry
        logger.info(
            "seed %s: threshold %.4f, rescued %.0f at %.0f%%, %d new cells, "
            "spurious ids %s, non-donor ids read %s",
            entry["seed"],
            thr,
            sweep["rescued"],
            100 * precision,
            new_cells,
            entry["spurious_ids"],
            entry["non_donor_reads"],
        )
    best = max(per_seed.values(), key=lambda e: e["rescued_at_99"])
    ck = torch.load(
        model_path(out_dir, best["seed"]), map_location="cpu", weights_only=False
    )
    keep = ("threshold_99", "rescued_at_99", "new_cells", "spurious_ids")
    ck.update(
        crop_mode="box",
        threshold_99=best["threshold_99"],
        provenance={
            "recipe": "v11c-box",
            "reference": ref_name,
            "calibration_video": str(video_path),
            "precision": precision,
            "best_seed": best["seed"],
            "flags": flags or {},
            "per_seed": {
                s: {k: e[k] for k in (*keep, "non_donor_reads")}
                for s, e in per_seed.items()
            },
        },
    )
    torch.save(ck, final_path(out_dir))
    return {
        "best_seed": best["seed"],
        "threshold_99": best["threshold_99"],
        "rescued_at_99": best["rescued_at_99"],
        "per_seed": per_seed,
        "reference": ref_name,
    }
