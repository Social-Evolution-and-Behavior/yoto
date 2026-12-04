"""Run a trained tag classifier over YOLO boxes, on the GPU.

The decoder hands back NV12 frames in device memory, whose Y plane is the
grayscale image already.  Crops are gathered from it with one indexing
operation per batch, so a frame never crosses the PCIe bus -- only the
predictions come back.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from yoto.constants import CORNER_COLS
from yoto.tag_decode import gather_boxes
from yoto.tag_model import decode_bits

logger = logging.getLogger(__name__)

DEFAULT_CROP_PX = 48

#: Box padding detect applied when the donor crops were harvested.  A
#: box-relative crop has to reproduce it or train and test disagree on scale.
DEFAULT_PAD_RATIO = 0.34
DEFAULT_BATCH_FRAMES = 16

#: Half-width, in frames, of the window whose logits are averaged together.
#: Rotational TTA averages four views of the *same* pixels; this averages
#: genuinely independent exposures of the same tag, so the noise it cancels
#: is noise TTA cannot touch.
DEFAULT_TEMPORAL_K = 2

#: A tag moves ~1.4 px between frames (p90 2.9), so a box within this radius
#: in the neighbouring frame is the same tag.  Tight enough that two ants
#: passing each other are not merged.
TEMPORAL_RADIUS_PX = 8.0


def load_classifier(path: str | Path, device: Any = None) -> tuple[Any, dict[str, Any]]:
    """Load a checkpoint written by ``train_classifier`` (box-crop models only)."""
    from yoto.tag_decode import load_classifier as _load

    model, ck, _bits = _load(path, device)
    return model, ck


def _temporal_average(
    window: list[tuple[int, Any, Any]],
    mid: int,
    radius: float,
) -> Any:
    """Average the middle frame's logits with the nearest box in each neighbour.

    ``window`` holds ``(frame_idx, centres, logits)`` for a run of consecutive
    frames.  A neighbour contributes only where it actually has a box within
    ``radius``; elsewhere the middle frame's own logits stand, so a tag
    appearing or disappearing is never averaged with a stranger.
    """
    import torch

    _, c_mid, l_mid = window[mid]
    total = l_mid.clone()
    count = torch.ones(len(l_mid), 1, device=l_mid.device)
    for j, (_, c_j, l_j) in enumerate(window):
        if j == mid or len(c_j) == 0:
            continue
        d = torch.cdist(c_mid, c_j)
        near, k = d.min(dim=1)
        hit = near <= radius
        if not bool(hit.any()):
            continue
        total[hit] += l_j[k[hit]]
        count[hit] += 1.0
    return total / count


def infer_video(
    video_path: str | Path,
    yolo_df: pd.DataFrame,
    model: Any,
    ck: dict[str, Any],
    threshold: float | None = None,
    allowed_ids: Any = None,
    tta: bool = False,
    temporal_k: int = 0,
    crop_px: int = DEFAULT_CROP_PX,
    batch_frames: int = DEFAULT_BATCH_FRAMES,
    gpu_id: int = 0,
    pad_ratio: float = DEFAULT_PAD_RATIO,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Classify every YOLO box of a video.

    ``allowed_ids`` restricts a bit head to the tags actually printed for a
    recording.  Scoring 48 codewords instead of 240 costs nothing and no
    retraining, and it removes by construction every answer naming a tag that
    cannot be in the colony.

    Returns the per-box predictions and a timing report.
    """
    import torch
    import PyNvVideoCodec as nvc  # type: ignore[import-untyped]

    bits = None
    id_map = None
    if ck.get("bit_head"):
        from yoto.tag_model import codebook_bits

        code_bits = codebook_bits(ck["family"], ck["n_ids"])
        if allowed_ids is not None:
            id_map = np.asarray(sorted({int(i) for i in allowed_ids}), np.int64)
            code_bits = code_bits[id_map]
        bits = torch.from_numpy(code_bits).cuda(gpu_id)

    dec = nvc.ThreadedDecoder(
        str(video_path),
        buffer_size=max(batch_frames * 2, 8),
        gpu_id=gpu_id,
        use_device_memory=True,
    )
    md = dec.get_stream_metadata()
    frame_h, total = md.height, md.num_frames

    # Predictions come back in decode order, so the boxes must be in frame
    # order too or the two would be zipped together wrongly.
    yolo_df = yolo_df.sort_index(kind="stable")
    has_box = {"box_x1", "box_y1", "box_x2", "box_y2"} <= set(yolo_df.columns)
    if not has_box:
        raise ValueError(
            "infer_video needs box_x1..box_y2 in the yolo frame (detect >= 1.1 "
            "writes them)"
        )
    centres = {
        int(f): (
            g["center_x"].to_numpy(np.float32),
            g["center_y"].to_numpy(np.float32),
            g["box_x2"].to_numpy(np.float32) - g["box_x1"].to_numpy(np.float32),
            g["box_y2"].to_numpy(np.float32) - g["box_y1"].to_numpy(np.float32),
        )
        for f, g in yolo_df.groupby(level=0)
    }

    preds: list[np.ndarray] = []
    confs: list[np.ndarray] = []
    order: list[np.ndarray] = []
    t_decode = t_crop = t_model = 0.0
    t0 = time.perf_counter()
    frame_idx = 0

    # Rolling window of (frame, centres, logits) over consecutive frames.
    # Frames with no boxes are kept as empty entries so that "neighbouring
    # frame" means what it says.
    dev = next(model.parameters()).device
    n_out = int(model(torch.zeros(1, 1, crop_px, crop_px, device=dev)).shape[1])
    span = 2 * temporal_k + 1
    window: list[tuple[int, Any, Any]] = []
    head_done = temporal_k == 0

    def emit(pos: int) -> None:
        f, _, lg = window[pos]
        if len(lg) == 0:
            return
        out_lg = (
            _temporal_average(window, pos, TEMPORAL_RADIUS_PX) if temporal_k > 0 else lg
        )
        if bits is not None:
            d = decode_bits(out_lg, bits)
            pp, cc = d.tag_id, d.confidence
        else:
            prob = torch.softmax(out_lg, dim=1)
            cc, pp = prob.max(dim=1)
        preds.append(pp.cpu().numpy().astype(np.int16))
        confs.append(cc.cpu().numpy())
        order.append(np.full(len(lg), f, np.int64))

    bar = tqdm(
        total=total,
        desc="classify",
        unit="frame",
        disable=bool(os.environ.get("YOTO_NO_PROGRESS")),
    )
    while frame_idx < total:
        t = time.perf_counter()
        frames = dec.get_batch_frames(min(batch_frames, total - frame_idx))
        if not frames:
            break
        bar.update(len(frames))
        planes = [torch.from_dlpack(f)[:frame_h, :] for f in frames]
        torch.cuda.synchronize()
        t_decode += time.perf_counter() - t

        t = time.perf_counter()
        crops: list[Any] = []
        cens: list[Any] = []
        fidx: list[int] = []
        counts: list[int] = []
        for plane in planes:
            hit = centres.get(frame_idx)
            if hit is None:
                cens.append(torch.empty(0, 2, device=dev))
                counts.append(0)
            else:
                cx = torch.from_numpy(hit[0]).cuda(gpu_id)
                cy = torch.from_numpy(hit[1]).cuda(gpu_id)
                # The donors the model trained on are the PADDED box -- detect
                # expands each side by pad_ratio * box_dim before cropping,
                # which is why a 26 px box yields a 44 px donor.  Skip this
                # and the tag arrives 1.68x too large.
                grow = 1.0 + 2.0 * pad_ratio
                bw = torch.from_numpy(hit[2]).cuda(gpu_id) * grow
                bh = torch.from_numpy(hit[3]).cuda(gpu_id) * grow
                crops.append(gather_boxes(plane, cx, cy, bw, bh, crop_px))
                cens.append(torch.stack([cx, cy], dim=1).float())
                counts.append(len(hit[0]))
            fidx.append(frame_idx)
            frame_idx += 1
        torch.cuda.synchronize()
        t_crop += time.perf_counter() - t

        t = time.perf_counter()
        parts: list[Any] = []
        if crops:
            x = torch.cat(crops).unsqueeze(1).float().div_(255.0).sub_(0.5)
            with torch.no_grad():
                if tta:
                    # A tag is square: the four 90 turns carry the same
                    # evidence, so averaging their logits cancels part of
                    # the orientation noise.
                    logits = (
                        sum(model(torch.rot90(x, k, dims=(2, 3))) for k in range(4))
                        / 4.0
                    )
                else:
                    logits = model(x)
            parts = list(torch.split(logits, [c for c in counts if c], dim=0))

        for f, n in zip(fidx, counts):
            lg = parts.pop(0) if n else torch.empty(0, n_out, device=dev)
            window.append((f, cens.pop(0), lg))
            if len(window) > span:
                window.pop(0)
            if temporal_k == 0:
                emit(len(window) - 1)
            elif len(window) == span:
                if not head_done:
                    # The first k frames never sit in the middle of a full
                    # window; emit them now, in order, before the middle.
                    for pos in range(temporal_k):
                        emit(pos)
                    head_done = True
                emit(temporal_k)
        torch.cuda.synchronize()
        t_model += time.perf_counter() - t
    bar.close()

    # The last k frames never become a middle either, so they average over
    # whatever neighbours the final window still holds.
    if temporal_k > 0:
        for pos in range(temporal_k + 1, len(window)):
            emit(pos)

    wall = time.perf_counter() - t0
    pred = np.concatenate(preds)
    conf = np.concatenate(confs)
    frames_of = np.concatenate(order)
    if not np.array_equal(frames_of, yolo_df.index.to_numpy()[: len(frames_of)]):
        raise RuntimeError("decode order does not match the box frame order")

    out = yolo_df.iloc[: len(pred)].copy()
    out = out.rename(
        columns={"tag_id": "decoder_tag_id", "confidence": "yolo_confidence"}
    )
    if id_map is not None:
        pred = id_map[pred]
    out["pred_tag_id"] = pred
    out["pred_confidence"] = conf
    report = {
        "frames": frame_idx,
        "boxes": int(len(pred)),
        "wall_seconds": wall,
        "fps": frame_idx / wall,
        "boxes_per_sec": len(pred) / wall,
        "decode_seconds": t_decode,
        "crop_seconds": t_crop,
        "model_seconds": t_model,
    }
    if threshold is not None:
        report["above_threshold"] = int((conf >= threshold).sum())
    logger.info(
        "classified %d boxes in %.0f s (%.0f frames/s)", len(pred), wall, report["fps"]
    )
    logger.debug("inference: %s", report)
    return out, report


def to_detect_frame(
    pred_df: pd.DataFrame,
    threshold: float,
    attrs: dict[str, Any],
    no_tag_label: int | None = None,
) -> pd.DataFrame:
    """Reshape predictions into the raw pickle layout ``detect`` writes.

    Corners stay NaN: a classifier has no quad, and ``render`` skips
    non-finite quads, so it draws labels and trails without them.
    """
    conf = pred_df["pred_confidence"].to_numpy()
    tag = pred_df["pred_tag_id"].to_numpy()
    keep = conf >= threshold
    if no_tag_label is not None:
        keep &= tag != no_tag_label
    raw = pd.DataFrame(
        {
            "tag_id": tag[keep].astype(np.int64),
            "center_x": pred_df["center_x"].to_numpy()[keep],
            "center_y": pred_df["center_y"].to_numpy()[keep],
        },
        index=pd.Index(pred_df.index.to_numpy()[keep], name="frame"),
    )
    for col in CORNER_COLS:
        raw[col] = np.float32(np.nan)
    raw.attrs = dict(attrs)
    return raw
