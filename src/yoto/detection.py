"""YOLO + AprilTag detection pipelines.

This module provides two pipeline variants for detecting AprilTag
barcodes on ants in video frames:

* :func:`run_detection_simple` — portable pipeline using the standard
  Ultralytics ``model.predict(stream=True)`` path.  Easy to understand
  and debug; works on any machine with a CUDA-capable GPU.

* :func:`run_detection_fast` — high-throughput pipeline using NVDEC
  hardware decoding (via ``PyNvVideoCodec``) and GPU-resident
  pre-processing.  Significantly faster but requires an NVIDIA GPU with
  NVDEC support and the ``PyNvVideoCodec`` package.

Both pipelines produce identical output: a pandas ``DataFrame`` in
long format with columns ``tag_id``, ``center_x``, ``center_y``,
``corners``, indexed by frame number (non-unique — multiple rows per
frame when multiple tags are detected, including duplicate tag IDs).
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

from yoto._types import BBoxArray, GrayImage, Image as ImageType
from yoto.constants import VIEW_COLOR_CLASSIFIED
from yoto.constants import (
    CLF_LOGITS_SUFFIX,
    COL_BOX_X1,
    COL_BOX_X2,
    COL_BOX_Y1,
    COL_BOX_Y2,
    COL_CENTER_X,
    COL_CENTER_Y,
    COL_CLF_BIT_MARGIN,
    COL_CLF_CONFIDENCE,
    COL_CLF_TAG_ID,
    COL_CLF_TAG_LOGIT,
    COL_CLF_TAG_PROB,
    CORNER_COLS,
    CORNER_DTYPE,
    PICKLE_EXT,
    PICKLE_EXTS,
    COL_FRAME,
    DEFAULT_APRILTAG_THREADS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BLUR,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_CONTRAST_FACTOR,
    DEFAULT_DECODE_SHARPENING,
    DEFAULT_DECIMATE,
    DEFAULT_DETECTOR_THREADS,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_DETECTIONS,
    DEFAULT_MAX_HAMMING,
    DEFAULT_MAX_TAG_OFFSET_RATIO,
    MIN_CROP_DECIMATE_FACTOR,
    DEFAULT_PAD_RATIO,
    DEFAULT_QTP_DEGLITCH,
    DEFAULT_REFINE_EDGES,
    DEFAULT_TAG_FAMILY,
    DEFAULT_TARGET_SIZE,
    DEFAULT_UNSHARP_AMOUNT,
    DEFAULT_UNSHARP_KERNEL,
    DEFAULT_UNSHARP_SIGMA,
    FAST_CONTRAST_FACTOR,
    FAST_CV2_ALPHA,
    FAST_CV2_BETA,
    FAST_DECODE_SHARPENING,
    FAST_DECIMATE,
    FAST_UNSHARP_AMOUNT,
    FAST_UNSHARP_KERNEL,
    FAST_UNSHARP_SIGMA,
    DEFAULT_WEIGHTS,
    IMAGE_EXTENSIONS,
    TRACKING_DIR,
    TRACKING_SUBDIRS,
    MAX_VALID_TAG_ID,
    default_max_tag_id_for_family,
)
from yoto.tag_decode import (
    classify_crops,
    crop_pad_of,
    crop_px_of,
    gather_boxes,
    load_classifier,
    pack_logits,
    restrict_codebook,
    tta_of,
)
from yoto.exceptions import ModelLoadError
from yoto.io import corner_row, strip_pickle_ext
from yoto.image_processing import (
    contrast_enhance_cv2,
    contrast_enhance_pil,
    unsharp_mask,
    wiener_deconvolve,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_apriltag_params_simple() -> dict[str, Any]:
    """Return the default parameter dict for the *simple* pipeline."""
    return {
        "threads": DEFAULT_APRILTAG_THREADS,
        "decimate": DEFAULT_DECIMATE,
        "blur": DEFAULT_BLUR,
        "refine_edges": DEFAULT_REFINE_EDGES,
        "decode_sharpening": DEFAULT_DECODE_SHARPENING,
        "max_hamming": DEFAULT_MAX_HAMMING,
        "use_unsharp": True,
        "kernel_size": DEFAULT_UNSHARP_KERNEL,
        "sigma": DEFAULT_UNSHARP_SIGMA,
        "amount": DEFAULT_UNSHARP_AMOUNT,
        "contrast_factor": DEFAULT_CONTRAST_FACTOR,
    }


def _build_apriltag_params_fast() -> dict[str, Any]:
    """Return the default parameter dict for the *fast* pipeline."""
    return {
        "threads": DEFAULT_APRILTAG_THREADS,
        "decimate": FAST_DECIMATE,
        "blur": DEFAULT_BLUR,
        "refine_edges": DEFAULT_REFINE_EDGES,
        "decode_sharpening": FAST_DECODE_SHARPENING,
        "max_hamming": DEFAULT_MAX_HAMMING,
        "use_unsharp": True,
        "kernel_size": FAST_UNSHARP_KERNEL,
        "sigma": FAST_UNSHARP_SIGMA,
        "amount": FAST_UNSHARP_AMOUNT,
        "contrast_method": "cv2",
        "contrast_factor": FAST_CONTRAST_FACTOR,
        "cv2_alpha": FAST_CV2_ALPHA,
        "cv2_beta": FAST_CV2_BETA,
    }


def fp16_predict_kwargs() -> dict[str, Any]:
    """FP16 inference kwargs for the installed Ultralytics version.

    ``half=True`` was renamed to ``quantize=16`` in Ultralytics 8.4.  The
    old name still works but logs a deprecation warning on *every*
    ``predict`` call, which floods a long ``yoto live`` session (one line
    per frame).  ``pyproject`` allows ``ultralytics>=8.0``, where
    ``quantize`` does not exist, so pick by capability rather than
    hardcoding either name.  Call once and reuse — not per frame.
    """
    from ultralytics.cfg import DEFAULT_CFG_DICT

    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def _create_detector(
    apriltag_params: dict[str, Any],
    family: str = DEFAULT_TAG_FAMILY,
) -> Any:
    """Instantiate the AprilTag detector from the LSEB fork.

    Parameters
    ----------
    apriltag_params : dict[str, Any]
        Detection parameters (``max_hamming``, ``decimate``, etc.).
    family : str
        Tag family string.

    Returns
    -------
    apriltag.apriltag
        Configured detector instance.
    """
    import apriltag  # type: ignore[import-untyped]

    return apriltag.apriltag(
        family=family,
        threads=DEFAULT_DETECTOR_THREADS,
        maxhamming=apriltag_params["max_hamming"],
        decimate=apriltag_params["decimate"],
        blur=apriltag_params["blur"],
        refine_edges=apriltag_params["refine_edges"],
        qtp_deglitch=DEFAULT_QTP_DEGLITCH,
        decode_sharpening=apriltag_params["decode_sharpening"],
    )


def _compute_crop_layout(
    boxes_np: BBoxArray,
    frame_h: int,
    frame_w: int,
    pad_ratio: float,
) -> tuple[
    list[tuple[int, int, int, int]],
    list[tuple[int, int]],
    list[int],
    tuple[int, int],
]:
    """Per-box clamped crop bounds + horizontal-strip composite layout.

    Pure CPU integer arithmetic — no pixel data.  Shared by the CPU
    cropper (:func:`_crop_and_pack`) and the GPU compositor
    (:func:`_build_composite_gpu`).

    Returns
    -------
    bounds : list[tuple[int, int, int, int]]
        Per-box ``(y1, y2, x1, x2)`` clamped to the frame.
    offsets_xy : list[tuple[int, int]]
        Per-box ``(x1, y1)`` in original-frame coordinates.
    canvas_x_offsets : list[int]
        Per-box starting x in the composite strip.
    composite_size : tuple[int, int]
        ``(strip_h, strip_w)``; ``(0, 0)`` when there are no boxes.
    """
    bounds: list[tuple[int, int, int, int]] = []
    offsets_xy: list[tuple[int, int]] = []

    if len(boxes_np) > 0:
        widths = boxes_np[:, 2] - boxes_np[:, 0]
        heights = boxes_np[:, 3] - boxes_np[:, 1]
        cap_x = int(round(pad_ratio * float(np.median(widths))))
        cap_y = int(round(pad_ratio * float(np.median(heights))))
    else:
        cap_x = cap_y = 0

    for box in boxes_np:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        pad_x = min(int(round(pad_ratio * (x2 - x1))), cap_x)
        pad_y = min(int(round(pad_ratio * (y2 - y1))), cap_y)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(frame_w, x2 + pad_x)
        y2 = min(frame_h, y2 + pad_y)
        bounds.append((y1, y2, x1, x2))
        offsets_xy.append((x1, y1))

    if not bounds:
        return [], [], [], (0, 0)

    strip_h = max(y2 - y1 for (y1, y2, _, _) in bounds)
    strip_w = sum(x2 - x1 for (_, _, x1, x2) in bounds)

    canvas_x_offsets: list[int] = []
    cursor = 0
    for _, _, x1, x2 in bounds:
        canvas_x_offsets.append(cursor)
        cursor += x2 - x1

    return bounds, offsets_xy, canvas_x_offsets, (strip_h, strip_w)


def _resolve_min_crop_px(apriltag_params: dict[str, Any], min_crop_px: int = 0) -> int:
    """Smallest crop side worth handing to the AprilTag decoder, in pixels.

    Scales with ``decimate`` because that is what makes a crop degenerate:
    the decoder shrinks the image by that factor before looking for
    quads, and a few pixels of result crashes the C library outright.
    *min_crop_px* may raise the floor — to drop anything smaller than a
    real tag, say — but never lower it, because below it the process
    dies rather than the frame failing.
    """
    decimate = float(apriltag_params.get("decimate", 1.0) or 1.0)
    floor = math.ceil(MIN_CROP_DECIMATE_FACTOR * max(1.0, decimate))
    return max(int(min_crop_px), floor)


def _crop_keep_mask(
    boxes_np: BBoxArray,
    frame_h: int,
    frame_w: int,
    pad_ratio: float,
    minimum: int,
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """Which boxes yield a crop big enough to decode, index-aligned to *boxes_np*.

    Measured on the **clamped** crop rather than the raw box: bounds are
    clipped to the frame, so a full-size box that straddles an edge can
    still yield a one-pixel crop.  Filtering on box size alone would let
    that through.
    """
    if len(boxes_np) == 0:
        return np.zeros(0, dtype=bool)
    bounds, _, _, _ = _compute_crop_layout(boxes_np, frame_h, frame_w, pad_ratio)
    return np.array(
        [(y2 - y1) >= minimum and (x2 - x1) >= minimum for (y1, y2, x1, x2) in bounds],
        dtype=bool,
    )


def _crop_and_pack(
    frame: ImageType,
    boxes_np: BBoxArray,
    pad_ratio: float,
) -> tuple[
    list[np.ndarray[Any, np.dtype[np.uint8]]],
    list[tuple[int, int]],
    np.ndarray[Any, np.dtype[np.uint8]] | None,
    list[int],
]:
    """Crop detected regions and pack them into a single wide strip.

    Returns
    -------
    tuple
        ``(crops, offsets_xy, composite_gray, canvas_x_offsets)`` where
        *composite_gray* is ``None`` when there are no detections.
    """
    frame_height, frame_width = frame.shape[:2]
    bounds, offsets_xy, canvas_x_offsets, composite_size = _compute_crop_layout(
        boxes_np, frame_height, frame_width, pad_ratio
    )

    if not bounds:
        return [], offsets_xy, None, []

    crops = [frame[y1:y2, x1:x2] for (y1, y2, x1, x2) in bounds]

    strip_h, strip_w = composite_size
    is_gray = frame.ndim == 2
    if is_gray:
        composite = np.zeros((strip_h, strip_w), dtype=np.uint8)
    else:
        composite = np.zeros((strip_h, strip_w, 3), dtype=np.uint8)

    for crop, dst_x in zip(crops, canvas_x_offsets):
        h, w = crop.shape[:2]
        composite[0:h, dst_x : dst_x + w] = crop

    if is_gray:
        composite_gray = composite
    else:
        composite_gray = cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY)

    return crops, offsets_xy, composite_gray, canvas_x_offsets


def _enhance_and_detect(
    composite_gray: GrayImage,
    apriltag_params: dict[str, Any],
    detector: Any,
    save_quads: bool = False,
) -> tuple[list[dict[str, Any]], list[np.ndarray[Any, np.dtype[np.float64]]]]:
    """Sharpen, enhance contrast, and run AprilTag detection.

    Returns
    -------
    tuple
        ``(tags, raw_quads)``.  Tags are the decoded detections from the
        AprilTag library.  Raw quads are 4x2 corner arrays for every
        quad the detector found, decoded or not — used downstream to
        recover missing detections in the cleaning step.
    """
    img = composite_gray
    upscale_factor = 1.0

    if apriltag_params.get("no_enhance", False):
        # Skip every sharpening / contrast / pre-processing stage and run the
        # detector directly on the raw grayscale crop.
        enhanced = img
    else:
        # Optional pre-stages (no-ops unless the preset enables them)
        if apriltag_params.get("invert", False):
            from yoto.image_processing import invert as _invert

            img = _invert(img)

        upscale_factor = float(apriltag_params.get("upscale", 1.0))
        if upscale_factor != 1.0:
            from yoto.image_processing import upscale as _upscale

            img = _upscale(
                img,
                factor=upscale_factor,
                interp=apriltag_params.get("upscale_interp", "lanczos"),
            )

        tone = apriltag_params.get("tone_map", "none")
        if tone and tone != "none":
            from yoto.image_processing import tone_map as _tone_map

            img = _tone_map(img, method=tone)

        if apriltag_params.get("use_gamma", False):
            from yoto.image_processing import gamma_correct

            img = gamma_correct(img, gamma=float(apriltag_params.get("gamma", 1.0)))

        if apriltag_params.get("use_median_blur", False):
            # key "median_ksize" matches the optimizer output; "median_kernel" is legacy
            k = int(
                apriltag_params.get(
                    "median_ksize", apriltag_params.get("median_kernel", 3)
                )
            )
            if k % 2 == 0:
                k += 1
            img = cv2.medianBlur(img, k)

        if apriltag_params.get("use_bilateral", False):
            img = cv2.bilateralFilter(
                img,
                d=int(apriltag_params.get("bilateral_d", 5)),
                sigmaColor=float(apriltag_params.get("bilateral_sigma_color", 50.0)),
                sigmaSpace=float(apriltag_params.get("bilateral_sigma_space", 50.0)),
            )

        if apriltag_params.get("use_wiener", False):
            img = wiener_deconvolve(
                img,
                psf_radius=float(apriltag_params.get("wiener_psf_radius", 2.0)),
                noise_level=float(apriltag_params.get("wiener_noise_level", 0.01)),
            )

        if apriltag_params.get("use_unsharp", False):
            ks = apriltag_params.get("kernel_size", DEFAULT_UNSHARP_KERNEL)
            if isinstance(ks, int):
                ks = (ks, ks)
            sharp = unsharp_mask(
                img,
                kernel_size=ks,
                sigma=apriltag_params.get("sigma", DEFAULT_UNSHARP_SIGMA),
                amount=apriltag_params.get("amount", DEFAULT_UNSHARP_AMOUNT),
            )
        else:
            sharp = img

        contrast_method = apriltag_params.get("contrast_method", "simple")
        if contrast_method == "cv2":
            enhanced = contrast_enhance_cv2(
                sharp,
                alpha=apriltag_params["cv2_alpha"],
                beta=apriltag_params["cv2_beta"],
            )
        elif contrast_method == "clahe":
            clahe = cv2.createCLAHE(
                clipLimit=float(apriltag_params.get("clahe_clip", 2.0)),
                tileGridSize=(
                    int(apriltag_params.get("clahe_grid", 8)),
                    int(apriltag_params.get("clahe_grid", 8)),
                ),
            )
            enhanced = clahe.apply(sharp)
        elif contrast_method == "adaptive":
            block = int(apriltag_params.get("adapt_block", 21))
            if block % 2 == 0:
                block += 1
            method_flag = (
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C
                if apriltag_params.get("adapt_gaussian", True)
                else cv2.ADAPTIVE_THRESH_MEAN_C
            )
            enhanced = cv2.adaptiveThreshold(
                sharp,
                255,
                method_flag,
                cv2.THRESH_BINARY,
                block,
                int(apriltag_params.get("adapt_C", 5)),
            )
        elif contrast_method == "none":
            enhanced = sharp
        else:  # "simple" or unknown
            enhanced = contrast_enhance_pil(
                sharp,
                factor=apriltag_params.get("contrast_factor", DEFAULT_CONTRAST_FACTOR),
            )

    # Last line of defence, measured on the image actually being decoded
    # rather than on the crop it came from — the enhancement chain above
    # can resize.  Below this the AprilTag C library divides by zero or
    # reads past its buffer and takes the process down with it, so a
    # frame that would decode nothing anyway is skipped instead.
    if min(enhanced.shape[:2]) < _resolve_min_crop_px(apriltag_params):
        return [], []

    tags: list[dict[str, Any]] = detector.detect(enhanced)

    raw_quads: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    if save_quads:
        # LSEB AprilTag fork exposes `raw_quads()`; older forks silently degrade.
        try:
            rq = detector.raw_quads()
        except (AttributeError, NotImplementedError):
            rq = None
        if rq:
            for q in rq:
                arr = np.asarray(q, dtype=float)
                if arr.shape == (4, 2):
                    raw_quads.append(arr)

    if upscale_factor != 1.0:
        for tag in tags:
            cx, cy = tag["center"]
            tag["center"] = (cx / upscale_factor, cy / upscale_factor)
            tag["lb-rb-rt-lt"] = tag["lb-rb-rt-lt"] / upscale_factor
        if save_quads:
            raw_quads = [q / upscale_factor for q in raw_quads]

    return tags, raw_quads


def _reproject_tags(
    tags: list[dict[str, Any]],
    crop_shapes: list[tuple[int, int]],
    canvas_x_offsets: list[int],
    offsets_xy: list[tuple[int, int]],
    boxes_np: BBoxArray,
    frame_idx: int,
    max_offset_ratio: float = DEFAULT_MAX_TAG_OFFSET_RATIO,
    max_tag_id: int = MAX_VALID_TAG_ID,
    silence_ids: np.ndarray[Any, np.dtype[np.int64]] | None = None,
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Map tag coordinates from the composite strip back to the full frame.

    For each decoded tag, bucket it back to its source YOLO crop via the
    composite x-coordinate, reproject the tag center and corners into
    full-frame coordinates, and append a detection row.  All detections
    are kept, including duplicate tag IDs (two YOLO crops decoding to the
    same ID); the raw long-format pkl preserves every row so the user can
    inspect them.

    Reject a tag if:
      * ``tag_id > max_tag_id`` — outside the family range.
      * The reprojected center is farther from the source YOLO box's
        center than ``max_offset_ratio * min(box_w, box_h)``.

    Parameters
    ----------
    tags : list[dict[str, Any]]
        Raw detections from AprilTag.
    crop_shapes : list[tuple[int, int]]
        (height, width) of each padded crop.
    canvas_x_offsets : list[int]
        X-offset of each crop in the composite strip.
    offsets_xy : list[tuple[int, int]]
        Top-left corner of each crop in the original frame.
    boxes_np : BBoxArray
        Original (unpadded) YOLO boxes ``(N, 4)`` xyxy in frame coords.
    frame_idx : int
        Frame number, stamped into every returned detection row.
    max_offset_ratio : float
        Maximum allowed tag-to-box-center distance, as a fraction of
        ``min(box_w, box_h)``.

    Returns
    -------
    tuple[dict[int, int], list[dict[str, Any]]]
        ``(decoded, detection_rows)`` where ``decoded`` maps
        ``crop_idx -> tag_id`` for accepted decodes and ``detection_rows``
        is one dict per accepted detection with keys
        ``frame``, ``tag_id``, ``center_x``, ``center_y``, ``corners``.
    """
    if not tags or not crop_shapes:
        return {}, []

    n_crops = len(crop_shapes)
    cum_widths = np.cumsum([s[1] for s in crop_shapes])

    # Stack the tag list into numpy arrays once.  Everything that's a
    # uniform per-tag scalar (center, id) becomes a vector; everything
    # else stays per-row.  All branches below operate on the whole batch.
    centers = np.array([t["center"] for t in tags], dtype=np.float64)  # (N, 2)
    tag_ids_arr = np.array([t["id"] for t in tags], dtype=np.int64)  # (N,)

    # Vectorized crop-bucket assignment.  ``searchsorted`` over the
    # whole batch in one call replaces N scalar ``np.searchsorted``
    # calls in the old per-tag loop.
    crop_idxs = np.searchsorted(cum_widths, centers[:, 0], side="right")

    # Mask: keep tags whose center landed inside a crop and whose id is
    # in the valid family range.  Out-of-bounds indices get clamped to
    # 0 for safe array lookups below — their ``valid`` slot stays False.
    valid = (crop_idxs < n_crops) & (tag_ids_arr <= max_tag_id)
    if silence_ids is not None and silence_ids.size:
        valid &= ~np.isin(tag_ids_arr, silence_ids)
    if not valid.any():
        return {}, []
    safe_idxs = np.where(valid, crop_idxs, 0)

    # Vectorized center reprojection to frame coordinates.
    canvas_x_arr = np.asarray(canvas_x_offsets, dtype=np.float64)
    offsets_x_arr = np.asarray([o[0] for o in offsets_xy], dtype=np.float64)
    offsets_y_arr = np.asarray([o[1] for o in offsets_xy], dtype=np.float64)
    abs_xs = offsets_x_arr[safe_idxs] + (centers[:, 0] - canvas_x_arr[safe_idxs])
    abs_ys = offsets_y_arr[safe_idxs] + centers[:, 1]

    # Vectorized box-center offset filter.  Skipped entirely when
    # disabled (``max_offset_ratio == inf`` from ``--no-tag-offset-filter``).
    if np.isfinite(max_offset_ratio):
        widths = boxes_np[:, 2] - boxes_np[:, 0]
        heights = boxes_np[:, 3] - boxes_np[:, 1]
        box_cx = (boxes_np[:, 0] + boxes_np[:, 2]) * 0.5
        box_cy = (boxes_np[:, 1] + boxes_np[:, 3]) * 0.5
        thresh_sq = (max_offset_ratio * np.minimum(widths, heights)) ** 2
        dx = abs_xs - box_cx[safe_idxs]
        dy = abs_ys - box_cy[safe_idxs]
        valid &= (dx * dx + dy * dy) <= thresh_sq[safe_idxs]
        if not valid.any():
            return {}, []

    # Vectorized corner reprojection.  Stack to (N, 4, 2), then add the
    # per-tag x/y offset broadcast across the 4 corners.
    all_corners = np.stack([t["lb-rb-rt-lt"] for t in tags], axis=0).astype(
        np.float64, copy=True
    )
    x_offs = offsets_x_arr[safe_idxs] - canvas_x_arr[safe_idxs]
    y_offs = offsets_y_arr[safe_idxs]
    all_corners[:, :, 0] += x_offs[:, np.newaxis]
    all_corners[:, :, 1] += y_offs[:, np.newaxis]

    # Final collection loop.  Every accepted detection becomes a row dict;
    # duplicate tag IDs are kept (multiple rows for the same tag_id in the
    # same frame) so the raw long-format pkl preserves all detections.
    decoded: dict[int, int] = {}
    detection_rows: list[dict[str, Any]] = []
    abs_xs_list = abs_xs.tolist()
    abs_ys_list = abs_ys.tolist()
    crop_idxs_list = safe_idxs.tolist()
    tag_ids_list = tag_ids_arr.tolist()
    accepted = np.flatnonzero(valid).tolist()
    for i in accepted:
        crop_idx = crop_idxs_list[i]
        tag_id = tag_ids_list[i]
        detection_rows.append(
            {
                COL_FRAME: frame_idx,
                "tag_id": tag_id,
                COL_CENTER_X: abs_xs_list[i],
                COL_CENTER_Y: abs_ys_list[i],
                **corner_row(all_corners[i]),
            }
        )
        decoded[crop_idx] = tag_id

    return decoded, detection_rows


def _filter_and_reproject_quads(
    raw_quads: list[np.ndarray[Any, np.dtype[np.float64]]],
    decoded_crops: set[int] | dict[int, int],
    crop_shapes: list[tuple[int, int]],
    cum_widths: np.ndarray[Any, np.dtype[np.int64]],
    canvas_x_offsets: list[int],
    offsets_xy: list[tuple[int, int]],
    frame_idx: int,
) -> list[dict[str, Any]]:
    """Map undecoded raw quads back to original-frame coordinates.

    A crop's quad is kept only if (a) no decoded tag came from that
    crop and (b) exactly one quad fell inside it — both conditions
    keep ambiguous cases out of downstream cleaning.
    """
    if not raw_quads or not crop_shapes:
        return []

    by_crop: dict[int, list[np.ndarray[Any, np.dtype[np.float64]]]] = {}
    for q in raw_quads:
        qcx = float(q[:, 0].mean())
        idx = int(np.searchsorted(cum_widths, qcx, side="right"))
        if idx >= len(crop_shapes):
            continue
        by_crop.setdefault(idx, []).append(q)

    rows: list[dict[str, Any]] = []
    for idx, quads in by_crop.items():
        if idx in decoded_crops or len(quads) != 1:
            continue
        q = quads[0]
        crop_x0 = canvas_x_offsets[idx]
        x_off, y_off = offsets_xy[idx]
        abs_corners = q.copy()
        abs_corners[:, 0] += x_off - crop_x0
        abs_corners[:, 1] += y_off
        rows.append(
            {
                COL_FRAME: frame_idx,
                COL_CENTER_X: float(abs_corners[:, 0].mean()),
                COL_CENTER_Y: float(abs_corners[:, 1].mean()),
                **corner_row(abs_corners),
            }
        )
    return rows


def _collect_all_yolo_boxes(
    boxes_np: BBoxArray,
    confs_np: np.ndarray[Any, np.dtype[np.float32]] | None,
    decoded_tag_ids: dict[int, int],
    frame_idx: int,
    clf: tuple[Any, Any, Any, Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return one row per YOLO box (decoded or not).

    Each row carries the box geometry, confidence, a ``decoded`` flag
    and the ``tag_id`` produced when decoding succeeded (``-1`` when
    undecoded).  This sidecar is a strict superset of the main
    decoded-tags pickle: rows with ``decoded == False`` are the YOLO-fill
    source consumed by ``yoto clean``, and rows with ``decoded == True``
    document which YOLO box produced each entry in the main pickle.

    ``clf`` is the optional classifier output for this frame, as
    ``(tag_id, confidence, tag_prob, bit_margin, tag_logit)`` arrays in box
    order.  It is recorded unthresholded: ``detect`` reads, ``clean`` decides.

    The confidence is the product of the identity margin and the presence
    probability, so both factors are stored beside it -- otherwise "certainly
    a tag but unreadable" cannot be told apart from "readable but probably not
    a tag".  Both are stored *before* their sigmoid as well, because both
    saturate: a presence logit of +8 and one of +37 are indistinguishable once
    squashed, and the gap between them is the whole signal.
    """
    rows: list[dict[str, Any]] = []
    for i, box in enumerate(boxes_np):
        x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        tag_id = decoded_tag_ids.get(i, -1)
        row = {
            COL_FRAME: frame_idx,
            COL_BOX_X1: x1,
            COL_BOX_Y1: y1,
            COL_BOX_X2: x2,
            COL_BOX_Y2: y2,
            COL_CENTER_X: 0.5 * (x1 + x2),
            COL_CENTER_Y: 0.5 * (y1 + y2),
            "confidence": (
                float(confs_np[i]) if confs_np is not None else float("nan")
            ),
            "decoded": tag_id != -1,
            "tag_id": tag_id,
        }
        if clf is not None:
            clf_ids, clf_conf, clf_prob, clf_margin, clf_logit = clf
            row[COL_CLF_TAG_ID] = int(clf_ids[i])
            row[COL_CLF_CONFIDENCE] = float(clf_conf[i])
            row[COL_CLF_TAG_PROB] = float(clf_prob[i])
            row[COL_CLF_BIT_MARGIN] = float(clf_margin[i])
            row[COL_CLF_TAG_LOGIT] = float(clf_logit[i])
        rows.append(row)
    return rows


def _process_frame_cpu(
    frame_idx: int,
    frame: ImageType,
    boxes_np: BBoxArray,
    frame_width: int,
    frame_height: int,
    pad_ratio: float,
    apriltag_params: dict[str, Any],
    detector: Any,
    confs_np: np.ndarray[Any, np.dtype[np.float32]] | None = None,
    max_offset_ratio: float = DEFAULT_MAX_TAG_OFFSET_RATIO,
    max_tag_id: int = MAX_VALID_TAG_ID,
    silence_ids: np.ndarray[Any, np.dtype[np.int64]] | None = None,
    save_yolo: bool = True,
    save_quads: bool = False,
    min_crop_px: int = 0,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Full CPU-side work for one frame: crop, pack, enhance, detect, reproject.

    Designed to run in a worker thread so it can overlap with the next
    frame's GPU inference.

    Returns
    -------
    tuple
        ``(detection_rows, quad_rows, all_yolo_rows)``.  ``detection_rows``
        is one dict per accepted AprilTag decode with keys
        ``frame``, ``tag_id``, ``center_x``, ``center_y``, ``corners`` —
        duplicate tag IDs are kept as separate rows; ``quad_rows`` lists
        surviving raw AprilTag quads from undecoded crops;
        ``all_yolo_rows`` lists *every* YOLO box with its confidence,
        a ``decoded`` flag, and the resulting ``tag_id`` (``-1`` when
        undecoded).  The undecoded subset of ``all_yolo_rows`` is the
        YOLO-fill source consumed by ``yoto clean``.
    """
    # Drop boxes whose clamped crop is too small to decode before they
    # reach the C library, which dies on a degenerate image rather than
    # returning nothing.  The kept subset drives cropping and decoding;
    # ``boxes_np`` stays whole, because the ``_yolo`` sidecar is a record
    # of what YOLO emitted, not of what we chose to decode.
    keep = _crop_keep_mask(
        boxes_np,
        frame_height,
        frame_width,
        pad_ratio,
        _resolve_min_crop_px(apriltag_params, min_crop_px),
    )
    kept_boxes = boxes_np[keep] if len(boxes_np) else boxes_np

    crops, offsets_xy, composite_gray, canvas_x_offsets = _crop_and_pack(
        frame, kept_boxes, pad_ratio
    )

    if composite_gray is None:
        # Nothing decodable this frame — but any boxes YOLO did emit
        # still belong in the sidecar.
        empty: dict[int, int] = {}
        return (
            [],
            [],
            (
                _collect_all_yolo_boxes(boxes_np, confs_np, empty, frame_idx)
                if save_yolo
                else []
            ),
        )

    tags, raw_quads = _enhance_and_detect(
        composite_gray, apriltag_params, detector, save_quads=save_quads
    )
    crop_shapes = [c.shape[:2] for c in crops]
    decoded_tag_ids, detection_rows = _reproject_tags(
        tags,
        crop_shapes,
        canvas_x_offsets,
        offsets_xy,
        kept_boxes,
        frame_idx,
        max_offset_ratio=max_offset_ratio,
        max_tag_id=max_tag_id,
        silence_ids=silence_ids,
    )

    quad_rows: list[dict[str, Any]] = []
    if save_quads:
        cum_widths = np.cumsum([w for (_, w) in crop_shapes])
        quad_rows = _filter_and_reproject_quads(
            raw_quads,
            decoded_tag_ids,
            crop_shapes,
            cum_widths,
            canvas_x_offsets,
            offsets_xy,
            frame_idx,
        )

    all_yolo_rows: list[dict[str, Any]] = []
    if save_yolo:
        # ``decoded_tag_ids`` is keyed by position in ``kept_boxes``,
        # while the sidecar is written from every original box.  Without
        # this remap, dropping one box would credit each decode to the
        # wrong row from that point on.
        original = np.flatnonzero(keep)
        all_yolo_rows = _collect_all_yolo_boxes(
            boxes_np,
            confs_np,
            {int(original[i]): tag_id for i, tag_id in decoded_tag_ids.items()},
            frame_idx,
        )

    return detection_rows, quad_rows, all_yolo_rows


def _process_frame_full(
    frame_idx: int,
    frame: ImageType,
    apriltag_params: dict[str, Any],
    detector: Any,
    max_tag_id: int = MAX_VALID_TAG_ID,
) -> list[dict[str, Any]]:
    """Run AprilTag detection on the full frame without YOLO cropping.

    Used by the ``no_yolo`` path in both video and image detection.
    Returns one dict per detection; duplicate tag IDs are kept as
    separate rows.
    """
    gray: GrayImage = (
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    )
    tags, _ = _enhance_and_detect(gray, apriltag_params, detector, save_quads=False)

    detection_rows: list[dict[str, Any]] = []
    for tag in tags:
        tag_id: int = tag["id"]
        if tag_id > max_tag_id:
            continue
        cx, cy = tag["center"]
        detection_rows.append(
            {
                COL_FRAME: frame_idx,
                "tag_id": tag_id,
                COL_CENTER_X: cx,
                COL_CENTER_Y: cy,
                **corner_row(tag["lb-rb-rt-lt"]),
            }
        )
    return detection_rows


def _draw_image_overlay(
    image: ImageType,
    boxes_np: BBoxArray,
    detection_rows: list[dict[str, Any]],
    *,
    show_boxes: bool = True,
    show_quads: bool = True,
    show_ids: bool = True,
    estimate_rows: list[dict[str, Any]] | None = None,
    names: dict[int, str] | None = None,
) -> np.ndarray[Any, np.dtype[np.uint8]]:
    """Draw YOLO boxes and AprilTag detections onto *image*, return BGR result.

    The three ``show_*`` flags select which layers to draw; they all
    default to on, so callers that want the full overlay need not pass
    them.  The live view lets the operator turn each layer off.

    *estimate_rows* is the live track estimator's answer for this frame —
    dicts of ``tag_id``, ``center_x``, ``center_y`` and ``source``.  Only
    the inferred sources are drawn: a ``decoded`` position is already in
    *detection_rows*, and drawing it twice would just thicken the marker.
    Neither a filled nor a predicted position has corners, so neither
    gets a quad.  The layer rides ``show_ids`` rather than adding another
    toggle.

    *names* relabels a tag on screen — ``{99: "Lucie"}`` draws "Lucie"
    where "99" would go.  Display only: the caller's rows, the pickle and
    every provenance field keep the numeric ID, and a tag with no entry
    keeps its number.
    """

    def _label(tag_id: Any) -> str:
        if names:
            try:
                return names.get(int(tag_id), str(tag_id))
            except (TypeError, ValueError):
                return str(tag_id)
        return str(tag_id)

    out: np.ndarray[Any, np.dtype[np.uint8]] = (
        image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    )

    if show_boxes:
        for box in boxes_np:
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 100, 0), 2)

    for row in detection_rows:
        tag_id = row["tag_id"]
        cx = row.get(COL_CENTER_X)
        cy = row.get(COL_CENTER_Y)
        if show_quads and all(c in row for c in CORNER_COLS):
            pts = np.array([row[c] for c in CORNER_COLS]).astype(int).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], isClosed=True, color=(0, 200, 255), thickness=2)
        if show_ids and cx is not None and cy is not None:
            ix, iy = int(cx), int(cy)
            cv2.circle(out, (ix, iy), 6, (0, 255, 0), -1)
            cv2.putText(
                out,
                _label(tag_id),
                (ix + 8, iy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    if show_ids:
        for row in estimate_rows or []:
            source = row.get("source")
            if source not in ("yolo", "predicted", "classified"):
                continue
            cx = row.get(COL_CENTER_X)
            cy = row.get(COL_CENTER_Y)
            if cx is None or cy is None:
                continue
            ix, iy = int(cx), int(cy)
            if source == "yolo":
                # The colour already used for YOLO boxes, so a filled
                # position reads as "this came from a box" with no legend.
                colour = (255, 100, 0)
                thickness = -1
            elif source == "classified":
                colour = VIEW_COLOR_CLASSIFIED
                thickness = -1
            else:
                colour = (0, 160, 0)
                thickness = 2
            cv2.circle(out, (ix, iy), 6, colour, thickness)
            cv2.putText(
                out,
                _label(row.get("tag_id")),
                (ix + 8, iy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colour,
                2,
                cv2.LINE_AA,
            )

    return out


def _process_frame_precomposited(
    frame_idx: int,
    composite_gray: np.ndarray[Any, np.dtype[np.uint8]] | None,
    crop_shapes: list[tuple[int, int]],
    offsets_xy: list[tuple[int, int]],
    canvas_x_offsets: list[int],
    boxes_np: BBoxArray,
    apriltag_params: dict[str, Any],
    detector: Any,
    confs_np: np.ndarray[Any, np.dtype[np.float32]] | None = None,
    max_offset_ratio: float = DEFAULT_MAX_TAG_OFFSET_RATIO,
    max_tag_id: int = MAX_VALID_TAG_ID,
    silence_ids: np.ndarray[Any, np.dtype[np.int64]] | None = None,
    save_yolo: bool = True,
    save_quads: bool = False,
    clf: tuple[Any, Any, Any, Any, Any] | None = None,
    no_apriltag: bool = False,
    keep: np.ndarray[Any, np.dtype[np.bool_]] | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """CPU-side work for one frame whose composite was already built on GPU.

    Same outputs as :func:`_process_frame_cpu`; skips :func:`_crop_and_pack`
    because the composite and layout metadata are precomputed upstream.

    *keep* is the minimum-crop-size mask the compositor applied, aligned
    to *boxes_np*.  The layout metadata describes only the kept boxes,
    so reprojection uses that subset while the ``_yolo`` sidecar is still
    written from every box YOLO emitted.
    """
    if no_apriltag:
        # TEMPORARY diagnostic path: no decoder, so no tag ids and no quads.
        # The YOLO boxes and the classifier columns are still produced, which
        # is the point -- it isolates the classifier from the AprilTag pass.
        decoded_tag_ids: dict[int, int] = {}
        detection_rows: list[dict[str, Any]] = []
        quad_rows: list[dict[str, Any]] = []
        all_yolo_rows = (
            _collect_all_yolo_boxes(boxes_np, confs_np, {}, frame_idx, clf=clf)
            if save_yolo
            else []
        )
        return detection_rows, quad_rows, all_yolo_rows
    kept_boxes = boxes_np if keep is None else boxes_np[keep]

    if composite_gray is None:
        # Nothing decodable this frame — but any boxes YOLO did emit
        # still belong in the sidecar.
        empty: dict[int, int] = {}
        return (
            [],
            [],
            (
                _collect_all_yolo_boxes(boxes_np, confs_np, empty, frame_idx, clf=clf)
                if save_yolo
                else []
            ),
        )

    tags, raw_quads = _enhance_and_detect(
        composite_gray, apriltag_params, detector, save_quads=save_quads
    )
    decoded_tag_ids, detection_rows = _reproject_tags(
        tags,
        crop_shapes,
        canvas_x_offsets,
        offsets_xy,
        kept_boxes,
        frame_idx,
        max_offset_ratio=max_offset_ratio,
        max_tag_id=max_tag_id,
        silence_ids=silence_ids,
    )

    quad_rows = []
    if save_quads:
        cum_widths = np.cumsum([w for (_, w) in crop_shapes])
        quad_rows = _filter_and_reproject_quads(
            raw_quads,
            decoded_tag_ids,
            crop_shapes,
            cum_widths,
            canvas_x_offsets,
            offsets_xy,
            frame_idx,
        )

    all_yolo_rows: list[dict[str, Any]] = []
    if save_yolo:
        # Same remap as the CPU path: decode indices are positions in
        # the kept subset, sidecar rows are positions in every box.
        original = np.arange(len(boxes_np)) if keep is None else np.flatnonzero(keep)
        all_yolo_rows = _collect_all_yolo_boxes(
            boxes_np,
            confs_np,
            {int(original[i]): tag_id for i, tag_id in decoded_tag_ids.items()},
            frame_idx,
            clf=clf,
        )

    return detection_rows, quad_rows, all_yolo_rows


# ---------------------------------------------------------------------------
# NVDEC helpers (fast pipeline only)
# ---------------------------------------------------------------------------


class _NvdecResult:
    """Minimal stand-in for an Ultralytics ``Results`` object.

    Carries the precomputed composite strip (grayscale numpy) plus the
    layout metadata needed for tag reprojection, the CPU-side YOLO box
    arrays, and a ``.speed`` dict of per-stage GPU timings.  The fast
    pipeline now builds the composite on GPU and transfers only that
    small strip per frame instead of the full Y plane.
    """

    __slots__ = (
        "composite",
        "crop_shapes",
        "offsets_xy",
        "canvas_x_offsets",
        "boxes",
        "keep",
        "speed",
        "clf",
    )

    def __init__(
        self,
        composite: np.ndarray[Any, np.dtype[np.uint8]] | None,
        crop_shapes: list[tuple[int, int]],
        offsets_xy: list[tuple[int, int]],
        canvas_x_offsets: list[int],
        xyxy: np.ndarray[Any, np.dtype[np.float32]],
        conf: np.ndarray[Any, np.dtype[np.float32]],
        speed: dict[str, float],
        clf: tuple[Any, Any, Any, Any] | None = None,
        keep: np.ndarray[Any, np.dtype[np.bool_]] | None = None,
    ) -> None:
        #: ``(tag_id, confidence, tag_prob, logits)`` for this frame's boxes,
        #: or None when no classifier was given.
        self.clf = clf
        self.composite = composite
        self.crop_shapes = crop_shapes
        self.offsets_xy = offsets_xy
        self.canvas_x_offsets = canvas_x_offsets
        self.boxes = type("_Boxes", (), {"xyxy": xyxy, "conf": conf})()
        #: Minimum-crop-size mask, aligned to ``boxes.xyxy``.  The layout
        #: fields above describe only the boxes this keeps.
        self.keep = keep
        self.speed = speed


def _build_composite_gpu(
    y_gpu: Any,
    bounds: list[tuple[int, int, int, int]],
    canvas_x_offsets: list[int],
    composite_size: tuple[int, int],
) -> Any:
    """Pack variable-size crops from a GPU Y-plane tensor into one strip.

    Slice-assigns each ``(y1:y2, x1:x2)`` region of ``y_gpu`` into the
    composite at its ``canvas_x_offsets`` location, with the top of the
    strip as the anchor (matches the CPU :func:`_crop_and_pack` layout).
    Returns the GPU composite tensor; caller is responsible for the
    ``.cpu()`` transfer.
    """
    import torch

    strip_h, strip_w = composite_size
    if strip_h == 0 or strip_w == 0:
        return None
    composite = torch.zeros(strip_h, strip_w, dtype=torch.uint8, device=y_gpu.device)
    for (y1, y2, x1, x2), dst_x in zip(bounds, canvas_x_offsets):
        h = y2 - y1
        w = x2 - x1
        composite[:h, dst_x : dst_x + w] = y_gpu[y1:y2, x1:x2]
    return composite


def _nv12_to_model_input(
    nv12: Any,
    h: int,
    w: int,
    target: int,
) -> Any:
    """Convert a ``(3*H/2, W)`` NV12 CUDA tensor to a ``(3, T, T)`` float16 tensor.

    Uses BT.601 colour conversion.  Aspect ratio is preserved only when
    the source is square (which is the case for 4512x4512 ant videos).

    Parameters
    ----------
    nv12 : torch.Tensor
        Raw NV12 frame on GPU.
    h : int
        Frame height.
    w : int
        Frame width.
    target : int
        Square side length for the model input.

    Returns
    -------
    torch.Tensor
        ``(3, target, target)`` float16 RGB tensor in ``[0, 1]``.
    """
    import torch
    import torch.nn.functional as F

    y = nv12[:h, :].float().mul_(1.0 / 255.0)
    uv = nv12[h:, :].view(h // 2, w // 2, 2).float().mul_(1.0 / 255.0)

    y_ = F.interpolate(
        y[None, None],
        size=(target, target),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    uv_ = F.interpolate(
        uv.permute(2, 0, 1)[None],
        size=(target, target),
        mode="bilinear",
        align_corners=False,
    )[0]

    u = uv_[0].sub_(0.5)
    v = uv_[1].sub_(0.5)

    r = y_ + 1.402 * v
    g = y_ - 0.344 * u - 0.714 * v
    b = y_ + 1.772 * u

    return torch.stack([r, g, b], dim=0).clamp_(0, 1)


class _TRTModule:
    """Direct TensorRT engine loader for ``.engine`` / ``.trt`` weights.

    Ultralytics' ``AutoBackend`` manages internal CUDA binding addresses
    that become corrupted when the backbone is called directly as
    ``model.model(tensor)`` outside its ``predict`` loop.  That surfaces
    as ``CUDA_ERROR_ILLEGAL_ADDRESS`` inside TensorRT's ``executeV2`` and
    poisons the CUDA context — which in turn crashes ``PyNvVideoCodec``'s
    NVDEC decoder.

    This class bypasses ultralytics entirely: it strips ultralytics'
    metadata prefix (4-byte LE length + UTF-8 JSON) from the engine
    file, deserializes the raw TRT engine, and exposes a
    ``__call__(tensor) -> tensor`` interface that matches the YOLO
    backbone, so ``_pynvdec_predict`` works unchanged for both paths.

    The engine must be exported with ``dynamic=True`` to accept variable
    batch sizes:

    .. code-block:: bash

        yolo export model=yolo.pt format=engine imgsz=1024 \\
            half=True batch=20 dynamic=True
    """

    def __init__(self, engine_path: str) -> None:
        import json
        import struct

        import tensorrt as trt  # type: ignore[import-not-found]
        import torch

        with open(engine_path, "rb") as f:
            meta_len = struct.unpack("<I", f.read(4))[0]
            meta_json = f.read(meta_len).decode("utf-8")
            engine_data = f.read()
        self._meta = json.loads(meta_json)
        self.names: dict[int, str] = self._meta.get("names", {})
        self.nc: int = len(self.names) or 1

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        if self.engine is None:
            # TensorRT writes the real reason to its Logger (see stderr).
            # The most common cause is a TRT version mismatch between the
            # engine and the installed tensorrt; engines are not portable
            # across TRT versions or GPUs.
            raise RuntimeError(
                f"TensorRT failed to deserialize {engine_path} "
                f"(installed tensorrt {trt.__version__}). "
                "See the [TRT] [E] line above for details. If it says "
                "'engine plan file is not compatible', re-export on this "
                "machine: `yolo export model=<MODEL>.pt format=engine "
                "imgsz=1024 half=True batch=20 dynamic=True`."
            )
        self.context = self.engine.create_execution_context()
        # Dedicated non-default stream avoids TRT's extra
        # cudaStreamSynchronize overhead on the default stream.
        self._stream = torch.cuda.Stream()

    def __call__(self, x: Any) -> Any:
        import torch

        # The caller produces ``x`` on the current (usually default) CUDA
        # stream.  TRT runs on self._stream, and any half->float cast
        # must also run on self._stream so the cast + TRT read share one
        # stream.  We therefore:
        #   1. make self._stream wait for the current stream (so the
        #      original x is fully produced before we read it),
        #   2. do the cast + TRT enqueue on self._stream,
        #   3. CPU-synchronize on self._stream so the caller can read
        #      ``output`` on whatever stream it likes.
        # Without step (1), TRT sporadically read half-written input
        # memory and produced a batch of zero detections — the cause of
        # the "all IDs disappear for a few frames" bug.
        current = torch.cuda.current_stream(x.device)
        self._stream.wait_stream(current)
        with torch.cuda.stream(self._stream):
            if x.dtype != torch.float32:
                x = x.float()
            x = x.contiguous()
            B, C, H, W = x.shape
            self.context.set_input_shape("images", (B, C, H, W))
            out_shape = self.context.get_tensor_shape("output0")
            output = torch.empty(tuple(out_shape), dtype=torch.float32, device=x.device)
            self.context.set_tensor_address("images", x.data_ptr())
            self.context.set_tensor_address("output0", output.data_ptr())
            self.context.execute_async_v3(self._stream.cuda_stream)
        self._stream.synchronize()
        return output


class _ONNXModule:
    """Direct ONNX Runtime loader for ``.onnx`` weights.

    Uses the CUDA execution provider with ``IOBinding`` so the input
    tensor stays on GPU (zero-copy via ``data_ptr()``).  Only the much
    smaller output is copied back through CPU.  Exposes the same
    ``__call__(tensor) -> tensor`` interface as ``_TRTModule``.
    """

    def __init__(self, onnx_path: str) -> None:
        import ast

        import onnxruntime as ort  # type: ignore[import-not-found]

        providers = [
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError(
                "onnxruntime could not use CUDAExecutionProvider. Install "
                "`onnxruntime-gpu` and ensure CUDA/cuDNN versions match."
            )

        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self._input_name = inp.name
        self._output_name = out.name
        self._fp16 = inp.type == "tensor(float16)"

        # Ultralytics embeds class names in the ONNX custom metadata map.
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names: dict[int, str] = {}
        if "names" in meta:
            try:
                self.names = ast.literal_eval(meta["names"])
            except (ValueError, SyntaxError):
                pass
        self.nc: int = len(self.names) or 1

    def __call__(self, x: Any) -> Any:
        import numpy as np
        import torch

        x = (x.half() if self._fp16 else x.float()).contiguous()
        np_dtype = np.float16 if self._fp16 else np.float32

        io = self.session.io_binding()
        io.bind_input(
            name=self._input_name,
            device_type="cuda",
            device_id=0,
            element_type=np_dtype,
            shape=tuple(x.shape),
            buffer_ptr=x.data_ptr(),
        )
        io.bind_output(self._output_name, device_type="cuda", device_id=0)
        self.session.run_with_iobinding(io)
        # Output is tiny compared to the image input; CPU hop is cheap.
        out_np = io.get_outputs()[0].numpy()
        return torch.from_numpy(out_np).to(x.device)


def _custom_nms(
    preds: Any,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    nc: int,
) -> list[Any]:
    """In-house NMS for the fast pipeline.

    Mirrors the call signature and output contract of
    ``ultralytics.utils.nms.non_max_suppression`` so it slots in
    unchanged at the call site, but uses a single
    :func:`torchvision.ops.batched_nms` per image instead of
    Ultralytics' Python + many-small-kernel implementation.

    Owning the NMS path also frees us from waiting on Ultralytics for
    output-shape changes between YOLO releases.

    Parameters
    ----------
    preds : Tensor
        Raw YOLO-detect output, shape ``(B, 4 + nc, A)`` or
        ``(B, A, 4 + nc)``.  First 4 channels are ``xywh`` in model-input
        pixel space; remaining ``nc`` are per-class scores (already
        sigmoid'd by the head).
    conf_thres, iou_thres : float
        Confidence and IoU thresholds.
    max_det : int
        Cap on detections kept per image (post-NMS).
    nc : int
        Number of classes.

    Returns
    -------
    list[Tensor]
        Per-image ``(M, 6)`` tensors with columns
        ``[x1, y1, x2, y2, conf, cls]``, sorted by descending
        confidence.  Empty ``(0, 6)`` tensor when nothing survives.
    """
    import torch
    from torchvision.ops import batched_nms  # type: ignore[import-untyped]

    # Normalise to (B, A, 4 + nc): per-anchor leading the channel axis.
    if preds.shape[1] == 4 + nc and preds.shape[2] != 4 + nc:
        preds = preds.transpose(1, 2)

    bsz = preds.shape[0]
    out: list[Any] = []
    for b in range(bsz):
        x = preds[b]  # (A, 4 + nc)
        xywh = x[:, :4]
        scores = x[:, 4 : 4 + nc]
        conf, cls = scores.max(dim=1)

        keep = conf >= conf_thres
        if not keep.any():
            out.append(x.new_zeros((0, 6)))
            continue

        xywh = xywh[keep]
        conf = conf[keep]
        cls = cls[keep]

        half_w = xywh[:, 2] * 0.5
        half_h = xywh[:, 3] * 0.5
        xyxy = torch.stack(
            [
                xywh[:, 0] - half_w,
                xywh[:, 1] - half_h,
                xywh[:, 0] + half_w,
                xywh[:, 1] + half_h,
            ],
            dim=1,
        )

        # batched_nms returns indices sorted by descending score.
        keep_idx = batched_nms(xyxy.float(), conf, cls, iou_thres)[:max_det]
        out.append(
            torch.cat(
                [
                    xyxy[keep_idx],
                    conf[keep_idx].unsqueeze(1),
                    cls[keep_idx].float().unsqueeze(1),
                ],
                dim=1,
            )
        )
    return out


def _pynvdec_predict(
    video_path: str,
    model_module: Any,
    conf_thres: float,
    iou_thres: float,
    batch_size: int,
    pad_ratio: float,
    target_size: int = DEFAULT_TARGET_SIZE,
    max_det: int = DEFAULT_MAX_DETECTIONS,
    nc: int = 1,
    debug: bool = False,
    classifier: dict[str, Any] | None = None,
    skip_composite: bool = False,
    apriltag_params: dict[str, Any] | None = None,
    min_crop_px: int = 0,
) -> Iterator[_NvdecResult]:
    """Drop-in generator replacement for ``model.predict(stream=True)``.

    Uses NVDEC hardware decoding and keeps the full BGR frame on the GPU.
    Only the grayscale Y plane is copied to CPU for the AprilTag path.

    Parameters
    ----------
    video_path : str
        Path to the input video file.
    model_module : torch.nn.Module
        Raw YOLO backbone, already ``.eval().half().cuda()``.
    conf_thres : float
        Confidence threshold for NMS.
    iou_thres : float
        IoU threshold for NMS.
    batch_size : int
        Number of frames decoded per batch.
    target_size : int
        Model input resolution.
    max_det : int
        Maximum detections per frame.
    nc : int
        Number of object classes.
    debug : bool
        When True, populate ``speed`` dicts with real timings.

    Yields
    ------
    _NvdecResult
        One result per decoded frame.
    """
    import torch
    import PyNvVideoCodec as nvc  # type: ignore[import-untyped]

    dec = nvc.ThreadedDecoder(
        video_path,
        buffer_size=max(batch_size * 2, 8),
        gpu_id=0,
        use_device_memory=True,
    )
    md = dec.get_stream_metadata()
    frame_h, frame_w = md.height, md.width
    total = md.num_frames
    scale_x = frame_w / target_size
    scale_y = frame_h / target_size

    yielded = 0
    while yielded < total:
        bs = min(batch_size, total - yielded)

        if debug:
            t0 = time.perf_counter()
        frames = dec.get_batch_frames(bs)
        if not frames:
            break
        actual_bs = len(frames)
        nv12s = [torch.from_dlpack(f) for f in frames]
        if debug:
            torch.cuda.synchronize()
            t_decode = time.perf_counter() - t0
            t0 = time.perf_counter()

        inputs = torch.stack(
            [_nv12_to_model_input(t, frame_h, frame_w, target_size) for t in nv12s],
            dim=0,
        ).half()
        if debug:
            torch.cuda.synchronize()
            t_preproc = time.perf_counter() - t0
            t0 = time.perf_counter()

        with torch.no_grad():
            preds = model_module(inputs)
        if debug:
            torch.cuda.synchronize()
            t_infer = time.perf_counter() - t0
            t0 = time.perf_counter()

        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        nms_out = _custom_nms(
            preds,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            nc=nc,
        )
        if debug:
            torch.cuda.synchronize()
            t_nms = time.perf_counter() - t0
            t0 = time.perf_counter()

        # Scale boxes back to original frame coordinates
        for dets in nms_out:
            if dets.numel():
                dets[:, 0] *= scale_x
                dets[:, 1] *= scale_y
                dets[:, 2] *= scale_x
                dets[:, 3] *= scale_y
        if debug:
            torch.cuda.synchronize()
            t_box_scale = time.perf_counter() - t0
            t0 = time.perf_counter()

        # Build per-frame composites on GPU and copy only the strips to CPU.
        # Drops PCIe traffic from one full Y plane per frame (~20 MB at
        # 4512^2) to ~max(crop_h) x sum(crop_w) (typically <3 MB).
        boxes_xyxy_cpu_list = [d[:, :4].cpu().numpy() for d in nms_out]
        boxes_conf_cpu_list = [d[:, 4].cpu().numpy() for d in nms_out]
        per_frame_composites: list[np.ndarray[Any, np.dtype[np.uint8]] | None] = []
        per_frame_crop_shapes: list[list[tuple[int, int]]] = []
        per_frame_offsets_xy: list[list[tuple[int, int]]] = []
        per_frame_canvas_x: list[list[int]] = []
        per_frame_keep: list[np.ndarray[Any, np.dtype[np.bool_]]] = []
        minimum = _resolve_min_crop_px(apriltag_params or {}, min_crop_px)

        clf_crops: list[Any] = []
        clf_counts: list[int] = []
        for fi, (t, boxes_np) in enumerate(zip(nv12s, boxes_xyxy_cpu_list)):
            if classifier is not None:
                # The raw Y plane, never the composite: the composite is
                # pad-ratio expanded and sharpened for AprilTag, and the model
                # was trained on unprocessed pixels.
                d = nms_out[fi]
                cx = (d[:, 0] + d[:, 2]) * 0.5
                cy = (d[:, 1] + d[:, 3]) * 0.5
                # Scale from the box, not the camera.  The grow factor
                # reproduces the padding the donors were harvested with; it
                # is the model's, not this run's --pad-ratio.
                grow = 1.0 + 2.0 * classifier["crop_pad"]
                bw = (d[:, 2] - d[:, 0]) * grow
                bh = (d[:, 3] - d[:, 1]) * grow
                clf_crops.append(
                    gather_boxes(t[:frame_h, :], cx, cy, bw, bh, classifier["crop_px"])
                )
                clf_counts.append(int(d.shape[0]))
            # Drop boxes whose clamped crop is too small to decode before
            # the strip is built: a degenerate crop crashes the AprilTag C
            # library outright.  The mask travels with the result so the
            # ``_yolo`` sidecar can still be written from every box.
            keep = _crop_keep_mask(boxes_np, frame_h, frame_w, pad_ratio, minimum)
            per_frame_keep.append(keep)
            boxes_np = boxes_np[keep] if len(boxes_np) else boxes_np
            bounds, offsets_xy, canvas_x_offsets, composite_size = _compute_crop_layout(
                boxes_np, frame_h, frame_w, pad_ratio
            )
            per_frame_offsets_xy.append(offsets_xy)
            per_frame_canvas_x.append(canvas_x_offsets)
            per_frame_crop_shapes.append(
                [(y2 - y1, x2 - x1) for (y1, y2, x1, x2) in bounds]
            )
            if not bounds or skip_composite:
                # Nothing downstream reads the composite when the AprilTag pass
                # is off, so skip the pack and the host transfer entirely.
                per_frame_composites.append(None)
                continue
            composite_gpu = _build_composite_gpu(
                t[:frame_h, :], bounds, canvas_x_offsets, composite_size
            )
            per_frame_composites.append(composite_gpu.cpu().numpy())

        if debug:
            t_y_copy = time.perf_counter() - t0

        # One forward for every box in the batch (~16 frames x ~55 boxes), then
        # split back per frame: a per-frame call would leave the GPU idle
        # between 55-crop launches.
        per_frame_clf: list[tuple[Any, Any, Any, Any] | None] = [
            None for _ in range(len(nv12s))
        ]
        t_clf = t_clf_cat = t_clf_fwd = 0.0
        if classifier is not None and clf_crops:
            import torch

            if debug:
                torch.cuda.synchronize()
                t0 = time.perf_counter()

            batch = torch.cat(clf_crops, 0)
            if debug:
                torch.cuda.synchronize()
                t_clf_cat = time.perf_counter() - t0
            pr = classify_crops(
                classifier["model"],
                batch,
                classifier["bits"],
                classifier["id_map"],
                classifier["tta"],
            )
            if debug:
                torch.cuda.synchronize()
                t_clf_fwd = time.perf_counter() - t0 - t_clf_cat
            off = 0
            for fi, n in enumerate(clf_counts):
                sl = slice(off, off + n)
                per_frame_clf[fi] = (
                    pr.tag_id[sl],
                    pr.confidence[sl],
                    pr.tag_prob[sl],
                    pr.bit_margin[sl],
                    pr.tag_logit[sl],
                    pr.logits[sl],
                )
                off += n
            if debug:
                torch.cuda.synchronize()
                t_clf = time.perf_counter() - t0

        if debug:
            speed = {
                "preprocess": (t_decode + t_preproc) * 1000.0 / actual_bs,
                "inference": t_infer * 1000.0 / actual_bs,
                "nms": t_nms * 1000.0 / actual_bs,
                "box_scale": t_box_scale * 1000.0 / actual_bs,
                "y_copy": t_y_copy * 1000.0 / actual_bs,
                "classifier": t_clf * 1000.0 / actual_bs,
                "clf_cat": t_clf_cat * 1000.0 / actual_bs,
                "clf_fwd": t_clf_fwd * 1000.0 / actual_bs,
            }
        else:
            speed = {
                "preprocess": 0.0,
                "inference": 0.0,
                "nms": 0.0,
                "box_scale": 0.0,
                "y_copy": 0.0,
                "classifier": 0.0,
                "clf_cat": 0.0,
                "clf_fwd": 0.0,
            }

        for i in range(actual_bs):
            yield _NvdecResult(
                per_frame_composites[i],
                per_frame_crop_shapes[i],
                per_frame_offsets_xy[i],
                per_frame_canvas_x[i],
                boxes_xyxy_cpu_list[i],
                boxes_conf_cpu_list[i],
                speed,
                per_frame_clf[i],
                per_frame_keep[i],
            )
            yielded += 1
            if yielded >= total:
                return


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _write_pickle(df: pd.DataFrame, path: str) -> None:
    """Write *df* with corner columns narrowed to float32.

    Rows are built from Python floats, so pandas infers float64 for the
    corner columns.  float32 is already finer than AprilTag's sub-pixel
    accuracy (~0.00024 px at a 4512 px coordinate) and halves their size.
    Compression is inferred from *path*'s extension.
    """
    cast = {c: CORNER_DTYPE for c in CORNER_COLS if c in df.columns}
    if cast:
        df = df.astype(cast)
    df.to_pickle(path)


def _stamp_attrs(
    df: pd.DataFrame,
    video_path: str,
    pipeline: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Embed yoto provenance into ``df.attrs`` (preserved through pickle)."""
    from datetime import datetime, timezone

    from yoto import __version__

    df.attrs["yoto_version"] = __version__
    df.attrs["yoto_stage"] = "detect"
    df.attrs["yoto_pipeline"] = pipeline
    df.attrs["yoto_video"] = os.path.abspath(video_path)
    df.attrs["yoto_created_utc"] = datetime.now(timezone.utc).isoformat()
    if extra:
        df.attrs.update(extra)


def _save_sidecar(
    rows: list[dict[str, Any]],
    main_pkl: str,
    video_path: str,
    pipeline: str,
    suffix: str,
    kind: str,
    empty_columns: list[str],
) -> None:
    """Write a per-frame long-format sidecar next to the main pickle.

    Output path: ``<main_pkl_stem><suffix>.pkl.zst``.  Indexed by frame
    (non-unique).  ``empty_columns`` defines the schema for the
    no-data case so downstream code can read the file unconditionally.
    """
    stem = main_pkl
    for ext in PICKLE_EXTS:
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    out_path = stem + suffix + PICKLE_EXT
    if rows:
        df = pd.DataFrame(rows).set_index(COL_FRAME)
    else:
        df = pd.DataFrame(columns=empty_columns).rename_axis(COL_FRAME)
    _stamp_attrs(df, video_path, pipeline=pipeline, extra={"yoto_kind": kind})
    _write_pickle(df, out_path)


def _probe_frame_count(video_path: str, fallback: int = 18000) -> int:
    """Return the video's frame count via OpenCV, or *fallback* on error."""
    cap = cv2.VideoCapture(video_path)
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    return n if n > 0 else fallback


def run_detection_simple(
    video_path: str,
    output_path: str | None = None,
    yolo_weights: str = DEFAULT_WEIGHTS,
    data_suffix: str = "_apriltagDetect14",
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    pad_ratio: float = DEFAULT_PAD_RATIO,
    max_offset_ratio: float = DEFAULT_MAX_TAG_OFFSET_RATIO,
    num_frames: int | None = None,
    apriltag_params: dict[str, Any] | None = None,
    preset: str | None = None,
    save_yolo: bool = True,
    save_quads: bool = False,
    tag_family: str = DEFAULT_TAG_FAMILY,
    max_tag_id: int | None = None,
    silence_ids: list[int] | None = None,
    no_yolo: bool = False,
    no_enhance: bool = False,
    min_crop_px: int = 0,
) -> pd.DataFrame:
    """Run the simple (portable) YOLO + AprilTag detection pipeline.

    This is the easier-to-read variant that uses the standard Ultralytics
    ``model.predict(stream=True)`` path.  It works on any CUDA-capable
    machine but is slower than :func:`run_detection_fast`.

    Parameters
    ----------
    video_path : str
        Path to the input video file.
    output_path : str | None
        Directory for the output pickle.  When ``None`` (default) the
        pickle is written to ``<video_parent>/tracking/raw_data/``,
        matching the behaviour of ``yoto detect``.
    yolo_weights : str
        Path to YOLO weights (``.engine`` or ``.pt``).
    data_suffix : str
        Suffix appended to the video basename for the output filename.
    conf_threshold : float
        YOLO confidence threshold.
    pad_ratio : float
        Per-axis padding ratio applied to each YOLO box before cropping
        (see :func:`_crop_and_pack`).  Each side grows by
        ``pad_ratio * box_dim``, so the padding scales with apparent
        tag size.
    num_frames : int
        Expected total frame count (used for the progress bar only).
    apriltag_params : dict[str, Any] | None
        Override default AprilTag / image-processing parameters.  When
        ``None``, :func:`_build_apriltag_params_simple` defaults are used.

    Returns
    -------
    pd.DataFrame
        MultiIndex DataFrame with ``(tag_id, metric)`` columns indexed
        by frame number.

    Raises
    ------
    ModelLoadError
        If YOLO weights cannot be loaded.
    """
    if apriltag_params is None:
        apriltag_params = _build_apriltag_params_simple()
    if preset is not None:
        from yoto.apriltag_presets import load_preset, merge_preset

        apriltag_params = merge_preset(apriltag_params, load_preset(preset))
    if no_enhance:
        apriltag_params["no_enhance"] = True

    if num_frames is None:
        num_frames = _probe_frame_count(video_path)

    # Resolve output path — default mirrors `yoto detect`:
    # <recording>/tracking/raw_data/
    video_basename = os.path.basename(video_path).rsplit(".", 1)[0]
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(video_path)),
            TRACKING_DIR,
            TRACKING_SUBDIRS["raw_data"],
        )
    os.makedirs(output_path, exist_ok=True)
    out_pkl = os.path.join(output_path, video_basename + data_suffix + PICKLE_EXT)

    start_time = time.time()

    detector = _create_detector(apriltag_params, family=tag_family)
    if max_tag_id is None:
        max_tag_id = default_max_tag_id_for_family(tag_family)

    results_tag: list[dict[tuple[Any, str], Any]] = []
    quads_all: list[dict[str, Any]] = []
    yolo_all: list[dict[str, Any]] = []

    from yoto._progress import make_status_updater

    disable_tqdm = bool(os.environ.get("YOTO_NO_PROGRESS"))
    status_update = make_status_updater(video_path, num_frames)

    fp16 = fp16_predict_kwargs()

    if no_yolo:
        cap = cv2.VideoCapture(video_path)
        try:
            for i in tqdm(
                range(num_frames),
                desc="Processing frames",
                total=num_frames,
                miniters=20,
                disable=disable_tqdm,
            ):
                ret, frame = cap.read()
                if not ret:
                    break
                results_tag.extend(
                    _process_frame_full(i, frame, apriltag_params, detector, max_tag_id)
                )
                status_update(i + 1)
        finally:
            cap.release()
    else:
        silence_arr = np.asarray(silence_ids, dtype=np.int64) if silence_ids else None
        try:
            seg_model = YOLO(yolo_weights, task="detect")
        except Exception as exc:
            raise ModelLoadError(yolo_weights, str(exc)) from exc

        yolo_results = seg_model.predict(
            source=video_path,
            conf=conf_threshold,
            iou=iou_threshold,
            stream=True,
            batch=2,
            verbose=False,
            **fp16,
            task="detect",
        )
        for i, result in enumerate(
            tqdm(
                yolo_results,
                desc="Processing frames",
                total=num_frames,
                miniters=20,
                disable=disable_tqdm,
            )
        ):
            frame = result.orig_img
            boxes_np = result.boxes.xyxy.cpu().numpy()
            confs_np = result.boxes.conf.cpu().numpy() if save_yolo else None
            frame_height, frame_width = frame.shape[0], frame.shape[1]

            detection_rows, quad_rows, yolo_rows = _process_frame_cpu(
                i,
                frame,
                boxes_np,
                frame_width,
                frame_height,
                pad_ratio,
                apriltag_params,
                detector,
                confs_np=confs_np,
                max_offset_ratio=max_offset_ratio,
                max_tag_id=max_tag_id,
                silence_ids=silence_arr,
                save_yolo=save_yolo,
                save_quads=save_quads,
                min_crop_px=min_crop_px,
            )
            results_tag.extend(detection_rows)
            if save_quads:
                quads_all.extend(quad_rows)
            if save_yolo:
                yolo_all.extend(yolo_rows)
            status_update(i + 1)
        yolo_results.close()

    # Build long-format DataFrame (one row per detection, duplicate tag IDs kept)
    if results_tag:
        df = pd.DataFrame(results_tag).set_index(COL_FRAME)
    else:
        df = pd.DataFrame(
            columns=["tag_id", COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS]
        ).rename_axis(COL_FRAME)
    pipeline_label = "simple_noyolo" if no_yolo else "simple"
    extra: dict[str, Any] = {
        "yoto_preset": preset,
        "yoto_tag_family": tag_family,
        "yoto_max_tag_id": max_tag_id,
        "yoto_no_enhance": no_enhance,
        "yoto_n_frames": num_frames,
        "yoto_apriltag_params": dict(apriltag_params),
    }
    if not no_yolo:
        extra.update(
            {
                "yoto_yolo_weights": yolo_weights,
                "yoto_pad_ratio": pad_ratio,
                "yoto_silence_ids": list(silence_ids) if silence_ids else [],
                "yoto_conf_threshold": conf_threshold,
                "yoto_iou_threshold": iou_threshold,
                "yoto_tag_offset_filter": bool(np.isfinite(max_offset_ratio)),
                "yoto_max_tag_offset_ratio": max_offset_ratio,
            }
        )
    _stamp_attrs(df, video_path, pipeline=pipeline_label, extra=extra)
    _write_pickle(df, out_pkl)
    if not no_yolo:
        if save_quads:
            _save_sidecar(
                quads_all,
                out_pkl,
                video_path,
                "simple",
                suffix="_quads",
                kind="quads",
                empty_columns=[COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS],
            )
        if save_yolo:
            _save_sidecar(
                yolo_all,
                out_pkl,
                video_path,
                "simple",
                suffix="_yolo",
                kind="yolo_boxes",
                empty_columns=[
                    COL_BOX_X1,
                    COL_BOX_Y1,
                    COL_BOX_X2,
                    COL_BOX_Y2,
                    COL_CENTER_X,
                    COL_CENTER_Y,
                    "confidence",
                    "decoded",
                    "tag_id",
                ],
            )

    total_time = time.time() - start_time
    m, s = divmod(int(total_time), 60)
    logger.info("Total processing time for %s: %dm %02ds", video_path, m, s)

    return df


def run_detection_images(
    image_path: str,
    output_root: str | None = None,
    yolo_weights: str = DEFAULT_WEIGHTS,
    data_suffix: str = "_apriltagDetect14",
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    pad_ratio: float = DEFAULT_PAD_RATIO,
    max_offset_ratio: float = DEFAULT_MAX_TAG_OFFSET_RATIO,
    apriltag_params: dict[str, Any] | None = None,
    preset: str | None = None,
    tag_family: str = DEFAULT_TAG_FAMILY,
    max_tag_id: int | None = None,
    no_yolo: bool = False,
    no_enhance: bool = False,
) -> list[pd.DataFrame]:
    """Run YOLO + AprilTag detection on a single image or a folder of images.

    Each image is treated as a one-frame recording.  Outputs per image:

    * ``<output_root>/tracking/data/<stem><data_suffix>.pkl``
    * ``<output_root>/tracking/image_output/<stem><data_suffix>_overlay.png``

    Parameters
    ----------
    image_path : str
        Path to a single image file or a directory of images.
    output_root : str | None
        Base directory for outputs.  Defaults to the image's parent directory
        (single file) or the image directory itself (folder input).
    yolo_weights : str
        Path to YOLO weights.  Ignored when *no_yolo* is True.
    data_suffix : str
        Suffix appended to the image stem for output filenames.
    conf_threshold : float
        YOLO confidence threshold.  Ignored when *no_yolo* is True.
    pad_ratio : float
        Per-axis padding ratio added around each YOLO box before cropping.
    max_offset_ratio : float
        Drop AprilTag decodes whose center is farther from the source YOLO
        box center than ``ratio * min(box_w, box_h)``.
    apriltag_params : dict[str, Any] | None
        Override default AprilTag / image-processing parameters.
    preset : str | None
        AprilTag preset name or JSON path.
    tag_family : str
        AprilTag family string.
    max_tag_id : int | None
        Maximum tag ID to accept; defaults to family maximum.
    no_yolo : bool
        When True, skip YOLO entirely and run AprilTag on the full image.

    Returns
    -------
    list[pd.DataFrame]
        One DataFrame per image (each has a single row, frame index 0).
    """
    if apriltag_params is None:
        apriltag_params = _build_apriltag_params_simple()
    if preset is not None:
        from yoto.apriltag_presets import load_preset, merge_preset

        apriltag_params = merge_preset(apriltag_params, load_preset(preset))
    if no_enhance:
        apriltag_params["no_enhance"] = True

    if max_tag_id is None:
        max_tag_id = default_max_tag_id_for_family(tag_family)

    # Collect image paths
    if os.path.isfile(image_path):
        image_paths = [image_path]
        root = output_root or os.path.dirname(os.path.abspath(image_path))
    elif os.path.isdir(image_path):
        image_paths = sorted(
            os.path.join(image_path, f)
            for f in os.listdir(image_path)
            if not f.startswith(".")
            and os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        )
        root = output_root or os.path.abspath(image_path)
    else:
        raise FileNotFoundError(f"Image path not found: {image_path}")

    if not image_paths:
        raise FileNotFoundError(f"No images found in: {image_path}")

    data_dir = os.path.join(root, "tracking", "data")
    overlay_dir = os.path.join(root, "tracking", "image_output")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    detector = _create_detector(apriltag_params, family=tag_family)

    seg_model = None
    fp16 = fp16_predict_kwargs()
    if not no_yolo:
        try:
            seg_model = YOLO(yolo_weights, task="detect")
        except Exception as exc:
            raise ModelLoadError(yolo_weights, str(exc)) from exc

    pipeline_label = "image_noyolo" if no_yolo else "image"

    dfs: list[pd.DataFrame] = []
    for img_path in tqdm(image_paths, desc="Images", disable=len(image_paths) == 1):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            logger.warning("Could not read image, skipping: %s", img_path)
            continue

        frame_height, frame_width = img_bgr.shape[:2]
        stem = os.path.splitext(os.path.basename(img_path))[0]

        if no_yolo:
            boxes_np = np.zeros((0, 4), dtype=np.float32)
            detection_rows = _process_frame_full(
                0, img_bgr, apriltag_params, detector, max_tag_id
            )
        else:
            assert seg_model is not None
            yolo_results = list(
                seg_model.predict(
                    source=img_bgr,
                    conf=conf_threshold,
                    verbose=False,
                    **fp16,
                    task="detect",
                )
            )
            boxes_np = yolo_results[0].boxes.xyxy.cpu().numpy()
            detection_rows, _, _ = _process_frame_cpu(
                0,
                img_bgr,
                boxes_np,
                frame_width,
                frame_height,
                pad_ratio,
                apriltag_params,
                detector,
                max_offset_ratio=max_offset_ratio,
                max_tag_id=max_tag_id,
                save_yolo=False,
                save_quads=False,
            )

        # Write overlay
        overlay = _draw_image_overlay(img_bgr, boxes_np, detection_rows)
        overlay_path = os.path.join(overlay_dir, f"{stem}{data_suffix}_overlay.png")
        cv2.imwrite(overlay_path, overlay)
        logger.info("Overlay: %s", overlay_path)

        # Build long-format DataFrame and pickle (one row per detection)
        if detection_rows:
            df = pd.DataFrame(detection_rows).set_index(COL_FRAME)
        else:
            df = pd.DataFrame(
                columns=["tag_id", COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS]
            ).rename_axis(COL_FRAME)
        img_extra: dict[str, Any] = {
            "yoto_preset": preset,
            "yoto_source_image": img_path,
            "yoto_tag_family": tag_family,
            "yoto_max_tag_id": max_tag_id,
            "yoto_no_enhance": no_enhance,
            "yoto_n_frames": 1,
            "yoto_apriltag_params": dict(apriltag_params),
        }
        if not no_yolo:
            img_extra["yoto_yolo_weights"] = yolo_weights
            img_extra["yoto_pad_ratio"] = pad_ratio
            img_extra["yoto_conf_threshold"] = conf_threshold
            img_extra["yoto_tag_offset_filter"] = bool(np.isfinite(max_offset_ratio))
            img_extra["yoto_max_tag_offset_ratio"] = max_offset_ratio
        _stamp_attrs(df, img_path, pipeline=pipeline_label, extra=img_extra)

        pkl_path = os.path.join(data_dir, f"{stem}{data_suffix}{PICKLE_EXT}")
        _write_pickle(df, pkl_path)
        logger.info("Pickle: %s", pkl_path)

        dfs.append(df)

    return dfs


def _save_clf_logits(
    chunks: list[np.ndarray[Any, np.dtype[np.float16]]],
    frames: list[np.ndarray[Any, np.dtype[np.int64]]],
    yolo_rows: list[dict[str, Any]],
    out_pkl: str,
    model_path: str | None,
    family: str | None = None,
    n_ids: int | None = None,
) -> None:
    """Write the dense float16 logit sidecar beside the `_yolo` pickle.

    Dense on purpose.  Benchmarked at 990 616 boxes, a dense ``.npy`` loads in
    milliseconds, while the same values in a pandas object column take 1.637 s.

    ``scale`` stays in the file at 1.0 so a reader that divides by it -- the
    contract of the earlier int8 format -- stays correct across the change.

    The ``frame`` array ships with it so a consumer can *assert* row alignment
    against ``_yolo`` instead of trusting it.

    ``family`` and ``n_ids`` name the codebook the bit columns were scored
    against.  They cost 24 bytes and save every consumer from opening a
    torch checkpoint to learn which codewords these logits mean: `clean`
    needs them to check a filled run against the tag it claims to be, and
    would otherwise have to import torch to read two integers.
    """
    base = strip_pickle_ext(out_pkl)
    path = f"{base}{CLF_LOGITS_SUFFIX}.npz"
    if not chunks:
        np.savez_compressed(
            path,
            logits=np.zeros((0, 0), np.float16),
            frame=np.zeros(0, np.int64),
            scale=np.float32(1.0),
            model=str(model_path or ""),
            family=str(family or ""),
            n_ids=np.int64(n_ids or 0),
        )
        return
    logits = np.concatenate(chunks, 0)
    frame = np.concatenate(frames, 0)
    if yolo_rows and len(yolo_rows) != len(logits):
        # Not fatal -- the logits are a diagnostic, the pickles are the output --
        # but it means a consumer must not assume row alignment, so say so loudly.
        logger.error(
            "classifier logits (%d rows) do not align with the _yolo sidecar "
            "(%d rows); the npz still carries its own frame column",
            len(logits),
            len(yolo_rows),
        )
    np.savez_compressed(
        path,
        logits=logits,
        frame=frame,
        scale=np.float32(1.0),
        model=str(model_path or ""),
        family=str(family or ""),
        n_ids=np.int64(n_ids or 0),
    )
    logger.info(
        "Saved %d classifier logit rows to %s (%.1f MB)",
        len(logits),
        os.path.basename(path),
        logits.nbytes / 1e6,
    )


def run_detection_fast(
    video_path: str,
    output_path: str | None = None,
    yolo_weights: str = DEFAULT_WEIGHTS,
    data_suffix: str = "_apriltagDetect14",
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    pad_ratio: float = DEFAULT_PAD_RATIO,
    max_offset_ratio: float = DEFAULT_MAX_TAG_OFFSET_RATIO,
    batch_size: int = DEFAULT_BATCH_SIZE,
    target_size: int = DEFAULT_TARGET_SIZE,
    num_frames: int | None = None,
    debug: bool = False,
    apriltag_params: dict[str, Any] | None = None,
    preset: str | None = None,
    save_yolo: bool = True,
    save_quads: bool = False,
    tag_family: str = DEFAULT_TAG_FAMILY,
    max_tag_id: int | None = None,
    silence_ids: list[int] | None = None,
    no_enhance: bool = False,
    tag_classifier: str | None = None,
    tag_classifier_tta: bool | None = None,
    allowed_ids: list[int] | None = None,
    no_apriltag: bool = False,
    min_crop_px: int = 0,
) -> pd.DataFrame:
    """Run the fast (NVDEC) YOLO + AprilTag detection pipeline.

    Uses hardware video decoding and GPU-resident pre-processing for
    maximum throughput.  Requires ``PyNvVideoCodec`` and an NVIDIA GPU
    with NVDEC support.

    Parameters
    ----------
    video_path : str
        Path to the input video file.
    output_path : str | None
        Directory for the output pickle.  When ``None`` (default) the
        pickle is written to ``<video_parent>/tracking/raw_data/``,
        matching the behaviour of ``yoto detect``.
    yolo_weights : str
        Path to YOLO weights (``.engine`` or ``.pt``).
    data_suffix : str
        Suffix appended to the video basename for the output filename.
    conf_threshold : float
        YOLO confidence threshold.
    iou_threshold : float
        IoU threshold for non-maximum suppression.
    pad_ratio : float
        Per-axis padding ratio applied to each YOLO box before cropping
        (see :func:`_crop_and_pack`).  Each side grows by
        ``pad_ratio * box_dim``, so the padding scales with apparent
        tag size.
    batch_size : int
        Number of frames decoded per GPU batch.
    target_size : int
        YOLO input resolution (square side).
    num_frames : int
        Expected total frame count (for the progress bar).
    debug : bool
        When True, collect and print per-stage profiling information.
    apriltag_params : dict[str, Any] | None
        Override default AprilTag / image-processing parameters.

    Returns
    -------
    pd.DataFrame
        MultiIndex DataFrame with ``(tag_id, metric)`` columns indexed
        by frame number.

    Raises
    ------
    ModelLoadError
        If YOLO weights cannot be loaded.
    """
    if apriltag_params is None:
        apriltag_params = _build_apriltag_params_fast()
    if preset is not None:
        from yoto.apriltag_presets import load_preset, merge_preset

        apriltag_params = merge_preset(apriltag_params, load_preset(preset))
    if no_enhance:
        apriltag_params["no_enhance"] = True

    if num_frames is None:
        num_frames = _probe_frame_count(video_path)

    # Resolve output path — default mirrors `yoto detect`:
    # <recording>/tracking/raw_data/
    video_basename = os.path.basename(video_path).rsplit(".", 1)[0]
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(video_path)),
            TRACKING_DIR,
            TRACKING_SUBDIRS["raw_data"],
        )
    os.makedirs(output_path, exist_ok=True)
    out_pkl = os.path.join(output_path, video_basename + data_suffix + PICKLE_EXT)

    start_time = time.time()

    # Load models.  For TensorRT engines we bypass ultralytics entirely
    # (see _TRTModule docstring for why); .onnx files go through ONNX
    # Runtime with the CUDA EP; .pt weights use the existing YOLO path.
    seg_module: Any
    try:
        if yolo_weights.endswith((".engine", ".trt")):
            seg_module = _TRTModule(yolo_weights)
            yolo_nc = seg_module.nc
        elif yolo_weights.endswith(".onnx"):
            seg_module = _ONNXModule(yolo_weights)
            yolo_nc = seg_module.nc
        else:
            seg_model = YOLO(yolo_weights, task="detect")
            seg_module = seg_model.model.eval().half().cuda()
            yolo_nc = getattr(seg_model.model, "nc", None) or 1
    except Exception as exc:
        raise ModelLoadError(yolo_weights, str(exc)) from exc

    detector = _create_detector(apriltag_params, family=tag_family)
    if max_tag_id is None:
        max_tag_id = default_max_tag_id_for_family(tag_family)
    silence_arr = np.asarray(silence_ids, dtype=np.int64) if silence_ids else None

    debug_frame_limit = 500

    classifier: dict[str, Any] | None = None
    if tag_classifier:
        model, clf_ck, bits = load_classifier(tag_classifier)
        id_map = None
        if allowed_ids and bits is not None:
            bits, id_map = restrict_codebook(bits, allowed_ids)
        classifier = {
            "model": model,
            "bits": bits,
            "id_map": id_map,
            "crop_px": crop_px_of(clf_ck),
            "crop_pad": crop_pad_of(clf_ck),
            "family": clf_ck.get("family"),
            "n_ids": clf_ck.get("n_ids"),
            "tta": (
                tta_of(clf_ck)
                if tag_classifier_tta is None
                else bool(tag_classifier_tta)
            ),
        }
        logger.info(
            "tag classifier: %s (%s, %d px box-relative crops, pad %g%s)",
            os.path.basename(tag_classifier),
            clf_ck.get("arch", "?"),
            classifier["crop_px"],
            classifier["crop_pad"],
            f", {len(id_map)} allowed ids" if id_map is not None else "",
        )
        if classifier["tta"]:
            logger.info("tag classifier: 4-rotation TTA on (from the checkpoint)")

    if no_apriltag:
        # TEMPORARY flag.  The main pickle will be empty by construction, so
        # say so loudly rather than let an empty result look like a failure.
        logger.warning(
            "--no-apriltag: the AprilTag decoder is OFF.  The main pickle will "
            "be EMPTY; only the _yolo sidecar%s is produced.",
            " and the classifier columns" if classifier is not None else "",
        )

    results = _pynvdec_predict(
        video_path,
        seg_module,
        conf_thres=conf_threshold,
        iou_thres=iou_threshold,
        batch_size=batch_size,
        pad_ratio=pad_ratio,
        target_size=target_size,
        max_det=DEFAULT_MAX_DETECTIONS,
        nc=yolo_nc,
        debug=debug,
        classifier=classifier,
        skip_composite=no_apriltag,
        apriltag_params=apriltag_params,
        min_crop_px=min_crop_px,
    )
    results_tag: list[dict[tuple[Any, str], Any]] = []
    quads_all: list[dict[str, Any]] = []
    yolo_all: list[dict[str, Any]] = []
    # Logits stay out of the DataFrame: a row-per-object column of 37-vectors
    # is the shape that made the old `corners` quads slow to load.
    clf_logit_chunks: list[np.ndarray[Any, np.dtype[np.float16]]] = []
    clf_logit_frames: list[np.ndarray[Any, np.dtype[np.int64]]] = []

    effective_frames = debug_frame_limit if debug else num_frames

    # Overlap CPU work with GPU inference using a single worker thread
    max_inflight = batch_size + 4
    executor = ThreadPoolExecutor(max_workers=1)
    pending: deque[Any] = deque()

    gpu_ms_pre = 0.0
    gpu_ms_inf = 0.0
    gpu_ms_nms = 0.0
    gpu_ms_box = 0.0
    gpu_ms_ycopy = 0.0
    gpu_ms_clf = 0.0
    gpu_ms_clf_cat = 0.0
    gpu_ms_clf_fwd = 0.0
    cpu_times: list[float] = []
    n_profiled = 0

    def _timed_cpu(*a: Any, **kw: Any) -> Any:
        t0 = time.perf_counter()
        out = _process_frame_precomposited(*a, **kw)
        cpu_times.append(time.perf_counter() - t0)
        return out

    submit_fn = _timed_cpu if debug else _process_frame_precomposited

    from yoto._progress import make_status_updater

    disable_tqdm = bool(os.environ.get("YOTO_NO_PROGRESS"))
    status_update = make_status_updater(video_path, effective_frames)
    wall_t0 = time.perf_counter()
    for i, result in enumerate(
        tqdm(
            results,
            desc="Processing frames",
            total=effective_frames,
            miniters=20,
            disable=disable_tqdm,
        )
    ):
        if debug and i >= debug_frame_limit:
            break

        if debug:
            gpu_ms_pre += result.speed["preprocess"]
            gpu_ms_inf += result.speed["inference"]
            gpu_ms_nms += result.speed["nms"]
            gpu_ms_box += result.speed["box_scale"]
            gpu_ms_ycopy += result.speed["y_copy"]
            gpu_ms_clf += result.speed.get("classifier", 0.0)
            gpu_ms_clf_cat += result.speed.get("clf_cat", 0.0)
            gpu_ms_clf_fwd += result.speed.get("clf_fwd", 0.0)
            n_profiled += 1

        boxes_np = result.boxes.xyxy
        confs_np = result.boxes.conf if save_yolo else None

        clf_frame = None
        if result.clf is not None:
            clf_ids, clf_conf, clf_prob, clf_margin, clf_logit, clf_logits = result.clf
            clf_frame = (clf_ids, clf_conf, clf_prob, clf_margin, clf_logit)
            if len(clf_ids):
                clf_logit_chunks.append(pack_logits(clf_logits))
                clf_logit_frames.append(np.full(len(clf_ids), i, np.int64))

        fut = executor.submit(
            submit_fn,
            i,
            result.composite,
            result.crop_shapes,
            result.offsets_xy,
            result.canvas_x_offsets,
            boxes_np,
            apriltag_params,
            detector,
            confs_np,
            max_offset_ratio,
            max_tag_id,
            silence_arr,
            save_yolo,
            save_quads,
            clf_frame,
            no_apriltag,
            result.keep,
        )
        pending.append(fut)

        # Back-pressure: drain oldest futures before queueing more
        while len(pending) >= max_inflight:
            dr, qr, yr = pending.popleft().result()
            results_tag.extend(dr)
            if save_quads:
                quads_all.extend(qr)
            if save_yolo:
                yolo_all.extend(yr)
        status_update(i + 1)

    # Drain remaining futures
    while pending:
        dr, qr, yr = pending.popleft().result()
        results_tag.extend(dr)
        if save_quads:
            quads_all.extend(qr)
        if save_yolo:
            yolo_all.extend(yr)
    executor.shutdown()
    wall_elapsed = time.perf_counter() - wall_t0
    results.close()

    if debug and n_profiled:
        n_cpu = max(len(cpu_times), 1)
        cpu_mean_ms = sum(cpu_times) * 1000.0 / n_cpu
        gpu_pre_ms = gpu_ms_pre / n_profiled
        gpu_inf_ms = gpu_ms_inf / n_profiled
        gpu_nms_ms = gpu_ms_nms / n_profiled
        gpu_box_ms = gpu_ms_box / n_profiled
        gpu_ycopy_ms = gpu_ms_ycopy / n_profiled
        gpu_clf_ms = gpu_ms_clf / n_profiled
        gpu_clf_cat_ms = gpu_ms_clf_cat / n_profiled
        gpu_clf_fwd_ms = gpu_ms_clf_fwd / n_profiled
        gpu_clf_rest_ms = gpu_clf_ms - gpu_clf_cat_ms - gpu_clf_fwd_ms
        gpu_post_ms = gpu_nms_ms + gpu_box_ms + gpu_ycopy_ms
        gpu_sum_ms = gpu_pre_ms + gpu_inf_ms + gpu_post_ms + gpu_clf_ms
        observed_fps = n_profiled / wall_elapsed if wall_elapsed > 0 else 0.0
        logger.info(
            "\n--- Debug profile (%d frames, %.2fs wall) ---\n"
            "  GPU decode+preproc:     %6.2f ms/frame\n"
            "  GPU inference:          %6.2f ms/frame\n"
            "  GPU postprocess:        %6.2f ms/frame\n"
            "    - NMS:                %6.2f ms/frame\n"
            "    - box scale:          %6.2f ms/frame\n"
            "    - composite+copy:     %6.2f ms/frame\n"
            "  GPU tag classifier:     %6.2f ms/frame\n"
            "    - cat:                %6.2f ms/frame\n"
            "    - forward+decode:     %6.2f ms/frame\n"
            "    - split+host:         %6.2f ms/frame\n"
            "  CPU _process_frame_cpu: %6.2f ms/frame  (max_workers=1)\n"
            "  Observed throughput:   %7.1f fps\n"
            "  GPU-stage ceiling:     %7.1f fps  (sum of GPU stages)\n"
            "  CPU-stage ceiling:     %7.1f fps  (single-threaded AprilTag)\n",
            n_profiled,
            wall_elapsed,
            gpu_pre_ms,
            gpu_inf_ms,
            gpu_post_ms,
            gpu_nms_ms,
            gpu_box_ms,
            gpu_ycopy_ms,
            gpu_clf_ms,
            gpu_clf_cat_ms,
            gpu_clf_fwd_ms,
            gpu_clf_rest_ms,
            cpu_mean_ms,
            observed_fps,
            1000.0 / max(gpu_sum_ms, 1e-9),
            1000.0 / max(cpu_mean_ms, 1e-9),
        )

    # Build long-format DataFrame (one row per detection, duplicate tag IDs kept)
    if results_tag:
        df = pd.DataFrame(results_tag).set_index(COL_FRAME)
    else:
        df = pd.DataFrame(
            columns=["tag_id", COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS]
        ).rename_axis(COL_FRAME)
    _stamp_attrs(
        df,
        video_path,
        pipeline="fast",
        extra={
            "yoto_yolo_weights": yolo_weights,
            "yoto_preset": preset,
            "yoto_tag_family": tag_family,
            "yoto_max_tag_id": max_tag_id,
            "yoto_no_enhance": no_enhance,
            "yoto_silence_ids": list(silence_ids) if silence_ids else [],
            "yoto_pad_ratio": pad_ratio,
            "yoto_n_frames": effective_frames,
            "yoto_no_apriltag": no_apriltag,
            "yoto_tag_classifier": (
                os.path.basename(tag_classifier) if tag_classifier else None
            ),
            # Recorded because each one changes which tags decode: fp16 YOLO
            # output depends on the batch size, and one moved box changes
            # every crop in its frame (padding uses the frame's median box).
            "yoto_batch_size": batch_size,
            "yoto_target_size": target_size,
            "yoto_conf_threshold": conf_threshold,
            "yoto_iou_threshold": iou_threshold,
            "yoto_tag_offset_filter": bool(np.isfinite(max_offset_ratio)),
            "yoto_max_tag_offset_ratio": max_offset_ratio,
            "yoto_tag_classifier_tta": (
                classifier["tta"] if classifier is not None else None
            ),
            "yoto_allowed_ids": list(allowed_ids) if allowed_ids else None,
            "yoto_apriltag_params": dict(apriltag_params),
        },
    )
    _write_pickle(df, out_pkl)
    if save_quads:
        _save_sidecar(
            quads_all,
            out_pkl,
            video_path,
            "fast",
            suffix="_quads",
            kind="quads",
            empty_columns=[COL_CENTER_X, COL_CENTER_Y, *CORNER_COLS],
        )
    if save_yolo:
        empty_cols = [
            COL_BOX_X1,
            COL_BOX_Y1,
            COL_BOX_X2,
            COL_BOX_Y2,
            COL_CENTER_X,
            COL_CENTER_Y,
            "confidence",
            "decoded",
            "tag_id",
        ]
        if classifier is not None:
            empty_cols += [COL_CLF_TAG_ID, COL_CLF_CONFIDENCE, COL_CLF_TAG_PROB]
        _save_sidecar(
            yolo_all,
            out_pkl,
            video_path,
            "fast",
            suffix="_yolo",
            kind="yolo_boxes",
            empty_columns=empty_cols,
        )
    if classifier is not None:
        _save_clf_logits(
            clf_logit_chunks,
            clf_logit_frames,
            yolo_all,
            out_pkl,
            # Absolute: the stored path is a fallback for a reader that
            # needs the codebook, and a relative one only resolves from
            # the directory detect happened to run in.
            os.path.abspath(tag_classifier),
            family=classifier.get("family"),
            n_ids=classifier.get("n_ids"),
        )

    total_time = time.time() - start_time
    m, s = divmod(int(total_time), 60)
    logger.info("Total processing time for %s: %dm %02ds", video_path, m, s)

    return df
