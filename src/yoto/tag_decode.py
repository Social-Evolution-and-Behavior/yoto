"""Run a trained tag classifier over YOLO boxes, on the GPU.

``detect`` calls this from inside its decode loop, where the frame's Y plane is
already resident on the device: crops are gathered from it with one indexing
operation per batch, so a frame never crosses the PCIe bus -- only the logits
come back.

The classifier is a *backup* reader.  Nothing here thresholds or decides: it
returns a prediction for every box handed to it, and choosing an operating
point belongs to ``clean``, which has the temporal context to do it well.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from yoto.tag_model import build_model, codebook_bits, decode_bits

logger = logging.getLogger(__name__)

#: Window cut around each box centre, in pixels.  A property of the trained
#: model, overridden from the checkpoint when it records one.
DEFAULT_CROP_PX = 48

#: Scale of the *legacy* int8 logit sidecar, kept so older files still read.
#:
#: It was chosen for the 36 bit logits, which do run to about +/-8.  The 37th
#: column is the presence logit, which runs past +40, and it inherited the same
#: scale: 127/16 = 7.94 was the ceiling, so a readable tag (+37) and a tagless
#: crop (+8) both stored as 127 and came back equal.  Measured on video 000000,
#: 87.1% of 990 666 rows were pinned at the ceiling.  Sidecars are float16 now.
LOGIT_QUANT_SCALE = 16.0


def crop_px_of(ck: dict[str, Any]) -> int:
    """Window size this checkpoint was trained at."""
    return int(ck.get("input_px") or ck.get("crop_px") or DEFAULT_CROP_PX)


def tta_of(ck: dict[str, Any]) -> bool:
    """Whether this checkpoint was evaluated with rotation averaging.

    The confidence threshold shipped in a checkpoint is calibrated under the
    TTA setting it was measured with, so turning TTA off silently invalidates
    the threshold as well as costing accuracy.  Like the crop padding it travels
    in the checkpoint; the CLI flag is an explicit override.
    """
    return bool(ck.get("tta", False))


def crop_pad_of(ck: dict[str, Any]) -> float:
    """Box padding to reproduce for a box-relative crop.

    The donors a box-mode model trained on are the PADDED box: detect grows
    each side by ``pad_ratio * box_dim`` before cropping, so a 26 px box gives
    a 44 px donor.  This is the padding used at harvest time, which is not
    necessarily the ``--pad-ratio`` of the run doing the inference.
    """
    return float(ck.get("crop_pad_ratio", 0.34))


def load_classifier(
    path: str | Path, device: Any = None
) -> tuple[Any, dict[str, Any], Any]:
    """Load a checkpoint written by ``train_classifier``.

    Returns ``(model, checkpoint_meta, codebook)``.  The codebook is ``None``
    for a plain id-softmax head; for a bit head it is the ``(n_ids, nbits)``
    matrix the logits get scored against.
    """
    import torch

    dev = device or torch.device("cuda")
    ck = torch.load(path, map_location=dev, weights_only=False)
    if ck.get("crop_mode") != "box":
        from yoto.exceptions import ModelLoadError

        raise ModelLoadError(
            str(path),
            f"not a box-crop model (crop_mode={ck.get('crop_mode', 'unset')}); "
            "the centre crop was removed -- retrain with "
            "'yoto train train-classifier'",
            kind="tag classifier",
        )
    model = build_model(ck["arch"], ck["n_classes"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    if getattr(dev, "type", str(dev)).startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    bits = None
    if ck.get("bit_head"):
        bits = torch.from_numpy(codebook_bits(ck["family"], ck["n_ids"])).to(dev)
    return model, ck, bits


def restrict_codebook(bits: Any, allowed_ids: Any) -> tuple[Any, np.ndarray]:
    """Narrow a codebook to the ids actually printed for a recording.

    Scoring 48 codewords instead of 240 costs nothing and needs no retraining,
    and it removes by construction every answer naming a tag that cannot be in
    the colony.  Returns the narrowed codebook and the map back to real ids.
    """
    id_map = np.asarray(sorted({int(i) for i in allowed_ids}), np.int64)
    return bits[id_map], id_map


#: Fixed window gathered before a box-relative resample.  It must comfortably
#: contain the padded box: measured box side is 44 px median, 47.5 at p95.
BOX_WINDOW_PX = 96


def gather_boxes(
    plane: Any,
    cx: Any,
    cy: Any,
    bw: Any,
    bh: Any,
    px: int = DEFAULT_CROP_PX,
    window: int = BOX_WINDOW_PX,
) -> Any:
    """Cut each YOLO box and resample it to ``px`` square.

    Scale comes from the box rather than from the camera, so the same model
    works at a different working distance -- at the cost of turning box
    jitter into scale jitter, since box size tracks ant pose, not tag size (measured
    corr(box side, tag side) = 0.07 on video 000000).

    Two kernels: gather a generous fixed window as uint8 (cheap), then one
    batched affine resample scaling each box to the output.  Converting the
    whole 4512x4512 plane to float to call ``roi_align`` would cost 81 MB a
    frame.
    """
    import torch
    import torch.nn.functional as F

    h, w = plane.shape
    half = window // 2
    x0 = (cx.round().long() - half).clamp(0, w - window)
    y0 = (cy.round().long() - half).clamp(0, h - window)
    rng = torch.arange(window, device=plane.device)
    rows = y0[:, None] + rng[None, :]
    cols = x0[:, None] + rng[None, :]
    flat = rows[:, :, None] * w + cols[:, None, :]
    crops = plane.reshape(-1)[flat].float().unsqueeze(1)

    # The box centre inside the window, normalised to [-1, 1].  It is not
    # always the middle: a box near the frame edge has its window clamped, so
    # the offset must be carried explicitly.
    ox = (cx - x0.float() - (window - 1) / 2.0) * (2.0 / (window - 1))
    oy = (cy - y0.float() - (window - 1) / 2.0) * (2.0 / (window - 1))
    n = crops.shape[0]
    theta = torch.zeros(n, 2, 3, device=plane.device, dtype=torch.float32)
    theta[:, 0, 0] = bw / float(window)
    theta[:, 1, 1] = bh / float(window)
    theta[:, 0, 2] = ox
    theta[:, 1, 2] = oy
    grid = F.affine_grid(theta, [n, 1, px, px], align_corners=True)
    return F.grid_sample(crops, grid, align_corners=True)[:, 0].clamp(0, 255)


class CropPrediction(NamedTuple):
    """One batch's answers, with both factors of the confidence kept apart.

    ``confidence`` is ``sigmoid(bit_margin) * sigmoid(tag_logit)``.  Both
    sigmoids saturate: a presence logit of +8 and one of +37 are the same
    1.0000 in float32, so a consumer handed only the squashed numbers cannot
    set a threshold the model would honour.  ``bit_margin`` and ``tag_logit``
    are those inputs before squashing, and are ``nan`` for a softmax head,
    which has no presence output to report.
    """

    tag_id: np.ndarray
    confidence: np.ndarray
    tag_prob: np.ndarray
    bit_margin: np.ndarray
    tag_logit: np.ndarray
    logits: np.ndarray


def classify_crops(
    model: Any,
    crops: Any,
    bits: Any,
    id_map: np.ndarray | None = None,
    tta: bool = False,
) -> CropPrediction:
    """Classify a batch of ``(n, px, px)`` uint8 crops.

    Everything comes back as host arrays, unthresholded and unsquashed; the
    caller decides how to store them and where to cut.
    """
    import torch

    if crops.shape[0] == 0:
        z = np.zeros(0, np.float32)
        return CropPrediction(
            np.zeros(0, np.int64), z, z, z, z, np.zeros((0, 0), np.float32)
        )
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=crops.is_cuda),
    ):
        # Box crops arrive as float from the resample.
        x = crops.unsqueeze(1).float().div(255.0).sub_(0.5)
        if crops.is_cuda:
            # channels_last was the single biggest win in training (2.22x) and
            # costs nothing here.  bf16 is safe by construction: the STN wraps
            # its localiser and resample in autocast(enabled=False), because a
            # sampling coordinate in bf16 is only good to ~0.1 px on a 48 px
            # crop against ~1.6 px tag cells.  Everything outside that guard is
            # convolutions, where the precision is irrelevant.
            x = x.contiguous(memory_format=torch.channels_last)
        logits = model(x).float()
        if tta:
            # Four rotations of the same pixels; the bit head is not rotation
            # invariant, so this averages away some of the localiser's error.
            for k in (1, 2, 3):
                xr = torch.rot90(x, k, dims=(2, 3))
                if crops.is_cuda:
                    xr = xr.contiguous(memory_format=torch.channels_last)
                logits = logits + model(xr).float()
            logits = logits / 4.0
        if bits is not None:
            d = decode_bits(logits, bits)
            conf, tag_prob, margin, tag_logit = (
                d.confidence,
                d.tag_prob,
                d.bit_margin,
                d.tag_logit,
            )
            ids = d.tag_id.cpu().numpy()
            if id_map is not None:
                ids = id_map[ids]
        else:
            prob = torch.softmax(logits, dim=1)
            top2 = prob.topk(2, dim=1)
            ids = top2.indices[:, 0].cpu().numpy()
            conf = top2.values[:, 0]
            tag_prob = torch.ones_like(conf)
            # A softmax head answers "which id", never "is this a tag"; the
            # top-two gap is still the readability signal, but there is no
            # presence output to report and nan says so.
            margin = top2.values[:, 0] - top2.values[:, 1]
            tag_logit = torch.full_like(conf, float("nan"))

    def f32(t: Any) -> np.ndarray:
        # The codeword scoring runs under autocast, so a margin comes back
        # bfloat16, which numpy cannot convert directly.
        return t.float().cpu().numpy().astype(np.float32)

    return CropPrediction(
        ids.astype(np.int64),
        f32(conf),
        f32(tag_prob),
        f32(margin),
        f32(tag_logit),
        logits.cpu().numpy().astype(np.float32),
    )


def pack_logits(logits: np.ndarray) -> np.ndarray:
    """Pack raw logits into the dense sidecar representation.

    Dense is deliberate.  Benchmarked at 990 616 boxes, a dense ``.npy`` loads
    in milliseconds, while the same values in a pandas object column take
    1.637 s -- the object-per-row shape that made the old ``corners`` quads
    slow.

    float16 rather than a scaled byte: it reaches 65504, so no logit this head
    can produce is clipped, and its step at +37 is 0.03 against a class
    separation of nearly 30.  Near zero, where a decision is actually close,
    it resolves to 0.0005 -- finer than the byte scheme managed anywhere.  The
    cost is one extra byte per logit.
    """
    return np.asarray(logits, np.float32).astype(np.float16)


def unpack_logits(packed: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Inverse of :func:`pack_logits`, and reader for legacy int8 sidecars.

    An ``int8`` array came from the old scaled-byte format and needs its
    ``scale`` (the npz carries one); anything else is already in logit units.
    Values at +/-127 in such a file were clipped when written and cannot be
    recovered -- see :data:`LOGIT_QUANT_SCALE`.
    """
    a = np.asarray(packed)
    if a.dtype == np.int8:
        return a.astype(np.float32) / float(scale or LOGIT_QUANT_SCALE)
    return a.astype(np.float32)


def load_verification_logits(
    raw_pkl: str,
    yolo_df: Any,
    undecoded_mask: Any,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load the logit sidecar and codebook `clean` needs to check its fills.

    Returns ``(logits, codebook)`` where *logits* is ``(n_undecoded,
    nbits + 1)`` float32 -- bit logits then the presence logit -- row-aligned
    with ``yolo_df[undecoded_mask]``, and *codebook* is ``(n_ids, nbits)``
    indexed by real tag id.  Both are ``None`` when verification cannot be
    done, for any reason: no sidecar, a sidecar that does not line up with
    the pickle, or a codebook that cannot be identified.  Returning None is
    the honest answer -- a verification pass fed a sidecar it has
    misunderstood would delete good tracking with total confidence.

    The sidecar covers *every* YOLO box while the fill only sees the
    undecoded ones, so the rows are selected with the same boolean mask the
    caller used to build ``undecoded_df``.  Row alignment against the pickle
    is asserted through the npz's own ``frame`` column rather than assumed.
    """
    from yoto.constants import CLF_LOGITS_SUFFIX
    from yoto.io import strip_pickle_ext

    path = Path(f"{strip_pickle_ext(str(raw_pkl))}{CLF_LOGITS_SUFFIX}.npz")
    if not path.exists():
        logger.info("no classifier logit sidecar at %s", path.name)
        return None, None

    with np.load(path, allow_pickle=False) as z:
        logits = unpack_logits(z["logits"], float(z["scale"]) if "scale" in z else None)
        frame = z["frame"]
        family = str(z["family"]) if "family" in z else ""
        n_ids = int(z["n_ids"]) if "n_ids" in z else 0
        model = str(z["model"]) if "model" in z else ""

    if logits.ndim != 2 or logits.shape[0] != len(yolo_df):
        logger.error(
            "%s holds %s logits but the _yolo pickle has %d rows -- "
            "skipping classifier verification",
            path.name,
            logits.shape,
            len(yolo_df),
        )
        return None, None
    if len(frame) == len(yolo_df) and not np.array_equal(
        frame, np.asarray(yolo_df.index)
    ):
        logger.error(
            "%s is not row-aligned with the _yolo pickle (frame columns "
            "differ) -- skipping classifier verification",
            path.name,
        )
        return None, None

    if not family or n_ids <= 0:
        # Sidecars written before family/n_ids were stored name only the
        # checkpoint.  Open it for those two fields rather than refuse.
        if not model or not Path(model).exists():
            logger.error(
                "%s records no tag family and its model %r is not readable, "
                "so the codebook is unknown -- skipping classifier "
                "verification",
                path.name,
                model,
            )
            return None, None
        try:
            import torch

            ck = torch.load(model, map_location="cpu", weights_only=False)
            family, n_ids = str(ck["family"]), int(ck["n_ids"])
        except Exception as exc:  # noqa: BLE001 - any failure means abstain
            logger.error(
                "could not read the tag family from %s (%s) -- skipping "
                "classifier verification",
                model,
                exc,
            )
            return None, None
        logger.info("codebook read from the checkpoint %s", Path(model).name)

    codebook = codebook_bits(family, n_ids)
    if logits.shape[1] != codebook.shape[1] + 1:
        logger.error(
            "%s has %d logit columns; the %s codebook needs %d (bits plus "
            "presence) -- skipping classifier verification",
            path.name,
            logits.shape[1],
            family,
            codebook.shape[1] + 1,
        )
        return None, None

    rows = np.asarray(logits[np.asarray(undecoded_mask)], dtype=np.float32)
    logger.info(
        "classifier verification source: %s (%s, %d ids, %d of %d boxes)",
        path.name,
        family,
        codebook.shape[0],
        len(rows),
        len(logits),
    )
    return rows, codebook
