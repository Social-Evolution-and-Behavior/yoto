"""Synthetic tag crops for training a fallback tag reader.

Collecting real examples of every printed tag id is impractical, so the
training pool is synthesised: a bit-exact rendered tag is warped into the quad
of a *real* decoded detection (generator A), or onto a procedural background
(generator B), then degraded until the ordinary decoder reads it about as often
as it reads the footage itself.

Generator A inherits scale, tilt, lighting and ant-body background from the
donor crop, which is why it carries the majority of the pool.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from yoto._types import FloatArray, GrayImage
from yoto.constants import ASS_TYPE_ORIGINAL, CLF_VAL_FRAME_BLOCK, CLF_VAL_VIDEO_FRAC
from yoto.io import load_corners
from yoto.tag_family import TagFamily

logger = logging.getLogger(__name__)

RENDER_PX_PER_CELL = 8
STORE_SIZE = 48

# The camera's own point spread, measured by matching Laplacian energy between
# real 19 px crops and clean pastes.  Degradation is layered on top of this.
BASE_BLUR_SIGMA = 0.95
BASE_BLUR_JITTER = 0.2

#: Per-sample degradation strength is drawn from this mixture of uniform
#: bands rather than held fixed across a pool.  A colony's tags are clean or
#: fouled by chance from one frame to the next, and a model shown only one
#: point on that axis cannot read the other: a pool built at a single
#: calibrated strength of 0.039 contained no dirt at all, which cost ~14
#: accuracy points on the hardest quartile of real boxes.
STRENGTH_BANDS: tuple[tuple[float, float, float], ...] = (
    (0.30, 0.00, 0.08),  # near-clean, the easy majority
    (0.45, 0.08, 0.35),  # typical wear
    (0.25, 0.35, 0.85),  # the tail the AprilTag decoder fails on
)

#: Fraction of samples carrying any debris at all, independent of strength:
#: the tag print is never damaged, but the surface catches dirt at random.
DIRT_PROB = 0.45

#: Share of samples with an essentially sharp tag.  The decoder already
#: reads those, so they are the minority, present only to keep the model
#: honest on the easy case.  Blur and motion are drawn on their own rates,
#: independent of strength: an ant is blurred because it moved, which has
#: nothing to do with how dirty its tag is (v10's strength-scaled blur sat
#: at a median 0.28 px and passed 1.5 px on 2.1% of samples).
SHARP_FRAC = 0.25
BLUR_RANGE = (0.3, 3.2)
MOTION_PROB = 0.50
MOTION_RANGE = (2.0, 14.0)

#: Dirt is one fragment placed on the tag's own paper-to-ink span: level 0
#: is paper, 1 is ink, so a value means the same on every donor (v10's level
#: was a multiple of the crop's 90th percentile, which lands on the tag's own
#: mid-tone and made dirt invisible at every setting).
FRAG_LEVEL_T = (-0.25, 1.25)
FRAG_ALPHA = (0.35, 0.95)
FRAG_GRAD = (0.70, 1.0)
FRAG_AREA = (0.20, 0.85)
FRAG_SECOND_PROB = 0.25
FRAG_ROUGH = (0.18, 0.55)
FRAG_EDGE = (0.03, 0.09)


#: Out-of-plane tilt of the tag plane, in degrees, as a mixture of bands.
#: An ant leaning or walking on its side presents its tag obliquely, and
#: foreshortening multiplies the short axis by cos(tilt): at the measured
#: 1.9 px per cell, 45 deg leaves 1.35 px and 60 deg leaves 0.96, which is
#: below the per-cell resolution AprilTag needs and is where it gives up.
#: The old pool had no tilt at all -- ``procedural_donor`` built an
#: axis-aligned square and added 0.76 px of corner jitter -- so the model
#: had never seen the one case the decoder most needs backing up on.
TILT_BANDS: tuple[tuple[float, float, float], ...] = (
    (0.40, 0.0, 10.0),  # near-frontal, what the decoder already reads
    (0.35, 10.0, 35.0),  # leaning
    (0.25, 35.0, 65.0),  # on its side -- the case both readers fail today
)

#: Effective focal length for projecting the tilted tag plane, in pixels.
#: A 19 px tag spans 0.4% of a 4512 px frame, so true perspective across it
#: is negligible and the foreshortening is almost orthographic; a finite
#: value keeps a slight trapezoid so the model cannot assume a parallelogram.
TILT_FOCAL_PX = 600.0


@dataclass
class Donor:
    """A real single-tag crop and the quad its tag occupied."""

    image: GrayImage
    quad: FloatArray  # (4, 2) float32, crop coordinates
    tag_id: int
    source: str
    frame: int = -1  # source frame; -1 when unknown


def _composite_crop(strip: GrayImage, crop: dict[str, Any]) -> GrayImage:
    h, w = crop["crop_shape"]
    x = crop["canvas_x_offset"]
    return strip[:h, x : x + w]


def harvest_experiment(exp_dir: Path) -> list[Donor]:
    """Harvest every usable donor crop from one testset experiment."""
    manifest = json.loads((exp_dir / "manifest.json").read_text())
    pickle_path = manifest["pickle_path"]
    try:
        df = pd.read_pickle(pickle_path)
    except FileNotFoundError:
        logger.warning("donor harvest: missing pickle %s", pickle_path)
        return []

    corner_cache: dict[int, Any] = {}
    donors: list[Donor] = []

    for frame in manifest["frames"]:
        single = [
            c
            for c in frame["crops"]
            if len(c["gt_ids"]) == 1 and c["gt_ass_types"][0] == ASS_TYPE_ORIGINAL
        ]
        if not single:
            continue
        strip = cv2.imread(
            str(exp_dir / "composites" / frame["composite_file"]),
            cv2.IMREAD_GRAYSCALE,
        )
        if strip is None:
            continue
        for crop in single:
            tag_id = int(crop["gt_ids"][0])
            if tag_id not in corner_cache:
                corner_cache[tag_id] = load_corners(df, tag_id=tag_id)
            corners = corner_cache[tag_id]
            row = frame["frame_idx"]
            if corners is None or row >= len(corners):
                continue
            quad = np.asarray(corners[row], np.float32)
            if not np.isfinite(quad).all():
                continue
            quad = quad - np.asarray(crop["frame_offset_xy"], np.float32)
            img = _composite_crop(strip, crop)
            if img.size == 0:
                continue
            # A quad escaping the crop means the join picked the wrong row.
            h, w = img.shape
            if quad.min() < -2 or quad[:, 0].max() > w + 2 or quad[:, 1].max() > h + 2:
                continue
            donors.append(Donor(img.copy(), quad, tag_id, exp_dir.name, int(row)))
    return donors


def harvest_donors(testset_dir: str | Path, limit: int | None = None) -> list[Donor]:
    """Harvest donors across every experiment in a testset directory."""
    root = Path(testset_dir)
    donors: list[Donor] = []
    bar = tqdm(
        sorted(root.glob("*/manifest.json")),
        desc="donors",
        unit="video",
        disable=bool(os.environ.get("YOTO_NO_PROGRESS")),
    )
    for manifest in bar:
        donors.extend(harvest_experiment(manifest.parent))
        bar.set_postfix(donors=len(donors))
        logger.debug("donors so far: %d (%s)", len(donors), manifest.parent.name)
        if limit is not None and len(donors) >= limit:
            break
    return donors


def split_donors(
    donors: Sequence[Donor],
    val_frac: float = CLF_VAL_VIDEO_FRAC,
    frame_block: int = CLF_VAL_FRAME_BLOCK,
) -> tuple[list[Donor], list[Donor], dict[str, Any]]:
    """Split donors into train and validation without sharing a video.

    A donor's ``source`` is its testset sub-folder, i.e. one video.  The last
    ``round(val_frac * n)`` videos (at least one) are held out.  A testset of
    one video is split by blocks of ``frame_block`` frames instead -- every
    ``round(1 / val_frac)``-th block -- so the validation crops are never the
    next frame of a training crop.
    """
    videos = sorted({d.source for d in donors})
    if len(videos) > 1:
        n_val = min(len(videos) - 1, max(1, int(round(val_frac * len(videos)))))
        held = set(videos[-n_val:])
        train = [d for d in donors if d.source not in held]
        val = [d for d in donors if d.source in held]
        return (
            train,
            val,
            {
                "mode": "videos",
                "train": [v for v in videos if v not in held],
                "val": videos[-n_val:],
            },
        )
    every = max(2, int(round(1.0 / val_frac)))
    blocks = sorted({d.frame // frame_block for d in donors})
    held_b = {b for b in blocks if b % every == every - 1}
    if not held_b and len(blocks) > 1:
        held_b = {blocks[-1]}
    train = [d for d in donors if d.frame // frame_block not in held_b]
    val = [d for d in donors if d.frame // frame_block in held_b]
    return (
        train,
        val,
        {
            "mode": "frame_blocks",
            "train": [b for b in blocks if b not in held_b],
            "val": sorted(held_b),
        },
    )


def _rotate_quad(quad: FloatArray, degrees: float) -> FloatArray:
    center = quad.mean(axis=0)
    theta = np.deg2rad(degrees)
    rot = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        np.float32,
    )
    return ((quad - center) @ rot.T + center).astype(np.float32)


def _tag_source_quad(fam: TagFamily, px_per_cell: int, quiet_cells: int) -> FloatArray:
    """Corners of the tag's black border in the rendered image.

    An AprilTag detection's corners are the outer corners of the *black
    border*, which spans ``width_at_border`` cells inside the
    ``total_width`` grid -- not the grid itself.  Everything outside that box
    (the rest of the grid plus the quiet zone) is white margin, and it is what
    covers the donor's own tag when a rotated tag is pasted over it.
    """
    border_start = (fam.total_width - fam.width_at_border) // 2
    lo = float((quiet_cells + border_start) * px_per_cell)
    hi = float((quiet_cells + border_start + fam.width_at_border) * px_per_cell)
    # lb, rb, rt, lt -- the order yoto stores corners in.
    return np.array([[lo, hi], [hi, hi], [hi, lo], [lo, lo]], np.float32)


def _erase_tag(img: GrayImage, quad: FloatArray, grow: float = 1.0) -> GrayImage:
    """Paint out the donor's own tag so only the pasted one remains."""
    center = quad.mean(axis=0)
    grown = ((quad - center) * grow + center).round().astype(np.int32)
    mask = cv2.fillConvexPoly(np.zeros(img.shape, np.uint8), grown, 255)
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


def paste_tag(
    donor: Donor,
    fam: TagFamily,
    code_idx: int,
    rotation_deg: float,
    rng: np.random.Generator,
    tilt_deg: float = 0.0,
    azimuth_deg: float = 0.0,
) -> tuple[GrayImage, FloatArray]:
    """Warp a rendered tag into the donor's quad, matching its grey levels.

    Returns the pasted crop and the quad the tag now occupies.
    """
    quiet = 2
    tag = fam.render(code_idx, px_per_cell=RENDER_PX_PER_CELL, quiet_cells=quiet)
    src = _tag_source_quad(fam, RENDER_PX_PER_CELL, quiet)
    dst = _rotate_quad(donor.quad, rotation_deg)
    if tilt_deg > 0.0:
        dst = _tilt_quad(dst, tilt_deg, azimuth_deg, TILT_FOCAL_PX)

    # The donor still carries its own tag.  The rendered margin outside the
    # black border covers it, the way the real tag's white paper does -- but
    # a tilted donor quad can leave a sliver, so erase it first as well.
    base = _erase_tag(donor.image, donor.quad, grow=1.0)

    # Match the donor's own ink/paper levels so the paste does not announce
    # itself with impossible contrast.
    mask_src = np.full(tag.shape, 255, np.uint8)
    inside = cv2.fillConvexPoly(
        np.zeros(donor.image.shape, np.uint8), dst.round().astype(np.int32), 255
    )
    vals = donor.image[inside > 0]
    if vals.size >= 8:
        dark = float(np.percentile(vals, 5))
        light = float(np.percentile(vals, 95))
    else:
        dark, light = 40.0, 190.0
    if light - dark < 25.0:
        mid = 0.5 * (dark + light)
        dark, light = mid - 12.5, mid + 12.5
    tag = (dark + (tag.astype(np.float32) / 255.0) * (light - dark)).astype(np.uint8)

    mat = cv2.getPerspectiveTransform(src, dst)
    out = base
    warped = cv2.warpPerspective(
        tag, mat, (out.shape[1], out.shape[0]), flags=cv2.INTER_AREA
    )
    mask = cv2.warpPerspective(
        mask_src, mat, (out.shape[1], out.shape[0]), flags=cv2.INTER_AREA
    )
    alpha = (mask.astype(np.float32) / 255.0)[..., None][..., 0]
    out = out.astype(np.float32) * (1 - alpha) + warped.astype(np.float32) * alpha
    return out.clip(0, 255).astype(np.uint8), dst


def procedural_donor(
    rng: np.random.Generator,
    side_px: float,
    crop_px: int,
) -> Donor:
    """A procedural stand-in for a donor crop: gradient background, random quad."""
    bg = np.full((crop_px, crop_px), rng.integers(30, 110), np.float32)
    yy, xx = np.mgrid[0:crop_px, 0:crop_px].astype(np.float32)
    g = rng.normal(0, 0.6, 2)
    bg += g[0] * (xx - crop_px / 2) + g[1] * (yy - crop_px / 2)
    bg += rng.normal(0, 6.0, bg.shape)
    img = bg.clip(0, 255).astype(np.uint8)

    half = side_px / 2.0
    # Match the measured tag-centre vs box-centre offset of real crops
    # (median ~1.8 px): a Rayleigh radius with sigma 1.5, uniform direction.
    radius = float(rng.rayleigh(1.5))
    angle = float(rng.uniform(0, 2 * np.pi))
    cx = crop_px / 2.0 + radius * np.cos(angle)
    cy = crop_px / 2.0 + radius * np.sin(angle)
    quad = np.array(
        [
            [cx - half, cy + half],
            [cx + half, cy + half],
            [cx + half, cy - half],
            [cx - half, cy - half],
        ],
        np.float32,
    )
    # Sub-pixel corner noise only; real out-of-plane tilt is applied in
    # paste_tag, so that it reaches donors harvested from video too.
    quad += rng.normal(0, side_px * 0.04, quad.shape).astype(np.float32)
    return Donor(img, quad, -1, "procedural")


@dataclass
class DegradeParams:
    """Degradation magnitudes, all scaled from one strength in [0, 1]."""

    blur_sigma: float
    motion_len: float
    noise_sigma: float
    contrast: float
    gamma: float
    jpeg_quality: int
    dirt_blobs: int
    dirt_coverage: float


def draw_tilt(rng: np.random.Generator) -> tuple[float, float]:
    """Sample ``(tilt_deg, azimuth_deg)`` from :data:`TILT_BANDS`.

    The azimuth is uniform because an ant may lean in any direction; only
    the tilt is banded, to keep a frontal majority alongside a real tail.
    """
    w = np.array([b[0] for b in TILT_BANDS], np.float64)
    band = TILT_BANDS[int(rng.choice(len(TILT_BANDS), p=w / w.sum()))]
    return float(rng.uniform(band[1], band[2])), float(rng.uniform(0.0, 360.0))


def _tilt_quad(
    quad: FloatArray, tilt_deg: float, azimuth_deg: float, focal_px: float
) -> FloatArray:
    """Project ``quad`` as if its plane were tilted ``tilt_deg`` out of frame.

    The tag plane is rotated about an in-plane axis at ``azimuth_deg`` and
    projected through a pinhole at ``focal_px``.  Extent along the rotation
    axis is untouched; extent across it is compressed by ``cos(tilt)`` and
    gains depth, which is what makes one edge of a leaning tag shorter than
    the other.
    """
    center = quad.mean(axis=0)
    v = quad - center
    a = np.deg2rad(azimuth_deg)
    t = np.deg2rad(tilt_deg)
    axis = np.array([np.cos(a), np.sin(a)], np.float32)
    perp = np.array([-axis[1], axis[0]], np.float32)
    along = (v @ axis)[:, None] * axis
    across = v @ perp
    planar = along + perp * (across * np.cos(t))[:, None]
    depth = across * np.sin(t)
    scale = focal_px / np.maximum(focal_px + depth, 1.0)
    return (center + planar * scale[:, None]).astype(np.float32)


def draw_strength(rng: np.random.Generator) -> float:
    """Sample a per-example degradation strength from :data:`STRENGTH_BANDS`."""
    w = np.array([b[0] for b in STRENGTH_BANDS], np.float64)
    band = STRENGTH_BANDS[int(rng.choice(len(STRENGTH_BANDS), p=w / w.sum()))]
    return float(rng.uniform(band[1], band[2]))


def _strength_params(strength: float, rng: np.random.Generator) -> DegradeParams:
    """Every degradation field drawn from one overall strength."""
    s = float(np.clip(strength, 0.0, 1.0))
    return DegradeParams(
        blur_sigma=float(rng.uniform(0.0, 2.5 * s)),
        motion_len=float(rng.uniform(0.0, 7.0 * s)) if rng.random() < 0.5 else 0.0,
        # Real crops sit at a high-frequency residual of 3.3-5.1 grey levels
        # (the video is already encoded and denoised), so sensor noise is a
        # minor term here; the hard cases are lost contrast and occlusion,
        # not grain.  22*s put visible speckle on samples that should have
        # looked smooth and out of focus.
        noise_sigma=float(rng.uniform(0.0, 6.0 * s)),
        contrast=float(1.0 - rng.uniform(0.0, 0.75 * s)),
        gamma=float(np.exp(rng.uniform(-0.5, 0.47) * s)),
        jpeg_quality=int(round(100 - rng.uniform(0.0, 55.0 * s))),
        # Dirt is drawn independently of ``s``: a lightly blurred tag is as
        # likely to have caught debris as a badly blurred one, and tying the
        # two together is what emptied earlier pools of dirt entirely.
        dirt_blobs=(int(rng.integers(1, 5)) if rng.random() < DIRT_PROB else 0),
        dirt_coverage=float(rng.uniform(0.02, 0.45)),
    )


def scaled_params(strength: float, rng: np.random.Generator) -> DegradeParams:
    """Draw a degradation recipe at the given overall strength.

    Every strength-driven field is drawn as before; blur, motion, contrast
    and dirt are then redrawn on their own rates (see :data:`SHARP_FRAC`).
    The base draw is kept so the random stream matches the shipped pool.
    """
    p = _strength_params(strength, rng)
    s = float(np.clip(strength, 0.0, 1.0))
    if rng.random() < SHARP_FRAC:
        blur, motion = float(rng.uniform(0.0, 0.3)), 0.0
    else:
        blur = float(rng.uniform(*BLUR_RANGE))
        motion = (
            float(rng.uniform(*MOTION_RANGE)) if rng.random() < MOTION_PROB else 0.0
        )
    return dataclasses.replace(
        p,
        blur_sigma=blur,
        motion_len=motion,
        contrast=float(1.0 - rng.uniform(0.0, 0.45 * s)),
        dirt_blobs=(1 if rng.random() < DIRT_PROB else 0),
        dirt_coverage=0.3,
    )


def _fragment(
    shape: tuple[int, int], center: FloatArray, side: float, rng: np.random.Generator
) -> np.ndarray | None:
    """A soft, rough-edged occluder mask covering part of the tag face."""
    h, w = shape
    area_frac = float(rng.uniform(*FRAG_AREA))
    r = max(1.5, float(np.sqrt(area_frac / np.pi)) * side)
    sig = max(0.6, r * float(rng.uniform(*FRAG_ROUGH)))
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sig)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    off = side * float(rng.uniform(0.0, 0.35))
    ang = float(rng.uniform(0, 2 * np.pi))
    d = np.hypot(
        xx - (center[0] + off * np.cos(ang)), yy - (center[1] + off * np.sin(ang))
    )
    field = noise / max(noise.std(), 1e-6) - 1.6 * (d / max(r, 1e-6))
    cy, cx = int(round(center[1])), int(round(center[0]))
    hw = int(round(side / 2))
    face = field[max(cy - hw, 0) : cy + hw, max(cx - hw, 0) : cx + hw]
    if face.size == 0:
        return None
    m = (field >= float(np.percentile(face, 100.0 * (1.0 - area_frac)))).astype(
        np.uint8
    )
    n, lab = cv2.connectedComponents(m)
    if n > 1:
        want = lab[int(np.clip(cy, 0, h - 1)), int(np.clip(cx, 0, w - 1))]
        if want == 0:
            vals, cnt = np.unique(lab[lab > 0], return_counts=True)
            if not len(vals):
                return None
            want = vals[int(np.argmax(cnt))]
        m = (lab == want).astype(np.float32)
    return cv2.GaussianBlur(
        m.astype(np.float32), (0, 0), max(0.5, side * float(rng.uniform(*FRAG_EDGE)))
    )


def _add_dirt(
    img: GrayImage,
    quad: FloatArray,
    params: DegradeParams,
    rng: np.random.Generator,
) -> GrayImage:
    """Occlude part of the tag the way real dirt on a tag does."""
    if params.dirt_blobs == 0:
        return img
    out = img.astype(np.float32)
    center = quad.mean(axis=0)
    side = float(np.linalg.norm(quad[1] - quad[0]))
    # The tag's own levels, so "half way to the ink" means the same thing
    # whatever the donor's exposure.
    inside = np.zeros(out.shape[:2], np.uint8)
    cv2.fillConvexPoly(inside, quad.round().astype(np.int32), (255,))
    vals = out[inside > 0]
    if vals.size < 8:
        return img
    paper, ink = float(np.percentile(vals, 95)), float(np.percentile(vals, 5))
    if paper - ink < 20.0:
        paper, ink = paper + 10.0, ink - 10.0
    for _ in range(1 + (rng.random() < FRAG_SECOND_PROB)):
        m = _fragment(out.shape, center, side, rng)
        if m is None:
            continue
        lev = paper + float(rng.uniform(*FRAG_LEVEL_T)) * (ink - paper)
        a = float(rng.uniform(*FRAG_ALPHA))
        gr = cv2.GaussianBlur(
            rng.normal(0, 1, out.shape).astype(np.float32),
            (0, 0),
            max(1.5, side * 0.25),
        )
        gr = (gr - gr.min()) / max(float(np.ptp(gr)), 1e-6)
        am = m * a * (FRAG_GRAD[0] + (FRAG_GRAD[1] - FRAG_GRAD[0]) * gr)
        out = out * (1 - am) + float(np.clip(lev, 0, 255)) * am
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade(
    img: GrayImage,
    quad: FloatArray,
    params: DegradeParams,
    rng: np.random.Generator,
) -> GrayImage:
    """Apply the degradation recipe, in the order a camera would."""
    out = _add_dirt(img, quad, params, rng).astype(np.float32)

    if params.motion_len > 1.0:
        k = int(round(params.motion_len)) | 1
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        angle = float(rng.uniform(0, 180))
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        ksum = kernel.sum()
        if ksum > 0:
            out = cv2.filter2D(out, -1, kernel / ksum)

    if params.blur_sigma > 0.05:
        out = cv2.GaussianBlur(out, (0, 0), params.blur_sigma)

    mean = float(out.mean())
    out = mean + (out - mean) * params.contrast
    out = 255.0 * np.power(np.clip(out, 0, 255) / 255.0, params.gamma)

    if params.noise_sigma > 0.2:
        out = out + rng.normal(0, params.noise_sigma, out.shape)

    res = np.clip(out, 0, 255).astype(np.uint8)

    if params.jpeg_quality < 100:
        ok, buf = cv2.imencode(
            ".jpg", res, [int(cv2.IMWRITE_JPEG_QUALITY), params.jpeg_quality]
        )
        if ok:
            res = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return res


def _box_crop(img: GrayImage, out_px: int) -> GrayImage:
    """The whole crop -- the padded YOLO box -- resampled to ``out_px`` square.

    Scale comes from the box, not the camera, so a model trained on these
    reads a recording at another working distance without a scale factor.
    Measured against a fixed 48 px window cut at the box centre: +11,495
    rescued tags at 99% precision over three seeds, disjoint ranges.
    """
    out = cv2.resize(img, (out_px, out_px), interpolation=cv2.INTER_LINEAR)
    return np.asarray(out, dtype=np.uint8)


def _mid(img: GrayImage) -> FloatArray:
    h, w = img.shape[:2]
    return np.array([w / 2.0, h / 2.0], np.float32)


def synth_patch(
    donor: Donor,
    fam: TagFamily,
    code_idx: int,
    strength: float,
    rng: np.random.Generator,
    out_px: int = STORE_SIZE,
) -> tuple[GrayImage, dict[str, Any]]:
    """One training sample: pasted tag, degraded, the whole box resampled."""
    rotation = float(rng.uniform(0, 360))
    tilt, azimuth = draw_tilt(rng)
    pasted, quad = paste_tag(
        donor, fam, code_idx, rotation, rng, tilt_deg=tilt, azimuth_deg=azimuth
    )
    base_sigma = max(0.15, float(rng.normal(BASE_BLUR_SIGMA, BASE_BLUR_JITTER)))
    pasted = cv2.GaussianBlur(pasted, (0, 0), base_sigma)
    params = scaled_params(strength, rng)
    img = degrade(pasted, quad, params, rng)
    patch = _box_crop(img, out_px)
    meta = {
        "tag_id": code_idx,
        "rotation_deg": rotation,
        "tilt_deg": tilt,
        "azimuth_deg": azimuth,
        "donor": donor.source,
        "donor_tag_id": donor.tag_id,
        "strength": strength,
        "base_blur_sigma": base_sigma,
        **params.__dict__,
    }
    return patch, meta


def negative_patch(
    donor: Donor,
    strength: float,
    rng: np.random.Generator,
    out_px: int = STORE_SIZE,
) -> tuple[GrayImage, dict[str, Any]]:
    """A crop with no tag in it -- what a YOLO false positive looks like.

    Three kinds, because a box with no readable tag arrives three ways: the
    detector boxed an ant carrying no tag, it boxed the wrong part of the
    animal, or it fired on background.

    Kind 1 shifts a centre the whole-box crop ignores, so it currently
    equals kind 0; its draw is kept so the shipped pool reproduces.
    """
    kind = int(rng.integers(3))
    if kind == 0:
        img = _erase_tag(donor.image, donor.quad, grow=1.4)
        center = _mid(img)
    elif kind == 1:
        # Boxed off the tag: erase it, then look well away from where it was.
        img = _erase_tag(donor.image, donor.quad, grow=1.4)
        side = float(np.linalg.norm(donor.quad[1] - donor.quad[0]))
        offset = rng.normal(0, side * 0.9, 2).astype(np.float32)
        center = _mid(img) + offset
    else:
        img = procedural_donor(rng, 19.0, max(out_px, donor.image.shape[0])).image
        center = _mid(img)

    base_sigma = max(0.15, float(rng.normal(BASE_BLUR_SIGMA, BASE_BLUR_JITTER)))
    img = cv2.GaussianBlur(img, (0, 0), base_sigma)
    params = scaled_params(strength, rng)
    quad = np.array([center, center, center, center], np.float32)
    img = degrade(img, quad, params, rng)
    patch = _box_crop(img, out_px)
    meta = {
        "tag_id": -1,
        "rotation_deg": float("nan"),
        "donor": donor.source,
        "donor_tag_id": donor.tag_id,
        "strength": strength,
        "base_blur_sigma": base_sigma,
        "negative_kind": kind,
        **params.__dict__,
    }
    return patch, meta


def decode_rate(
    patches: Sequence[GrayImage],
    expected: Sequence[int],
    detector: Any,
) -> float:
    """Fraction of patches the real decoder reads, and reads correctly."""
    if not patches:
        return 0.0
    hits = 0
    for patch, want in zip(patches, expected):
        try:
            dets = detector.detect(np.ascontiguousarray(patch))
        except Exception:
            continue
        if dets and int(dets[0]["id"]) == int(want):
            hits += 1
    return hits / len(patches)


def calibrate_strength(
    donors: Sequence[Donor],
    fam: TagFamily,
    max_tag_id: int,
    detector: Any,
    target: float = 0.4,
    probe: int = 400,
    steps: int = 7,
    seed: int = 0,
) -> tuple[float, float]:
    """Bisect degradation strength until the decoder's hit rate meets target.

    Returns the chosen strength and the rate measured at it.  Calibrates
    magnitude, not composition: the mix of blur, dirt and noise is whatever
    :func:`scaled_params` draws.
    """
    lo, hi = 0.0, 1.0
    best = (0.0, 1.0)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        rng = np.random.default_rng(seed)
        patches, expected = [], []
        for _ in range(probe):
            donor = donors[int(rng.integers(len(donors)))]
            code_idx = int(rng.integers(max_tag_id + 1))
            patch, _ = synth_patch(donor, fam, code_idx, mid, rng)
            patches.append(patch)
            expected.append(code_idx)
        rate = decode_rate(patches, expected, detector)
        best = (mid, rate)
        logger.info("calibration: strength %.3f -> decode rate %.3f", mid, rate)
        if rate > target:
            lo = mid
        else:
            hi = mid
    return best


def real_patch(donor: Donor, out_px: int = STORE_SIZE) -> GrayImage:
    """The donor's own pixels, cropped the way the synthetic samples are."""
    return _box_crop(donor.image, out_px)


def build_pool(
    out_dir: str | Path,
    donors: Sequence[Donor],
    fam: TagFamily,
    max_tag_id: int,
    n_samples: int,
    strength: float | None = None,
    synth_frac: float = 0.85,
    negative_frac: float = 0.0,
    out_px: int = STORE_SIZE,
    seed: int = 0,
    detector: Any = None,
) -> dict[str, Any]:
    """Generate a pool of samples to disk as a uint8 memmap plus labels.

    ``synth_frac`` is the share drawn from real donor crops (generator A);
    the rest use procedural backgrounds (generator B).  ``negative_frac`` is
    the share carrying no tag at all, labelled ``max_tag_id + 1`` so the model
    can say "no tag" instead of guessing an id.

    ``strength`` fixes the degradation for every sample; leaving it ``None``
    draws one per sample from :func:`draw_strength`, which is what a real
    colony looks like and what the model needs to see.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        out / "images.npy", mode="w+", dtype=np.uint8, shape=(n_samples, out_px, out_px)
    )
    labels = np.zeros(n_samples, np.int16)
    rng = np.random.default_rng(seed)
    sides = np.array([float(np.linalg.norm(d.quad[1] - d.quad[0])) for d in donors])
    side_med = float(np.median(sides)) if sides.size else 19.0
    rows: list[dict[str, Any]] = []
    decoded = 0

    n_classes = max_tag_id + 2 if negative_frac > 0 else max_tag_id + 1
    no_tag_label = max_tag_id + 1

    for i in tqdm(
        range(n_samples),
        desc=f"pool {out.name}",
        unit="crop",
        mininterval=1,
        disable=bool(os.environ.get("YOTO_NO_PROGRESS")),
    ):
        code_idx = int(rng.integers(max_tag_id + 1))
        if rng.random() < synth_frac and donors:
            donor = donors[int(rng.integers(len(donors)))]
        else:
            side = float(rng.normal(side_med, max(0.5, side_med * 0.06)))
            donor = procedural_donor(rng, side, out_px)
        s_i = draw_strength(rng) if strength is None else strength
        if negative_frac > 0 and rng.random() < negative_frac:
            patch, meta = negative_patch(donor, s_i, rng, out_px)
            code_idx = no_tag_label
        else:
            patch, meta = synth_patch(donor, fam, code_idx, s_i, rng, out_px)
        images[i] = patch
        labels[i] = code_idx
        if detector is not None and i % 20 == 0:
            decoded += int(decode_rate([patch], [code_idx], detector) > 0)
        rows.append(meta)

    images.flush()
    np.save(out / "labels.npy", labels)
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    info = {
        "n_samples": n_samples,
        "out_px": out_px,
        "family": fam.name,
        "max_tag_id": max_tag_id,
        "n_classes": n_classes,
        "no_tag_label": no_tag_label if negative_frac > 0 else None,
        "negative_frac": negative_frac,
        "strength": strength if strength is not None else "per-sample",
        "strength_bands": STRENGTH_BANDS,
        "dirt_prob": DIRT_PROB,
        "crop_mode": "box",
        "recipe": "v11c-box",
        "tilt_bands": TILT_BANDS,
        "tilt_focal_px": TILT_FOCAL_PX,
        "base_blur_sigma": BASE_BLUR_SIGMA,
        "synth_frac": synth_frac,
        "n_donors": len(donors),
        "donor_ids": sorted({int(d.tag_id) for d in donors}),
        "donor_side_px_median": side_med,
        "per_class_min": int(np.bincount(labels, minlength=max_tag_id + 1).min()),
        "probe_decode_rate": decoded / max(1, n_samples // 20),
    }
    (out / "dataset.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def save_real_set(
    out_dir: str | Path, donors: Sequence[Donor], out_px: int = STORE_SIZE
) -> int:
    """Save untouched donor crops as a real-data validation set."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not donors:
        return 0
    imgs = np.stack([real_patch(d, out_px) for d in donors])
    np.save(out / "images.npy", imgs)
    np.save(out / "labels.npy", np.array([d.tag_id for d in donors], np.int16))
    return len(donors)
