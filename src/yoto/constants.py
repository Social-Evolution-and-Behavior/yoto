"""Named constants used throughout the YOTO package.

All magic numbers and default configuration values live here so they can
be referenced, overridden, and documented in a single place.
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# YOLO detection defaults
# ---------------------------------------------------------------------------

#: Minimum confidence score for a YOLO bounding-box to be kept.
DEFAULT_CONF_THRESHOLD: float = 0.1

#: Per-axis padding ratio added around each YOLO bounding box before
#: cropping for AprilTag decoding.  Each side grows by
#: ``pad_ratio * box_dimension`` (independently in x and y), so the
#: padding scales with the apparent tag size — useful when the camera
#: height changes between recordings.  Default ``0.34`` matches the
#: empirical sweet spot for the CleanSlab/IR dataset where the median
#: box dimension is ~35 px and 12 px each side decodes best.
DEFAULT_PAD_RATIO: float = 0.34

#: IoU threshold for non-maximum suppression.
DEFAULT_IOU_THRESHOLD: float = 0.4

#: YOLO input resolution (square side length).
DEFAULT_TARGET_SIZE: int = 1024

#: Maximum detections per frame passed to NMS.
DEFAULT_MAX_DETECTIONS: int = 300

#: Default batch size for the fast (NVDEC) pipeline.
DEFAULT_BATCH_SIZE: int = 2

#: Maximum allowed distance between an AprilTag decode's center and the
#: center of its source YOLO box, expressed as a fraction of the box's
#: shorter side: ``threshold = max_offset_ratio * min(box_w, box_h)``.
#: Tags decoded outside that radius are dropped — almost always
#: AprilTag finding a quad in the padding region rather than the actual
#: tag.  ``0.6`` permits a tag center to fall in the central 1.2 *
#: min(box_w, box_h) square around the box center, generous enough that
#: it doesn't fire on slightly off-center genuine decodes.
DEFAULT_MAX_TAG_OFFSET_RATIO: float = 0.6

# ---------------------------------------------------------------------------
# AprilTag detection defaults
# ---------------------------------------------------------------------------

#: Default AprilTag family (Social Evolution & Behavior fork).
DEFAULT_TAG_FAMILY: str = "tag36ARTag"

#: Every family the bundled AprilTag decoder (the LSEB fork) accepts, as it
#: lists them itself when given an unknown name.  The live page offers
#: these as a menu.
APRILTAG_FAMILIES: tuple[str, ...] = (
    "tag36ARTag",
    "tag36h11",
    "tag36h10",
    "tag25h9",
    "tag16h5",
    "tagCircle21h7",
    "tagCircle49h12",
    "tagStandard41h12",
    "tagStandard52h13",
    "tagCustom48h12",
    "tagBCH64",
)

#: Maximum Hamming-distance correction allowed during decoding.
DEFAULT_MAX_HAMMING: int = 3

#: Decimation factor for the AprilTag quad detector.
DEFAULT_DECIMATE: float = 1.5

#: Gaussian blur sigma applied before decoding.
DEFAULT_BLUR: float = 0.7

#: Whether to refine detected edges for sub-pixel accuracy (0 = off).
DEFAULT_REFINE_EDGES: int = 0

#: Sharpening applied during decoding.
DEFAULT_DECODE_SHARPENING: float = 1.0

#: Number of threads used inside a single ``detect()`` call.
DEFAULT_APRILTAG_THREADS: int = 4

#: Number of threads passed to the apriltag C library constructor.
DEFAULT_DETECTOR_THREADS: int = 6

#: Deglitch parameter for the quad-tree phase.
DEFAULT_QTP_DEGLITCH: int = 1

# ---------------------------------------------------------------------------
# Image pre-processing defaults (simple pipeline)
# ---------------------------------------------------------------------------

#: Kernel size for the unsharp-mask Gaussian blur.
DEFAULT_UNSHARP_KERNEL: tuple[int, int] = (11, 11)

#: Sigma for the unsharp-mask Gaussian blur.
DEFAULT_UNSHARP_SIGMA: float = 3.0

#: Strength multiplier for the unsharp mask.
DEFAULT_UNSHARP_AMOUNT: float = 5.0

#: Contrast enhancement factor (PIL mode).
DEFAULT_CONTRAST_FACTOR: float = 1.75

# ---------------------------------------------------------------------------
# Image pre-processing defaults (fast pipeline — cv2 mode)
# ---------------------------------------------------------------------------

#: Kernel size for unsharp mask in the fast pipeline.
FAST_UNSHARP_KERNEL: tuple[int, int] = (9, 9)

#: Sigma for unsharp mask in the fast pipeline.
FAST_UNSHARP_SIGMA: float = 2.75

#: Strength multiplier for unsharp mask in the fast pipeline.
FAST_UNSHARP_AMOUNT: float = 5.0

#: OpenCV ``convertScaleAbs`` alpha (gain) for contrast.
FAST_CV2_ALPHA: float = 2.0

#: OpenCV ``convertScaleAbs`` beta (bias) for contrast.
FAST_CV2_BETA: float = -80.0

#: Contrast factor for PIL-based enhancement in the fast pipeline.
FAST_CONTRAST_FACTOR: float = 1.75

#: Decimation factor for the fast pipeline (slightly more aggressive).
FAST_DECIMATE: float = 2.0

#: Decode sharpening for the fast pipeline.
FAST_DECODE_SHARPENING: float = 0.5

# ---------------------------------------------------------------------------
# Data cleaning defaults
# ---------------------------------------------------------------------------

#: Minimum share of the recording a tag ID must be seen in to be kept.
#: A fraction rather than a frame count because the same colony filmed for
#: ten minutes and for two hours should lose the same tags: at a fixed 100
#: frames, a 1500-frame clip keeps nothing and a 24-hour recording keeps
#: every spurious decode.  0.005 is 90 frames of an 18 000-frame video,
#: which is where the fixed threshold of 100 used to sit.
MIN_DETECTION_FRAC: float = 0.005

#: First synthetic tag ID, for a track that is plainly one animal but
#: carries no readable identity.
#:
#: Reserved rather than allocated here: knowing how many tags a recording
#: holds (``--nb-tags``) is what tells the pipeline a track may exist with
#: nowhere to go yet, and the slot is only materialised once something is
#: actually written into it -- an empty column would show downstream as a
#: tag that was never there.  The base clears every real family: the
#: largest shipped codebook, tag36ARTag, has 1001 codes.
PLACEHOLDER_TAG_ID_BASE: int = 10_000

#: Smallest crop side, as a multiple of ``decimate``, that may be handed
#: to the AprilTag decoder.  The decoder divides the image by ``decimate``
#: before looking for quads, and a decimated image only a few pixels
#: across makes its C code divide by zero or read past the end of its
#: buffer — which kills the whole process, not just the frame.
#:
#: Measured against the shipped detector, the smallest side that survives
#: is 3 px at ``decimate`` 1.0, 6 at 1.5, 5 at 2.0, 7 at 3.0, 9 at 4.0,
#: 13 at 6.0 and 17 at 8.0 — not monotonic, so this is a bound rather
#: than a fit.  Four times ``decimate`` clears every measured value and
#: is exact at the shipped default of 1.5.  A crop this small holds
#: under four pixels of tag after decimation and could never decode a
#: 36-bit payload anyway, so nothing real is lost by dropping it.
MIN_CROP_DECIMATE_FACTOR: float = 4.0

#: Maximum gap length (frames) that linear interpolation will bridge.
DEFAULT_INTERPOLATION_LIMIT: int = 5

#: Maximum gap length (frames) that the YOLO-fill pass will bridge.
#: ``0`` (default) disables the cap — gap length is controlled instead
#: by ``DEFAULT_MAX_CONSECUTIVE_MISSES`` so chains die on their own when
#: the evidence runs out.  Set to a positive integer to add a hard cap.
DEFAULT_YOLO_FILL_LIMIT: int = 0

#: Multiplier applied to the median tag side length (pixels) to obtain
#: the maximum distance between a YOLO box and a tag's anchor position
#: for the YOLO-fill match to be accepted.  Constant — does NOT scale
#: with gap age, so long gaps stay tightly bounded.
DEFAULT_TAG_SIZE_MULTIPLIER: float = 2.0

#: Maximum number of consecutive frames inside a chain where no YOLO
#: box is within the search radius before the chain is broken (anchor cleared).
#: Lets short stretches of bad YOLO detection survive without letting
#: the chain drift off when the tag really has left the scene.
DEFAULT_MAX_CONSECUTIVE_MISSES: int = 10

#: When re-chaining after a prune pass, restrict candidates to only the
#: tags whose YOLO fills were pruned (``True``), rather than letting all
#: tags compete for the freed boxes (``False``, default).
DEFAULT_RECHAIN_AFFECTED_ONLY: bool = False

#: Maximum distance (pixels) between consecutive frames before a
#: detection is considered a tracking jump and deleted.
DEFAULT_MAX_JUMP_DISTANCE: float = 100.0

#: Experimental: run a "long-gap recovery" sweep after final interpolation.
#: For each tag with a NaN gap longer than
#: ``DEFAULT_MIN_GAP_RECOVERY_FRAMES``, match each gap frame to the closest
#: unclaimed YOLO box within ``median_tag_side_px * tag_size_multiplier`` of the
#: gap's leading OR trailing anchor (anchors are *fixed* — they don't
#: drift).  Targets the "temporarily dirty AprilTag on a stopped ant"
#: failure mode.  Off by default.
DEFAULT_RECOVER_LONG_GAPS: bool = False

#: Minimum gap length (frames) for the long-gap recovery sweep.
DEFAULT_MIN_GAP_RECOVERY_FRAMES: int = 10

#: Experimental: run one additional ``_delete_jump_blocks`` pass at the
#: very end of cleaning (after step 7 / optional gap recovery).  Off by
#: default — there as a safety net for A/B comparisons.
DEFAULT_FINAL_JUMP_PASS: bool = False

#: Default ``--dataname`` suffix used by ``yoto detect`` and ``yoto clean``.
#: Matches the leading-underscore convention (e.g. produces
#: ``<stem>_apriltagDetect14_clean.pkl``).
DEFAULT_DATANAME: str = "_apriltagDetect14"

#: Physical side length of a single AprilTag border, in millimetres.
#: Used by :func:`yoto.cleaning.compute_pixel_scale` to convert the
#: median measured tag-side length (px) into a ``mm_per_px`` scale.
DEFAULT_TAG_SIZE_MM: float = 0.4

#: Body length of the tracked animal, in millimetres.  Sets the side of
#: the per-tag crop window written by ``yoto render --crops``: a clonal
#: raider ant is about 3 mm, against a 0.4 mm tag on its back.
DEFAULT_ANT_SIZE_MM: float = 3.0

#: Shortest per-tag crop clip worth exporting, in frames.  One full
#: 64-frame temporal window for a frame-label behaviour model; a shorter
#: clip cannot fill one and only adds annotation work.
DEFAULT_MIN_SEGMENT_FRAMES: int = 64

#: Fraction of the crop window counting as "well inside it" when
#: ``render --crop-bridge`` decides whether a tag that vanished and
#: reappeared ever left the window.  0.75 leaves an eighth of the window
#: as a border on each side: a return inside the box is a return with
#: margin, not one at the edge where the animal may well have gone out
#: and come back.
DEFAULT_CROP_BRIDGE_FRACTION: float = 0.75

#: Target total number of tag corners to sample when measuring scale.
#: Stratified across all tag IDs and evenly spread in time within each
#: ID, so the median is robust to both ID-specific bias and temporal
#: drift (e.g. focus / camera-height changes mid-recording).
DEFAULT_SCALE_SAMPLE_SIZE: int = 5000

# ---------------------------------------------------------------------------
# Tag ID filtering
# ---------------------------------------------------------------------------

#: Tags with IDs above this value are discarded when decoding the
#: default :data:`DEFAULT_TAG_FAMILY` (ARTag).
MAX_VALID_TAG_ID: int = 239

#: Looser ceiling used for non-ARTag families (e.g. ``tag25h9``,
#: ``tag36h11``), which have larger valid-ID ranges than ARTag.
DEFAULT_MAX_TAG_ID_OTHER: int = 999


def default_max_tag_id_for_family(family: str) -> int:
    """Family-aware default for the max-tag-id discard threshold.

    Returns :data:`MAX_VALID_TAG_ID` for the ARTag family
    (:data:`DEFAULT_TAG_FAMILY`); :data:`DEFAULT_MAX_TAG_ID_OTHER`
    otherwise.  Override via ``yoto detect --max-tag-id``.
    """
    return (
        MAX_VALID_TAG_ID if family == DEFAULT_TAG_FAMILY else DEFAULT_MAX_TAG_ID_OTHER
    )


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

#: Video file extensions recognised by the CLI and detection pipeline.
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mkv", ".mov"})

#: Image file extensions recognised by the simple detection pipeline.
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
)

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------

#: Name of the per-recording output sub-directory created by yoto.
TRACKING_DIR: str = "tracking"

#: Shared base for every ``yoto train`` tool's output, inside :data:`TRACKING_DIR`.
TRAINING_SUBDIR: str = "training"

#: ``build-testset`` output directory, under :data:`TRAINING_SUBDIR`.
TESTSET_SUBDIR: str = "apriltag_testset"

#: Standard sub-directories created inside :data:`TRACKING_DIR`.
TRACKING_SUBDIRS: dict[str, str] = {
    "raw_data": "raw_data",
    "clean_data": "clean_data",
    "video_output": "video_output",
    "crop_video": "crop_video",
    "image_output": "image_output",
    "image_data": "data",
    "logs": "logs",
}

# ---------------------------------------------------------------------------
# Model weights
# ---------------------------------------------------------------------------


def _resolve_default_weights() -> str:
    """Locate the default YOLO weights across source and installed layouts.

    Checks, in order: the ``YOTO_WEIGHTS`` env var, weights bundled inside
    the package, the source-tree ``<repo>/models/`` dir, and a ``models/``
    dir under the current working directory (running from the repo root).
    Returns the first that exists; otherwise the source-tree path, so the
    "file not found" error names a sensible location.
    """
    env = os.environ.get("YOTO_WEIGHTS")
    if env:
        return env
    here = os.path.dirname(__file__)
    candidates = [
        os.path.join(here, "models", "detect34.pt"),  # bundled in the package
        os.path.join(here, "..", "..", "models", "detect34.pt"),  # source tree
        os.path.join(os.getcwd(), "models", "detect34.pt"),  # run from repo root
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.normpath(c)
    return os.path.normpath(candidates[1])


#: Default YOLO weights path. Override with the ``YOTO_WEIGHTS`` env var or
#: the ``--yoloweights`` flag.
DEFAULT_WEIGHTS: str = _resolve_default_weights()

# ---------------------------------------------------------------------------
# Video overlay defaults
# ---------------------------------------------------------------------------

#: Length of the trail drawn behind each tag (in frames).
DEFAULT_TRAIL_LENGTH: int = 50

#: How many recent frames to skip (no trail segment drawn for these).
DEFAULT_TRAIL_SKIP: int = 4

#: Random seed used to generate per-tag colors (deterministic palette).
TAG_COLOR_SEED: int = 42

# ---------------------------------------------------------------------------
# Data column names (used in the MultiIndex DataFrame)
# ---------------------------------------------------------------------------

COL_FRAME: str = "frame"
COL_CENTER_X: str = "center_x"
COL_CENTER_Y: str = "center_y"
COL_BOX_X1: str = "box_x1"
COL_BOX_Y1: str = "box_y1"
COL_BOX_X2: str = "box_x2"
COL_BOX_Y2: str = "box_y2"
COL_ASS_TYPE: str = "ass_type"
COL_DISTANCE: str = "distance"

# Backup tag classifier, written into the `_yolo` sidecar by `detect` when
# --tag-classifier is given.  Unthresholded: `detect` records, `clean` decides.
COL_CLF_TAG_ID: str = "clf_tag_id"
COL_CLF_CONFIDENCE: str = "clf_confidence"
#: Presence ("is a tag at all"), kept separate because `clf_confidence` is
#: already the identity margin multiplied by this, so the two failure modes --
#: unreadable tag vs. not a tag -- are indistinguishable without it.
COL_CLF_TAG_PROB: str = "clf_tag_prob"
#: The presence logit itself, before the sigmoid.  Measured on video 000000,
#: a readable tag scores about +37 and a reviewed tagless crop about +8 --
#: both of which are 1.0000 once squashed, because float32 has nothing left
#: between sigmoid(16) and one.  The probability is kept for readability; this
#: is the column a threshold can actually be set on.
COL_CLF_TAG_LOGIT: str = "clf_tag_logit"
#: Top-two codeword margin, the other factor of `clf_confidence`.  Storing
#: both factors is what lets a consumer separate "sure it is a tag, cannot
#: read it" from "legible, probably not a tag" without the logit sidecar.
COL_CLF_BIT_MARGIN: str = "clf_bit_margin"

#: Suffix of the dense float16 logit sidecar accompanying `_yolo`.
CLF_LOGITS_SUFFIX: str = "_clf_logits"

# ---------------------------------------------------------------------------
# Classifier verification of YOLO-filled runs
# ---------------------------------------------------------------------------

#: Whether `clean` checks its YOLO-filled runs against the tag classifier.
#: Off by default: it only ever *removes* fill, so turning it on changes the
#: output of a pipeline that was already tuned without it.
DEFAULT_CLF_VERIFY: bool = False

#: Shortest YOLO-filled run worth checking, in frames.  A three-frame bridge
#: between two ORIGINAL decodes is pinned at both ends and almost never the
#: drift case; checking it would spend a classifier read to risk deleting a
#: cell that is right.  The long runs are where the chain matcher has room
#: to walk onto a neighbouring ant.
DEFAULT_CLF_VERIFY_MIN_RUN: int = 10

#: Largest Hamming distance between a run's pooled fingerprint and the tag's
#: own codeword that still counts as agreement.
#:
#: The bound is a property of the codebook, not a tunable.  tag36ARTag's 240
#: codewords sit at a minimum distance of 12 from each other -- measured, and
#: every id's nearest neighbour is at exactly 12 -- which would allow 5.  But
#: the classifier's bits are canonical by *training*, not by construction:
#: the crop comes from an axis-aligned YOLO box at whatever angle the ant is
#: lying at, and the net learned to undo that rotation.  Across the four
#: rotations the minimum separation falls to 10, and 239 of the 240 ids have
#: some rotation of another id only 10 bits away, so a 90-degree mistake
#: lands near a *different* id's codeword.  floor((10-1)/2) = 4 is the
#: largest radius that cannot reach two codewords at once.
DEFAULT_CLF_VERIFY_MAX_HAMMING: int = 4

#: Fewest usable boxes a run needs before its verdict is trusted.  Below
#: this the run is left alone -- too little evidence is a reason to abstain,
#: never a reason to delete.
DEFAULT_CLF_VERIFY_MIN_SUPPORT: int = 5

#: Bit-margin floor a box must clear to contribute to an identity read.
#:
#: The gate is legibility, not presence.  A tag only reads when it faces the
#: camera, and an ant walking up the side of the arena carries a perfectly
#: good tag that no model can see; the presence head still says yes, because
#: it recognises a tagged *animal* rather than a readable tag.  Admitting
#: those frames means taking the sign of bit logits near zero, which is
#: noise dressed up as a confident fingerprint.  The top-two codeword margin
#: separates the two cleanly: measured over 990 666 boxes of video 000000,
#: 98.8% of AprilTag-decodable boxes clear 2.0 against 0.9% of the rest.
DEFAULT_CLF_MIN_MARGIN: float = 2.0

#: Legible frames pooled per rolling window when reading a filled run.
#:
#: One median over a whole run cannot express the failure that actually
#: happens -- right ant for 300 frames, wrong one for 250 -- and blends the
#: two into a fingerprint matching neither, condemning the correct half with
#: the rest.  Fifteen frames is enough for the median to outvote a bad read
#: and short enough to localise a switch to the legible frames around it.
DEFAULT_CLF_VERIFY_WINDOW: int = 15

#: Two tags closer than this many tag sides at one frame are one animal.
#:
#: The unit is ``median_tag_side_px``, the decoded tag's side (19.1 px on the
#: recording this was calibrated on -- not the YOLO box, which is larger).
#: Across 398 538 pairs of two *different* rostered tags decoded in the same
#: frame of video 000000, the closest pair was 1.48 sides apart and the 0.1%
#: quantile 3.44: two decodes are two real tags, so that is the floor for
#: genuine proximity.  1.25 sits 4 px under it.  Measured effect there:
#: pairs below the floor fall from 169 at 1.0 to 96, for 46 cells; 1.4 takes
#: them to 44 but leaves 1.5 px of margin, too thin to trust elsewhere.
#: ``clean`` warns when two decodes ever fall inside the radius.
DEFAULT_SAME_ANIMAL_FRAC: float = 1.25

#: Fastest believable movement, in tag sides per frame, for any position
#: that is not an AprilTag decode -- inside a fill, at the seam between two
#: fills, and across an interpolated bridge.
#:
#: On video 000000 decoded movement exceeded 1.0 side per frame in 22 of
#: 100 147 steps, 1.25 once, and 1.5 never; filled steps exceed 1.0 side
#: 1.6% of the time, because YOLO box centres jitter more than AprilTag
#: centres.  At 1.0 the bound cut 5 521 fills and the registry lost 17 792
#: cells against the classifier-off output; at 1.5 it cut 291 and gained
#: 5 527.  It still stops a chain stepping onto a neighbour more than 1.5
#: sides away, and every teleport: steps over 100 px went from 31 to 0.
DEFAULT_MAX_SPEED_FRAC: float = 1.5

#: Rounds of classify -> cut -> place -> re-chain the registry runs before
#: giving up on settling.  Each round re-chains only into holes the previous
#: one opened; on video 000000 the rounds placed 22 328, 89, 7, then 0
#: tracklets.  The cap exists so an oscillation ends.
DEFAULT_CLF_MAX_ROUNDS: int = 4

#: Legible reads a classifier-seeded tracklet needs for a verdict; 0 turns
#: seeding off.  A seed is a free box reading as a tag missing at that frame,
#: grown into a chain after the decode-seeded rounds.  The bar can sit below
#: ``DEFAULT_CLF_VERIFY_MIN_SUPPORT`` because the seed's own read is
#: evidence; the value is being measured.
DEFAULT_CLF_SEED_MIN_READS: int = 0

#: Admit an id below the decode floor on the classifier's evidence (step 1).
#: Chains only start from decodes, and the floor drops ids decoded rarely --
#: on video 000000 tags 82 (72 decodes) and 227 (17) are real animals the
#: classifier reads 8 163 and 6 071 times, and 182 (1 decode) 79 times, while
#: every misdecoded id has 0-9 reads.  Off by default.
DEFAULT_CLF_ADMIT_IDS: bool = False
#: Legible reads an id needs, as a share of the recording's frames (36 on
#: 18 000 frames).  At least one AprilTag decode is required as well.
DEFAULT_CLF_ADMIT_READ_FRAC: float = 0.002
#: Most read frames that may hold two reads of the id: one animal cannot be
#: in two places, and tracked tags measure at most 0.2%.
DEFAULT_CLF_ADMIT_MAX_DOUBLE_FRAC: float = 0.02
#: Most consecutive-read steps that may beat the speed bound (tracked tags
#: and the admitted three all measure 0).
DEFAULT_CLF_ADMIT_MAX_SPEED_VIOL_FRAC: float = 0.01

#: ``--clf-long-gaps``: the classifier's long-gap stage -- seeding, admission
#: and the unreadable-tag search together.  Off by default.
DEFAULT_CLF_LONG_GAPS: bool = False
#: The seeding bar ``--clf-long-gaps`` uses unless ``--clf-seed-min-reads``
#: says otherwise.  On video 000000 a bar of 3 recovered 61 536 cells with no
#: same-animal pair, speed violation or teleport.
CLF_LONG_GAPS_SEED_MIN_READS: int = 3

# Unreadable-tag search (the last stretch of the long-gap stage): a tag YOLO
# and the classifier see as a tag whose code never reads -- on video 000000
# tag 126, its code partly covered.  Its boxes have a tag's presence logit but
# bit logits near zero, so it is found by that signature and written under a
# placeholder id.

#: Run the search (``--clf-long-gaps`` turns it on).
DEFAULT_CLF_FIND_UNREADABLE: bool = False
#: Presence logit a box needs to start or carry a tracklet.  The covered tag
#: measures a median of 19.5; tracked tags 27; empty boxes 10.
UNREADABLE_SEED_PRESENCE: float = 15.0
#: Lower presence floor when extending a track's ends frame by frame: a tag
#: at rest is seen at an angle and dips to 11-13.
UNREADABLE_EXTEND_PRESENCE: float = 5.0
#: Largest mean |bit logit| a tracklet may have and still be "silent".  The
#: covered tag measures 0.34; a legible tag 9-12; unread boxes of tracked
#: tags 3-4.
UNREADABLE_MAX_MEAN_ABS_BIT: float = 1.0
#: Fewest boxes a tracklet needs to count.
UNREADABLE_MIN_TRACKLET_BOXES: int = 10
#: A tracklet that stays within this many tag sides of its median ...
UNREADABLE_STATIC_SIDES: float = 0.5
#: ... is a fixed object, not a resting ant, when its spot also holds boxes on
#: at least this share of the video's other frames.
UNREADABLE_FIXED_SPOT_FRAC: float = 0.02
#: Frames without a box that end one visit to a spot.  The stay a tracklet
#: belongs to is not counted against it, so an ant resting at a spot across
#: several tracklets is not taken for a fixed object.
UNREADABLE_VISIT_GAP: int = 100
#: Longest gap, in frames, linked between two pieces of a track.  A resting
#: ant often drops out of YOLO for over a second (video 0: 67 frames at
#: (600, 3560) f5967-6018); 60 cut the track there and at its end.
UNREADABLE_MAX_LINK_GAP: int = 120
#: How far, in frames, a tracked tag's last (or next) position counts when
#: asking whether that tag in a gap could be a tracklet.  Kept at 60: wider,
#: it refuses true tracklets in a busy colony (video 0 lost f6015-7400).
UNREADABLE_AMBIGUITY_GAP: int = 60
#: A tracklet is linked across a long gap when its pooled bits are at most
#: this many bits from the codeword nearest the track's own pooled bits
#: (video 000000: her pieces 0-4 off; 4, 6 and 8 give the same track).
UNREADABLE_SIGNATURE_MAX_BITS: int = 4
#: Longest gap, in frames, a signature link crosses (video 000000: up to
#: 510 frames between her pieces before f4402).
UNREADABLE_SIGNATURE_MAX_GAP: int = 1000
#: Percentile of decoded tags' displacement over a gap that bounds how far a
#: track may move across it ("reach"), measured per video.
UNREADABLE_REACH_PERCENTILE: float = 99.0
#: Extension walk radius, in tag sides (a resting ant barely moves).
UNREADABLE_EXTEND_SIDES: float = 1.0
#: Shortest track kept, as a share of the video's frames.
UNREADABLE_MIN_COVER_FRAC: float = 0.02

# ---------------------------------------------------------------------------
# Tag corner storage
# ---------------------------------------------------------------------------

#: Legacy single-column name holding a (4, 2) array per cell.  Pickles written
#: before the flat-column format used this; :func:`yoto.io.load_corners` still
#: reads it, but nothing writes it any more.  See :data:`CORNER_COLS`.
COL_CORNERS: str = "corners"

#: Flat corner coordinate columns, in ``lb-rb-rt-lt`` order — the same corner
#: ordering the AprilTag library returns.  Eight float32 columns replace the
#: former object-dtype ``corners`` column: an object column boxes one small
#: ndarray per detection, which costs roughly 2.6x the bytes of the
#: coordinates themselves and dominates pickle read/write time.
CORNER_COLS: tuple[str, ...] = (
    "c0x",
    "c0y",
    "c1x",
    "c1y",
    "c2x",
    "c2y",
    "c3x",
    "c3y",
)

#: dtype for stored corner coordinates.  float32 resolves a 4512 px coordinate
#: to ~0.00024 px — far finer than AprilTag's sub-pixel accuracy — at half the
#: size of float64.  float16 would only manage ~2 px and is unusable.
CORNER_DTYPE: str = "float32"

# ---------------------------------------------------------------------------
# Pickle storage format
# ---------------------------------------------------------------------------

#: Compression passed to ``DataFrame.to_pickle`` for pipeline outputs.  pandas
#: infers the same codec back from the file extension on read, so a compressed
#: pickle stays readable with a plain ``pd.read_pickle(path)``.
PICKLE_COMPRESSION: str = "zstd"

#: Extension for newly written pickles.  Readers accept both this and a plain
#: ``.pkl`` so pickles written before compression keep loading unchanged.
PICKLE_EXT: str = ".pkl.zst"

#: Every pickle extension readers must recognise, longest first so that
#: suffix-stripping matches ``.pkl.zst`` before ``.pkl``.
PICKLE_EXTS: tuple[str, ...] = (".pkl.zst", ".pkl")

# ---------------------------------------------------------------------------
# Assignment type codes (stored in the ``ass_type`` column)
# ---------------------------------------------------------------------------

#: No data available for this tag on this frame.
ASS_TYPE_NONE: int = 0

#: Original detection from the AprilTag detector.
ASS_TYPE_ORIGINAL: int = 1

#: Value filled by short-range linear interpolation.
ASS_TYPE_INTERPOLATED: int = 2

#: Value inferred from an undecoded YOLO box in the same frame.
ASS_TYPE_YOLO_INFERRED: int = 3


# ---------------------------------------------------------------------------
# Local web servers
# ---------------------------------------------------------------------------

#: Default port of each yoto tool that serves a page, all different so two
#: can run at once.  8000 is left to ``mkdocs serve`` (``make docs``); the
#: live view takes 8720 (set on the branch that carries it).
YOLO_DATASET_PORT: int = 8710


# ---------------------------------------------------------------------------
# Tag classifier training (``yoto train train-classifier``)
# ---------------------------------------------------------------------------

#: Share of the testset's videos whose donors are held out for validation
#: (the last ones in sorted order, at least one).  0.2 holds out 4 of 21 --
#: exactly the split the shipped ``tag_classifier_v11c_box.pt`` was built on.
CLF_VAL_VIDEO_FRAC: float = 0.2
#: With a single video, donors are held out by blocks of this many frames
#: instead, so neighbouring frames of one tag never sit on both sides.
CLF_VAL_FRAME_BLOCK: int = 1000
#: Synthetic training pool size and validation pool size (shipped values).
CLF_TRAIN_POOL_SIZE: int = 900_000
CLF_TRAIN_VAL_POOL_SIZE: int = 25_000
#: Share of pool samples carrying no tag (labelled ``max_tag_id + 1``).
CLF_TRAIN_NEGATIVE_FRAC: float = 0.08
#: Pool random seeds: the train pool and the validation pool.
CLF_TRAIN_POOL_SEED: int = 1
CLF_TRAIN_VAL_POOL_SEED: int = 2
#: Training defaults -- the shipped run.  40 epochs is the budget the
#: shipped model was measured at; 12 epochs left +/-15% run-to-run noise.
CLF_TRAIN_ARCH: str = "stn-bitcnn"
CLF_TRAIN_EPOCHS: int = 40
CLF_TRAIN_SEEDS: tuple[int, ...] = (101,)
CLF_TRAIN_BATCH: int = 256
CLF_TRAIN_LR: float = 3e-4
#: Calibration: the precision the shipped threshold is set at, the sweep
#: (start, stop, step), the radius matching a box to a clean cell, the
#: fewest scored boxes a sweep point needs, and the reads an id needs to
#: count as "read" in the spurious-id report (as in the shipped scoring).
CLF_CALIB_PRECISION: float = 0.99
CLF_CALIB_SWEEP: tuple[float, float, float] = (0.50, 0.97, 0.0025)
CLF_CALIB_MATCH_PX: float = 10.0
CLF_CALIB_MIN_REF: int = 1000
CLF_CALIB_SPURIOUS_READS: int = 200

# ---------------------------------------------------------------------------
# Clean modes (``yoto clean --clean-mode``)
# ---------------------------------------------------------------------------
#: ``legacy`` is the v1.1.0 clean, frozen in :mod:`yoto.cleaning_legacy`;
#: ``prototype`` is :mod:`yoto.cleaning` (classic chain matcher, tracklet
#: registry with --clf-verify); ``default`` is :mod:`yoto.cleaning_default`.
CLEAN_MODES: tuple[str, ...] = ("legacy", "prototype", "default")
DEFAULT_CLEAN_MODE: str = "default"

# --- default clean: reads ---------------------------------------------------
#: Speed bound for the read check and the final check, in tag sides per
#: frame, plus a slack in tag sides.  Decoded tags move at most ~1.6 sides
#: per frame (p99.99, raid and tk videos); 2 leaves room for YOLO jitter.
READ_SPEED_SIDES: float = 2.0
READ_SPEED_SLACK_SIDES: float = 1.0
#: A run of at most this many reads that breaks the speed bound against a
#: longer neighbouring run is a misread and is deleted.
MISREAD_MAX_READS: int = 3
#: The ant's own speed: a step (or gap) is also plausible when it is no
#: faster than OWN_SPEED_MARGIN x the tag's own speed around it -- the median
#: speed of its OWN_SPEED_STEPS nearest steps before it, or after it (the
#: larger), counting only steps at most OWN_SPEED_WINDOW frames long and
#: within that many frames, and only with at least OWN_SPEED_MIN_STEPS of
#: them.  A sprinting ant is fast on both sides of a gap; a teleport is not.
OWN_SPEED_STEPS: int = 5
OWN_SPEED_MIN_STEPS: int = 3
OWN_SPEED_WINDOW: int = 15
OWN_SPEED_MARGIN: float = 1.5

# --- default clean: motion fill (step 6) ------------------------------------
#: Each tag is tracked with position + velocity (an alpha-beta filter):
#: the prediction is last position + velocity * frames unseen.
#: Velocity kept per unseen frame (0.8 = slows by 20% a frame).
MOTION_DAMP: float = 0.8
#: Fastest predicted velocity, in tag sides per frame.
MOTION_VMAX_SIDES: float = 3.0
#: Weight of the newest step when the velocity is updated.
MOTION_BETA: float = 0.5
#: Trust in a velocity that has not yet predicted the tag's moves; grows to
#: 1 over ``MOTION_MATURITY`` sightings in a row that it predicted, so one
#: noisy step cannot throw the guess.  A decode does not reset it.
MOTION_TRUST_START: float = 0.1
#: A sighting is predicted by the velocity when it lands within this
#: fraction of the move from the last position: a running ant's moves are,
#: an ant wobbling on the spot's are not (its trust stays low).
MOTION_CONSISTENT_FRAC: float = 0.5
#: Sightings over which trust grows; also the window, in frames, in which a
#: track counts as established (it picks its box before the others).
MOTION_MATURITY: int = 15
#: Search radius, in tag sides, before it grows (= the classic x2 circle).
MOTION_GATE_SIDES: float = 2.0
#: Growth of the search radius with frames unseen (x up to 1 + 2 * 0.5) and
#: with recent speed in tag sides per frame (x up to 1 + 2 * 0.35).
MOTION_GATE_UNSEEN: float = 0.5
MOTION_GATE_SPEED: float = 0.35
#: Smoothing of the recent step length used by the speed term.
MOTION_STEP_EMA: float = 0.25
#: A track ends after this many frames with no box.
MOTION_MAX_MISSES: int = 15
#: A prediction may not take a box within this many tag sides of another
#: live track's current position (protects still ants).
MOTION_PROTECT_SIDES: float = 0.5
#: Body-direction shaping of the search: distances along the body are
#: divided by FORWARD ahead and BACKWARD behind, across it by LATERAL.
HEADING_GATE_FORWARD: float = 1.5
HEADING_GATE_BACKWARD: float = 0.8
HEADING_GATE_LATERAL: float = 0.6

# --- default clean: body heading ---------------------------------------------
#: Walking direction is measured between reads HALF frames before and after.
HEADING_HALF_WINDOW: int = 3
#: ... over at least this many tag sides travelled, to count as walking.
HEADING_MIN_MOVE_SIDES: float = 1.0
#: Fewest walking samples for an ant's glue offset; fewer -> no heading.
HEADING_MIN_SAMPLES: int = 30
#: Heading source codes in the ``heading_src`` column.
HEADING_SRC_NONE: int = 0
HEADING_SRC_READ: int = 1
HEADING_SRC_INTERPOLATED: int = 2
COL_HEADING: str = "heading"
COL_HEADING_SRC: str = "heading_src"

# --- default clean: classifier (only with the _clf_logits.npz sidecar) -------
#: A confident classifier read becomes a fill starting point (an anchor)
#: when another read or anchor of the tag lies within this many frames at a
#: reachable distance ...
ANCHOR_SUPPORT_FRAMES: int = 5
#: ... and no other YOLO box sits within this many tag sides of it (a
#: double box on one ant gives no reliable position).
ANCHOR_ALONE_SIDES: float = 1.0
#: A filled stretch holding at least this many anchors survives the final
#: speed check like a stretch holding a decode.
ANCHOR_PROTECT_READS: int = 10
#: ... unless it continues another tag's ant: that tag sits on the stretch's
#: first (or last) spot just before (after) it, and is placed in fewer than
#: this share of the stretch's frames at that end.  A tag that stays in view
#: alongside the stretch is a second ant meeting it, not the same ant read
#: as two tags.
HANDOVER_MAX_PRESENT: float = 0.5
#: Confidence used when the classifier checkpoint (and its calibrated
#: threshold_99) cannot be found -- the shipped model's value.
DEFAULT_CLF_CONFIDENT: float = 0.6646
#: Rounds of the final speed check per tag (each removes stretches, or else
#: trims the single cheapest fill run around an impossible step).
FINAL_CHECK_ROUNDS: int = 200
#: Reach over long gaps (default clean): the burst bound (READ_SPEED_SIDES
#: per frame) is capped by REACH_MARGIN x the REACH_QUANTILE of how far the
#: video's own ants move, decode to decode, in the same number of frames
#: (measured at REACH_LAGS; at least REACH_MIN_PAIRS pairs per lag, or the
#: burst bound alone is used).  An ant does not keep its top speed for 100
#: frames, so a long gap no longer makes any distance look reachable.
REACH_LAGS: tuple[int, ...] = (1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500)
REACH_QUANTILE: float = 0.999
REACH_MARGIN: float = 1.5
REACH_MIN_PAIRS: int = 1000
#: Look-alike spots (default clean): a fixed spot -- a grid cell of this many
#: tag sides -- where YOLO finds a box in at least SPOT_MIN_FRAME_FRAC of the
#: frames, and where nothing is ever decoded (cell or its 8 neighbours), is
#: debris or a printed look-alike, not an ant: its boxes are neither anchors,
#: fill candidates nor unreadable-tag candidates.
SPOT_CELL_SIDES: float = 0.5
SPOT_MIN_FRAME_FRAC: float = 0.25
#: Step 9 of the default clean closes whole gaps of at most this many frames
#: (legacy and prototype keep DEFAULT_INTERPOLATION_LIMIT).  The motion fill
#: already bridges moving ants; what is left is mostly ants at rest.
DEFAULT_MODE_INTERPOLATION_LIMIT: int = 10
#: ... unless crossing the gap needs more than this many tag sides per frame,
INTERP_SPEED_SIDES: float = 2.0
#: ... or the line passes within this many tag sides of another tag (two
#: tags on one spot is one ant carrying two ids).
SAME_SPOT_SIDES: float = 0.5

# ---------------------------------------------------------------------------
# yoto live: zone alert (Slack)
# ---------------------------------------------------------------------------
#: Seconds of counted presence in the zone before the alert fires (x).
LIVE_ALERT_DWELL_S: float = 2.0
#: "manual" (a button re-arms) or "auto" (re-arm once the zone is empty).
LIVE_ALERT_REARM: str = "manual"
LIVE_ALERT_REARM_CHOICES: tuple[str, ...] = ("manual", "auto")
#: Seconds the zone must stay empty before an automatic re-arm (y).
LIVE_ALERT_REARM_EMPTY_S: float = 30.0
#: A YOLO fill counts toward the dwell only if unambiguous and its box is at
#: least this confident (0.55% disputed vs 1.9% without, tk_36h11_04_test).
LIVE_ALERT_FILL_MIN_CONF: float = 0.5
#: For automatic re-arm, a YOLO box at least this confident inside the zone
#: keeps it occupied: an ant can sit there unread (LAT3 raid: 48 s).
LIVE_ALERT_REARM_BOX_CONF: float = 0.3
#: Longest frame interval counted toward the dwell, so a stalled feed cannot
#: add one lump of time.
LIVE_ALERT_MAX_STEP_S: float = 0.5
#: Bot User OAuth Token (xoxb-), scope chat:write.  A secret.
LIVE_ALERT_TOKEN_FILE: str = "~/.config/yoto/slack.txt"
#: Seconds a closing session waits for unsent messages.
LIVE_ALERT_DRAIN_S: float = 3.0
#: Consecutive failures after which the alert sink switches itself off.
LIVE_ALERT_MAX_ERRORS: int = 50
#: Slack allows about one message per second per channel.
LIVE_ALERT_SLACK_MIN_INTERVAL_S: float = 1.0
#: A message still unsent after this many seconds of retrying is dropped.
LIVE_ALERT_SLACK_GIVE_UP_S: float = 300.0
#: Recent alert events kept for the page.
LIVE_ALERT_EVENTS_KEPT: int = 20
#: Zone outline on the live stream: BGR yellow, thickness in stream pixels.
LIVE_ALERT_ZONE_COLOR: tuple[int, int, int] = (0, 215, 255)
LIVE_ALERT_ZONE_THICKNESS: int = 2
#: The tracking area's outline on the live view (BGR grey).
LIVE_TRACK_AREA_COLOR: tuple[int, int, int] = (160, 160, 160)
#: Line width of the alert zone the mouse is on in the page's zone list.
LIVE_ALERT_ZONE_HIGHLIGHT_THICKNESS: int = 5
#: A frame timestamp above this (2001-09-09) is an epoch time, not seconds
#: since the start of a video (replayed Motif recordings carry epoch times).
LIVE_ALERT_EPOCH_LIKE_S: float = 1e9
#: Largest id range one watch-list entry may span (``0-9999``): a typo like
#: ``1-1000000000`` must be refused, not expanded.
LIVE_ALERT_MAX_ID_RANGE: int = 10000

#: Version written into a live parameter file (``yoto live --params-file``,
#: Save in the Parameters panel).  A newer file is refused, not misread.
LIVE_PARAMS_FILE_VERSION: int = 1
#: Fewest points clicked around an ellipse zone's edge: an upright ellipse
#: has four unknowns (centre and two radii), so four fixes it exactly.
LIVE_ALERT_ELLIPSE_MIN_POINTS: int = 4
#: Slack channel the zone alert posts to unless another is set on the page,
#: with ``--alert-channel`` or in a zone file.
LIVE_ALERT_CHANNEL: str = "#yoto-alerts"

#: Live status lines kept on the terminal, redrawn in place (``yoto live
#: --status-lines``).  0 prints every line.
LIVE_STATUS_TAIL_LINES: int = 5

# --- yoto live: tag classifier and position estimate -----------------------
#: Classifier cut-off when a checkpoint carries no calibrated ``threshold_99``
#: (the shipped tag36ARTag model's value).
LIVE_CLF_MIN_CONF: float = 0.6646
#: Decoded boxes the agreement meter averages over.
LIVE_CLF_AGREE_WINDOW: int = 2000
#: Seconds between two refits of the per-tag glue offset (body heading).
LIVE_HEADING_REFIT_S: float = 30.0
#: Decodes kept per tag for that refit.
LIVE_HEADING_HISTORY: int = 3000
#: Seconds between two admission checks (needs a number of tags).
LIVE_CLF_ADMIT_EVERY_S: float = 30.0
#: Seconds of classifier reads kept to score an id for admission.
LIVE_CLF_ADMIT_WINDOW_S: float = 1800.0
#: Fewest legible reads that may admit an id AprilTag has not decoded.
LIVE_CLF_ADMIT_MIN_READS: int = 40
#: A colony tag unseen this long is listed as missing on the page.
LIVE_TAG_MISSING_S: float = 60.0
#: Live view: marker colour (BGR) of a position read by the tag classifier.
VIEW_COLOR_CLASSIFIED: tuple[int, int, int] = (255, 0, 255)
#: AprilTag decodes a tag needs before it counts as a colony member in live
#: (classifier reads, tags seen).  A one-off misdecode stays out: on LAT3
#: video 000003 the 8 misdecoded ids had 1-2 decodes, real tags thousands.
LIVE_COLONY_MIN_DECODES: int = 10
