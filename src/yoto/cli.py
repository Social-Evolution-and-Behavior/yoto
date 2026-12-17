"""Command-line interface for the YOTO package.

Provides three sub-commands:

* ``yoto detect``  — run the YOLO + AprilTag detection pipeline
* ``yoto clean``   — clean and interpolate raw tracking data
* ``yoto render``  — produce a video overlay from cleaned data

Each sub-command mirrors the corresponding public API function.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
from typing import TYPE_CHECKING, Any, Callable

import pandas as pd

from yoto.constants import (
    CLF_CALIB_PRECISION,
    CLF_TRAIN_ARCH,
    CLF_TRAIN_BATCH,
    CLF_TRAIN_EPOCHS,
    CLF_TRAIN_LR,
    CLF_TRAIN_NEGATIVE_FRAC,
    CLF_TRAIN_POOL_SIZE,
    CLF_TRAIN_SEEDS,
    DEFAULT_ANT_SIZE_MM,
    DEFAULT_CROP_BRIDGE_FRACTION,
    DEFAULT_INTERPOLATION_LIMIT,
    DEFAULT_MIN_SEGMENT_FRAMES,
    DEFAULT_MODE_INTERPOLATION_LIMIT,
    DEFAULT_WEIGHTS,
    IMAGE_EXTENSIONS,
    INTERP_SPEED_SIDES,
    YOLO_DATASET_PORT,
    DEFAULT_CLF_MAX_ROUNDS,
    CLF_LONG_GAPS_SEED_MIN_READS,
    DEFAULT_CLF_ADMIT_IDS,
    DEFAULT_CLF_FIND_UNREADABLE,
    DEFAULT_CLF_LONG_GAPS,
    DEFAULT_CLF_SEED_MIN_READS,
    DEFAULT_CLF_MIN_MARGIN,
    DEFAULT_CLF_VERIFY,
    DEFAULT_CLF_VERIFY_MAX_HAMMING,
    DEFAULT_CLF_VERIFY_MIN_RUN,
    DEFAULT_CLF_VERIFY_MIN_SUPPORT,
    DEFAULT_CLF_VERIFY_WINDOW,
    MIN_DETECTION_FRAC,
    PICKLE_EXT,
    TESTSET_SUBDIR,
    TRACKING_DIR,
    TRACKING_SUBDIRS,
    TRAINING_SUBDIR,
    VIDEO_EXTENSIONS,
)
from yoto.io import find_pickle, is_pickle, strip_pickle_ext

if TYPE_CHECKING:  # heavy/optional modules stay out of CLI startup
    from yoto.live.detector import DetectorHolder
    from yoto.live.params import LiveParams
    from yoto.live.track import TrackConfig


def _tracking_layout(recording_dir: str) -> dict[str, str]:
    """Return the standard ``tracking/`` sub-paths for a recording folder.

    Paths are not created — that happens at write time.
    """
    base = os.path.join(os.path.abspath(recording_dir), TRACKING_DIR)
    return {k: os.path.join(base, v) for k, v in TRACKING_SUBDIRS.items()}


def _recording_dir_for_video(video_path: str) -> str:
    """Recording dir for a video = its parent directory."""
    return os.path.dirname(os.path.abspath(video_path))


def _recording_dir_for_pickle(pkl_path: str) -> str:
    """Recording dir for a pickle.

    If the pickle is inside ``tracking/raw_data/`` or ``tracking/clean_data/``
    the recording dir is two levels up.  Otherwise it is the pickle's parent.
    """
    abs_pkl = os.path.abspath(pkl_path)
    parent = os.path.dirname(abs_pkl)
    grandparent = os.path.dirname(parent)
    if (
        os.path.basename(parent) in TRACKING_SUBDIRS.values()
        and os.path.basename(grandparent) == TRACKING_DIR
    ):
        return os.path.dirname(grandparent)
    return parent


def _normalize_dataname(name: str) -> str:
    """Ensure the dataname suffix begins with an underscore so it is
    visually separated from the video stem in output filenames."""
    if not name:
        return name
    return name if name.startswith("_") else "_" + name


def _parse_index_spec(spec: str, n: int) -> list[int]:
    """Parse a ``--video-nb`` spec into a sorted list of unique indices.

    Accepts comma-separated 0-based indices and inclusive ranges, e.g.
    ``"3"``, ``"0,2,5"``, ``"0-9"``, ``"0-4,10,20-25"``.  Every index is
    validated against ``[0, n)``.  Raises :class:`ValueError` on malformed
    tokens or out-of-range indices.
    """
    indices: set[int] = set()
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, _, hi_s = token.partition("-")
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                raise ValueError(f"--video-nb: invalid range {token!r}")
            if lo > hi:
                raise ValueError(f"--video-nb: reversed range {token!r} (lo > hi)")
            indices.update(range(lo, hi + 1))
        else:
            try:
                indices.add(int(token))
            except ValueError:
                raise ValueError(f"--video-nb: invalid index {token!r}")
    if not indices:
        raise ValueError("--video-nb: no indices given")
    lo, hi = min(indices), max(indices)
    if lo < 0 or hi >= n:
        raise ValueError(
            f"--video-nb index out of range: got {lo}..{hi}, valid "
            f"indices 0..{n - 1} ({n} item(s) found)"
        )
    return sorted(indices)


def _apply_video_nb(video_paths: list[str], spec: str | None) -> list[str]:
    """Filter *video_paths* by a ``--video-nb`` spec (or return all).

    Prints the selection and exits with a clear message on a bad spec.
    """
    if spec is None:
        return video_paths
    try:
        indices = _parse_index_spec(spec, len(video_paths))
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    selected = [video_paths[i] for i in indices]
    if len(selected) == 1:
        print(f"Selected video [{indices[0]}]: {selected[0]}")
    else:
        print(
            f"Selected {len(selected)} video(s) by --video-nb {spec!r}: "
            f"indices {indices}"
        )
    return selected


def _str_to_bool(s: str) -> bool:
    """argparse type converter — accepts ``True/False`` (any case),
    plus ``1/0``, ``yes/no``, ``on/off``.  Raises a friendly error
    otherwise.  Used for ``--flag True|False`` style toggles so the
    CLI presents all booleans uniformly."""
    if s.lower() in ("true", "1", "yes", "on"):
        return True
    if s.lower() in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected (True/False), got {s!r}")


#: Named colors in BGR (OpenCV native) for the render highlight flag.
_NAMED_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "cyan": (255, 255, 0),
    "magenta": (255, 0, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}


def _parse_id_list(
    tokens: list[str] | None, flag_name: str = "--highlight-ids"
) -> list[int]:
    """Parse a space- or comma-separated list of tag IDs.

    argparse hands us ``nargs="+"`` tokens; each token may itself be a
    comma-separated group (``"42,87"``) or an inclusive range
    (``"0-47"``).  Flatten, split, strip, and convert to ``int``.  Empty
    input returns ``[]``.  ``flag_name`` is used only in error messages so
    the right flag gets the blame.
    """
    if not tokens:
        return []
    ids: list[int] = []
    for token in tokens:
        for part in token.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                if "-" in part[1:]:
                    lo_s, hi_s = part.rsplit("-", 1)
                    lo, hi = int(lo_s), int(hi_s)
                    if hi < lo:
                        raise argparse.ArgumentTypeError(
                            f"{flag_name}: range {part!r} runs backwards"
                        )
                    ids.extend(range(lo, hi + 1))
                else:
                    ids.append(int(part))
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    f"{flag_name}: expected integer IDs or A-B ranges, " f"got {part!r}"
                ) from exc
    return ids


def _parse_color_bgr(s: str) -> tuple[int, int, int]:
    """Parse a color spec into a BGR triple.

    Accepts a name from :data:`_NAMED_COLORS_BGR` (case-insensitive) or
    a comma-separated ``R,G,B`` triple in 0-255.  The R,G,B form is
    user-facing (matches what people read off color pickers); the
    returned tuple is BGR because OpenCV draws in BGR.
    """
    key = s.strip().lower()
    if key in _NAMED_COLORS_BGR:
        return _NAMED_COLORS_BGR[key]
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"--highlight-color: expected a named color or 'R,G,B', got {s!r}"
        )
    try:
        r, g, b = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--highlight-color: R,G,B values must be integers, got {s!r}"
        ) from exc
    for v in (r, g, b):
        if not 0 <= v <= 255:
            raise argparse.ArgumentTypeError(
                f"--highlight-color: each channel must be 0-255, got {s!r}"
            )
    return (b, g, r)


def _resolve_video_paths(path: str) -> list[str]:
    """Resolve *path* to a list of video file paths.

    Handles three cases:

    1. *path* is a video file → ``[path]``
    2. *path* is a directory that directly contains video files → sorted list
    3. *path* is a directory whose immediate children are sub-directories,
       each containing video files → sorted list across all sub-dirs
    """
    if os.path.isfile(path):
        return [path]

    if not os.path.isdir(path):
        return [path]  # let downstream raise a clear error

    # Look for video files directly inside the directory.  Hidden files
    # (leading '.') are skipped — this filters out macOS AppleDouble
    # stubs like ``._000002.mp4`` that crash the NVDEC decoder.
    direct_videos = sorted(
        os.path.join(path, f)
        for f in os.listdir(path)
        if not f.startswith(".")
        and os.path.isfile(os.path.join(path, f))
        and os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS
    )
    if direct_videos:
        return direct_videos

    # Otherwise look one level deeper (sub-directories of recordings)
    videos: list[str] = []
    for entry in sorted(os.listdir(path)):
        if entry.startswith("."):
            continue
        subdir = os.path.join(path, entry)
        if not os.path.isdir(subdir):
            continue
        videos.extend(
            sorted(
                os.path.join(subdir, f)
                for f in os.listdir(subdir)
                if not f.startswith(".")
                and os.path.isfile(os.path.join(subdir, f))
                and os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS
            )
        )
    return videos


def _resolve_pickle_paths(path: str, data_suffix: str = "") -> list[str]:
    """Resolve *path* to a list of raw-detection pickle files.

    For a directory, prefers ``{path}/tracking/raw_data/`` when it exists;
    otherwise looks at pickles in the directory itself; otherwise descends
    one level into sub-folders (each treated as its own recording dir).
    Files ending ``_clean.pkl`` are always excluded.
    """

    def _is_raw(f: str) -> bool:
        # Exclude sidecars: <stem>_quads and <stem>_yolo pickles are
        # produced by `yoto detect` and are not cleanable input.
        # When data_suffix is set, also drop pickles from other detect
        # runs in the same dir (e.g. `_8nNewSet_IR` alongside `_yoto_0.10.x`).
        if f.startswith(".") or not is_pickle(f):
            return False
        stem = strip_pickle_ext(f)
        if stem.endswith(("_clean", "_quads", "_yolo")):
            return False
        if data_suffix and not stem.endswith(data_suffix):
            return False
        return True

    def _pickles_in(d: str) -> list[str]:
        return sorted(
            os.path.join(d, f)
            for f in os.listdir(d)
            if os.path.isfile(os.path.join(d, f)) and _is_raw(f)
        )

    def _find_in_recording(d: str) -> list[str]:
        tracking_raw = _tracking_layout(d)["raw_data"]
        if os.path.isdir(tracking_raw):
            return _pickles_in(tracking_raw)
        return _pickles_in(d)

    if os.path.isfile(path):
        # If a video file was passed, find its raw-detection pickle.
        if os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS:
            pkl = _find_pickle_for_video(path, data_suffix, raw_only=True)
            if pkl is None:
                return [path]  # let downstream raise a clear error
            return [pkl]
        return [path]
    if not os.path.isdir(path):
        return [path]  # let downstream raise a clear error

    direct = _find_in_recording(path)
    if direct:
        return direct

    pkls: list[str] = []
    for entry in sorted(os.listdir(path)):
        subdir = os.path.join(path, entry)
        if not os.path.isdir(subdir):
            continue
        pkls.extend(_find_in_recording(subdir))
    return pkls


def _crop_out_dir(video_path: str, data_suffix: str) -> str:
    """Where ``render --crops`` writes one video's clips and index."""
    return os.path.join(
        _tracking_layout(_recording_dir_for_video(video_path))["crop_video"],
        data_suffix.lstrip("_") or "default",
    )


def _find_pickle_for_video(
    video_path: str,
    data_suffix: str,
    raw_only: bool = False,
) -> str | None:
    """Locate the tracking pickle for *video_path*.

    Default preference order:

    1. ``<recording>/tracking/clean_data/<stem><data_suffix>_clean``
    2. ``<recording>/tracking/raw_data/<stem><data_suffix>``
    3. legacy path next to the video: ``<recording>/<stem><data_suffix>``

    Each candidate is tried with every extension in
    :data:`~yoto.constants.PICKLE_EXTS`, compressed first, so recordings
    processed before compression keep resolving.

    When *raw_only* is True the clean_data candidate is skipped so the
    caller gets the un-interpolated raw detections.

    Returns the first existing path, or ``None`` if none are found.
    """
    recording = _recording_dir_for_video(video_path)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    layout = _tracking_layout(recording)
    candidates = [
        os.path.join(layout["raw_data"], f"{stem}{data_suffix}"),
        os.path.join(recording, f"{stem}{data_suffix}"),
    ]
    if not raw_only:
        candidates.insert(
            0,
            os.path.join(layout["clean_data"], f"{stem}{data_suffix}_clean"),
        )
    for c in candidates:
        found = find_pickle(c)
        if found is not None:
            return found
    return None


def _configure_logging(debug: bool = False) -> None:
    """Set up root logger for CLI usage.

    Parameters
    ----------
    debug : bool
        When True, set level to DEBUG; otherwise INFO.
    """
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Sub-command: detect
# ---------------------------------------------------------------------------


def _add_detection_args(p: argparse.ArgumentParser) -> None:
    """Register the detection knobs shared by ``detect`` and ``live``.

    Only genuinely shared flags belong here.  Video-file-only flags
    (``--use-nvdec``, ``--parallel``, ``--video-nb``, ``--batch-size``,
    ``--save-quads``) stay on ``detect``, which is the only command that
    can honour them.
    """
    p.add_argument(
        "--yoloweights",
        default=DEFAULT_WEIGHTS,
        help=f"Path to YOLO weights (default: {DEFAULT_WEIGHTS})",
    )
    p.add_argument(
        "--dataname",
        default="_apriltagDetect14",
        help="Suffix for output data file",
    )
    p.add_argument(
        "--apriltag-preset",
        default=None,
        metavar="NAME_OR_PATH",
        help="AprilTag preset to apply on top of the pipeline defaults. "
        "Either a built-in preset name (e.g. 'ir') or a path to a JSON "
        "file (e.g. an Optuna best_params_*.json). Defaults stay untouched "
        "when omitted.",
    )
    from yoto.constants import (
        DEFAULT_CONF_THRESHOLD,
        DEFAULT_IOU_THRESHOLD,
        DEFAULT_MAX_TAG_ID_OTHER,
        DEFAULT_MAX_TAG_OFFSET_RATIO,
        DEFAULT_PAD_RATIO,
        DEFAULT_TAG_FAMILY,
        MAX_VALID_TAG_ID,
    )

    p.add_argument(
        "--tag-family",
        default=DEFAULT_TAG_FAMILY,
        metavar="NAME",
        help=f"AprilTag family passed to the decoder "
        f"(default: {DEFAULT_TAG_FAMILY}). Change this to decode a "
        "different tag family (e.g. 'tag25h9', 'tag36h11').",
    )
    p.add_argument(
        "--max-tag-id",
        type=int,
        default=None,
        metavar="N",
        help=f"Maximum tag ID to keep; decodes with higher IDs are "
        f"discarded as out-of-family misdecodes. Default depends on "
        f"--tag-family: {MAX_VALID_TAG_ID} for {DEFAULT_TAG_FAMILY!r} "
        f"(ARTag), {DEFAULT_MAX_TAG_ID_OTHER} for any other family.",
    )
    p.add_argument(
        "--silence-ids",
        nargs="+",
        default=None,
        metavar="ID",
        help="Tag IDs to drop unconditionally (in addition to the "
        "--max-tag-id cutoff). Use this for IDs known to be prone to "
        "misdecode in your setup. Space- or comma-separated, mixable: "
        "'--silence-ids 12 45', '--silence-ids 12,45,67', or "
        "'--silence-ids 12,45 67'.",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        metavar="FLOAT",
        help=f"YOLO confidence threshold (default: {DEFAULT_CONF_THRESHOLD})",
    )
    p.add_argument(
        "--pad-ratio",
        type=float,
        default=DEFAULT_PAD_RATIO,
        metavar="FLOAT",
        help=f"Per-axis padding ratio added around each YOLO box before "
        f"cropping for AprilTag decoding (default: {DEFAULT_PAD_RATIO}). "
        "Each side grows by ratio * box_dim, so padding scales with "
        "apparent tag size — the same value works across camera heights. "
        "Larger values give the decoder more context but slow it down and "
        "risk neighbouring tags landing in the same crop.",
    )
    p.add_argument(
        "--min-crop-px",
        type=int,
        default=0,
        metavar="PX",
        help="Discard YOLO boxes whose cropped region is smaller than "
        "this on either side (default: 0, derive it). A crop only a few "
        "pixels across cannot hold a readable tag, and hands the AprilTag "
        "decoder an image it crashes on, so a floor of 4 x --decimate is "
        "always applied; this only raises it. Set it to roughly your tag "
        "size in pixels to ignore spurious detections as well.",
    )
    p.add_argument(
        "--max-tag-offset-ratio",
        type=float,
        default=DEFAULT_MAX_TAG_OFFSET_RATIO,
        metavar="FLOAT",
        help=f"Drop AprilTag decodes whose center is farther from the source "
        f"YOLO box center than `ratio * min(box_w, box_h)` "
        f"(default: {DEFAULT_MAX_TAG_OFFSET_RATIO}). Catches misdecodes "
        "where AprilTag found a quad in the padding region rather than the "
        "actual tag. The dropped box stays in the undecoded pool for "
        "yoto clean to pick up via YOLO-fill.",
    )
    p.add_argument(
        "--tag-offset-filter",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Apply the box-center offset filter that drops AprilTag "
        "decodes farther than `--max-tag-offset-ratio * min(box_w, "
        "box_h)` from their source YOLO box center (default: True). "
        "Set to False to accept every decode regardless of distance — "
        "useful for diagnostics, equivalent to "
        "`--max-tag-offset-ratio inf`.",
    )
    p.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        metavar="FLOAT",
        help=f"YOLO NMS IoU threshold (default: {DEFAULT_IOU_THRESHOLD}). "
        "Lower = more aggressive duplicate suppression.",
    )
    p.add_argument(
        "--save-yolo",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Write the _yolo.pkl sidecar (default: True). Set False to skip "
        "the GPU→CPU confidence transfer and reduce disk I/O — safe when "
        "you will not use `yoto clean --yolo-fill True`.",
    )
    p.add_argument(
        "--no-yolo",
        action="store_true",
        help="Skip YOLO and run AprilTag on the full frame (simple/portable "
        "pipeline only; --use-nvdec is ignored when this flag is set)",
    )
    p.add_argument(
        "--no-enhance",
        action="store_true",
        help="Skip all image enhancement (sharpening, contrast, and any "
        "preset pre-stages) and run the AprilTag decoder on the raw "
        "grayscale crop/frame. Useful for diagnostics or already-clean "
        "input.",
    )
    p.add_argument(
        "--tag-classifier",
        default=None,
        metavar="MODEL.PT",
        help="Optional backup tag reader. Runs a trained CNN on the GPU over "
        "every YOLO box, in parallel with the AprilTag pass, and records its "
        "answer for each box in the _yolo sidecar plus a dense int8 logit "
        "sidecar. Nothing is thresholded or substituted here: the main pickle "
        "stays AprilTag-only and `clean` decides what to trust. Requires "
        "--use-nvdec True.",
    )
    p.add_argument(
        "--tag-classifier-tta",
        type=_str_to_bool,
        default=None,
        metavar="True|False",
        help="Average the classifier over four rotations of each crop. "
        "Defaults to whatever the checkpoint was evaluated with, because its "
        "confidence threshold is calibrated under that setting; pass True or "
        "False to override. Costs ~12%% of detect throughput.",
    )
    p.add_argument(
        "--allowed-ids",
        nargs="+",
        default=None,
        metavar="IDS",
        help="Comma-separated tag ids actually printed for this colony (or "
        "'A-B' ranges). Restricts the classifier's codebook, which removes by "
        "construction any answer naming a tag that cannot be present. "
        "Default: every id the family defines.",
    )
    p.add_argument(
        "--no-apriltag",
        type=_str_to_bool,
        default=False,
        metavar="True|False",
        help="TEMPORARY/diagnostic: skip the AprilTag decoder entirely and run "
        "YOLO (plus the classifier, if given) only. The main pickle comes out "
        "EMPTY, so this is for measuring and comparing the two readers, not "
        "for producing tracking data. Requires --use-nvdec True.",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug profiling output",
    )


def _add_detect_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``detect`` sub-command."""
    p = subparsers.add_parser(
        "detect",
        help="Run YOLO + AprilTag detection on a video",
    )
    p.add_argument(
        "video",
        help="Path to a video file, a directory of videos, "
        "or a directory of recording sub-folders",
    )
    p.add_argument(
        "output_dir",
        nargs="?",
        default=None,
        help="Output directory (default: same as video)",
    )
    _add_detection_args(p)
    p.add_argument(
        "--use-nvdec",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Use the NVDEC + GPU-resident preprocessing pipeline for "
        "maximum throughput (default: True; requires PyNvVideoCodec and "
        "an NVIDIA GPU with NVDEC support).  Set to False to fall back "
        "to the portable Ultralytics streaming pipeline, which works on "
        "any CUDA-capable machine but is ~30 percent slower.",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=None,
        metavar="N",
        help="Process N videos concurrently in separate worker processes "
        "(no default — must be set explicitly)",
    )
    p.add_argument(
        "--video-nb",
        type=str,
        default=None,
        metavar="SPEC",
        help="Process only the video(s) at these 0-based indices in the "
        "resolved list. Accepts a single index, a comma list, and/or "
        "inclusive ranges: e.g. '3', '0,2,5', '0-9', '0-4,10,20-25' "
        "(useful for re-running failed videos).",
    )
    from yoto.constants import DEFAULT_BATCH_SIZE

    p.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help=f"Frames per GPU batch for the fast pipeline "
        f"(default: {DEFAULT_BATCH_SIZE}). Larger batches amortise NVDEC "
        "fetch, NMS dispatch and Python overhead but cost more VRAM. "
        "Ignored when --use-nvdec False.",
    )
    p.add_argument(
        "--save-quads",
        type=_str_to_bool,
        default=False,
        metavar="BOOL",
        help="Write the _quads.pkl sidecar with raw AprilTag quads "
        "(default: False). Only needed for `yoto render --quads`.",
    )
    p.set_defaults(func=_run_detect)


def _add_track_args(
    p: argparse.ArgumentParser, *, defaults: "TrackConfig | None"
) -> None:
    """Register the track estimator's seven ``--track-*`` knobs.

    Shared verbatim between ``live`` (which runs the estimator) and
    ``replay`` (which scores it offline against a recording), so the two
    commands cannot drift apart flag-by-flag.

    *defaults* is ``None`` for ``replay``: an unset flag there is left as
    ``None`` so ``run_replay`` can resolve it against the recording's own
    provenance before falling back to :data:`TRACK_DEFAULTS`.  For
    ``live`` it is :data:`TRACK_DEFAULTS` itself — a live session has no
    recording to fall back to, so the flag's own argparse default is the
    only source.
    """
    from yoto.live.track import TRACK_DEFAULTS

    d = defaults or TRACK_DEFAULTS
    resolved = defaults is None
    note = (
        " Falls back to the value the recording was captured with, then "
        "to this default, when omitted."
        if resolved
        else ""
    )

    def _default(value: Any) -> Any:
        return None if resolved else value

    p.add_argument(
        "--track-horizon-s",
        type=float,
        default=_default(d.horizon_s),
        metavar="SEC",
        help=f"How long a tag may be extrapolated before it counts as "
        f"absent (default: {TRACK_DEFAULTS.horizon_s}).{note}",
    )
    # Removed with the old live fill: accepted so old command lines still
    # run, and ignored with a note (see _note_removed_track_flags).
    p.add_argument(
        "--track-window", type=int, default=None, metavar="N", help=argparse.SUPPRESS
    )
    p.add_argument(
        "--track-max-speed",
        type=float,
        default=_default(d.max_speed),
        metavar="PX",
        help=f"Maximum predicted speed in px/s "
        f"(default: {TRACK_DEFAULTS.max_speed}).{note}",
    )
    p.add_argument(
        "--track-fill",
        type=_str_to_bool,
        default=_default(d.fill),
        metavar="BOOL",
        help="Fill gaps from undecoded YOLO boxes before extrapolating "
        f"(default: {TRACK_DEFAULTS.fill}).{note}",
    )
    # Removed with the old live fill: accepted so old command lines still
    # run, and ignored with a note (see _note_removed_track_flags).
    p.add_argument(
        "--track-fill-multiplier",
        type=float,
        default=None,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    # Removed with the old live fill: accepted so old command lines still
    # run, and ignored with a note (see _note_removed_track_flags).
    p.add_argument(
        "--track-fill-max-chain",
        type=int,
        default=None,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    # Removed with the old live fill: accepted so old command lines still
    # run, and ignored with a note (see _note_removed_track_flags).
    p.add_argument(
        "--track-fill-max-drift",
        type=float,
        default=None,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--no-interpolation",
        type=_str_to_bool,
        default=_default(d.no_interpolation),
        metavar="BOOL",
        help="Report only positions decoded on the frame itself — no "
        "filling from YOLO boxes and no extrapolation (default: "
        f"{TRACK_DEFAULTS.no_interpolation}). One switch for the whole "
        f"estimate, rather than --track-fill False plus "
        f"--track-horizon-s 0.{note}",
    )


def _add_live_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``live`` sub-command."""
    from yoto.constants import LIVE_STATUS_TAIL_LINES

    p = subparsers.add_parser(
        "live",
        help="Run real-time YOLO + AprilTag tracking on a live camera",
    )
    p.add_argument(
        "source",
        nargs="?",
        default=None,
        help="Live source: 'motif://<host>/<camera-serial>', a recording "
        "directory to replay as though it were the camera, a webcam index "
        "like '0', or an rtsp:// URL / GStreamer pipeline. Omit it to open "
        "the browser picker.",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Where to write tracking data. Default: derived from the "
        "Motif recording's path, so output lands next to the video in "
        "<recording>/tracking/raw_data/. Required for non-Motif sources "
        "and when no recording is active.",
    )
    p.add_argument(
        "--save-tracking",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Write tracking data (default: True). False runs the session "
        "without persisting anything — no pickle, no part files, and no "
        "output directory needed. Use it to watch a live view or drive a "
        "trigger without recording positions.",
    )
    p.add_argument(
        "--api-key-file",
        default=None,
        metavar="PATH",
        help="File of 'host key' lines for the Motif API. Default: "
        "$MOTIF_API_KEY, then ./config.txt, then "
        "~/.config/yoto/motif.txt; for the local Motif (localhost), "
        "recnode-apikey needs no file.",
    )
    p.add_argument(
        "--start-recording",
        type=_str_to_bool,
        default=False,
        metavar="BOOL",
        help="Start the camera recording when the session starts "
        "(default: False, which attaches to whatever is already "
        "recording). The recording is never stopped when the session "
        "ends: use the Stop Recording control in the browser, or the "
        "Motif interface.",
    )
    p.add_argument(
        "--recording-codec",
        default="highres-hq-fast",
        metavar="NAME",
        help="Codec for --start-recording True "
        "(default: highres-hq-fast). Ignored otherwise.",
    )
    p.add_argument(
        "--recording-duration",
        default=None,
        metavar="HH:MM:SS",
        help="How long the recording started by --start-recording True "
        "should run, as hh:mm:ss (or mm:ss). Motif enforces it, so it "
        "holds even if yoto stops; yoto never stops a recording itself.",
    )
    p.add_argument(
        "--recording-name",
        default=None,
        metavar="NAME",
        help="Name Motif gives the recording started by "
        "--start-recording True. Ignored when attaching to a recording "
        "that is already running, which Motif has already named.",
    )
    # Undocumented on purpose: a demo mode, not an experiment setting.
    p.add_argument(
        "--sciencesaturday",
        default=None,
        metavar="PATH",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--replay-speed",
        type=float,
        default=1.0,
        metavar="X",
        help="Speed for a recording-directory source (default: 1.0, real "
        "time). The recording's own capture timestamps drive the pace, so "
        "1.0 reproduces the gaps the camera actually produced. 0 replays "
        "as fast as the decoder manages.",
    )
    p.add_argument(
        "--replay-loop",
        type=_str_to_bool,
        default=False,
        metavar="BOOL",
        help="Start a recording-directory source again at the end "
        "(default: False, end the session). Useful for leaving the "
        "browser view running while you work on it.",
    )
    p.add_argument(
        "--bayer",
        default="BayerBG2BGR",
        metavar="CODE",
        help="OpenCV Bayer conversion for the Motif raw stream, without "
        "the COLOR_ prefix (default: BayerBG2BGR). Use 'none' when the "
        "stream is already BGR or grayscale.",
    )
    p.add_argument(
        "--flush-interval",
        type=float,
        default=30.0,
        metavar="SEC",
        help="Seconds between part-file flushes (default: 30). A killed "
        "session loses at most this much data.",
    )
    p.add_argument(
        "--status-every",
        type=int,
        default=30,
        metavar="N",
        help="Print a status line every N processed frames (default: 30)",
    )
    p.add_argument(
        "--nb-tags",
        type=int,
        default=None,
        metavar="N",
        help="Optional: how many tags the experiment holds. Shows tags seen "
        "and missing, and lets the classifier admit a tag AprilTag never "
        "decodes (at most the missing number).",
    )
    p.add_argument(
        "--status-lines",
        type=int,
        default=LIVE_STATUS_TAIL_LINES,
        metavar="N",
        help=f"Status lines kept on the terminal, redrawn in place (default: "
        f"{LIVE_STATUS_TAIL_LINES}). 0 prints every line, which is also what "
        "happens when the output goes to a file.",
    )
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        metavar="N",
        help="Stop after N processed frames (default: run until stopped)",
    )
    p.add_argument(
        "--max-duration",
        type=float,
        default=None,
        metavar="SEC",
        help="Stop after SEC seconds (default: run until stopped)",
    )
    p.add_argument(
        "--serve",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Serve the browser view (default: True). The server is idle "
        "when no browser is attached; frames are only copied and encoded "
        "while a tab is watching. False runs purely headless.",
    )
    p.add_argument("--host", default="127.0.0.1", help="View server bind address")
    p.add_argument(
        "--port",
        type=int,
        default=None,
        metavar="N",
        help="View server port (default: 8010, or the next free port above "
        "it). 8000 is deliberately avoided — 'mkdocs serve' uses it. An "
        "explicit value is never second-guessed: if it is taken, this "
        "fails rather than moving.",
    )
    p.add_argument(
        "--open",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Open the view in a browser on start (default: True)",
    )
    p.add_argument(
        "--view-scale",
        type=int,
        default=4,
        metavar="N",
        help="Downscale the streamed view by 1/N (default: 4). Changeable "
        "in the UI; does not affect detection, which always uses the "
        "full-resolution frame.",
    )
    p.add_argument(
        "--view-quality",
        type=int,
        default=85,
        metavar="N",
        help="JPEG quality for the streamed view, 1-100 (default: 85)",
    )
    # Set by yoto live-hub on the processes it starts: the camera is fixed,
    # so the page hides its source picker.  Not for typing by hand.
    p.add_argument(
        "--hub-child", action="store_true", default=False, help=argparse.SUPPRESS
    )
    p.add_argument(
        "--probe-webcams",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Probe local webcam indices when discovering cameras "
        "(default: True). Probing opens each device briefly.",
    )
    p.add_argument(
        "--params-file",
        default=None,
        metavar="PATH",
        help="Parameter file saved from the live page (Save in the "
        "Parameters panel), or any AprilTag preset file. Applied on top of "
        "the other flags, so its values win; it can also set the tag family "
        "and the YOLO weights.",
    )
    _add_alert_args(p)
    _add_detection_args(p)
    # The shared help describes detect, where the classifier only records.
    # In live it also gives positions and checks the fills.
    for flag, text in (
        (
            "--tag-classifier",
            "Tag classifier checkpoint. Reads every YOLO box, gives a position "
            "to boxes AprilTag cannot read, checks the fills, and saves its "
            "output next to the _yolo sidecar for clean. Runs on the GPU when "
            "there is one, else on the CPU. Its tag family must match "
            "--tag-family.",
        ),
        (
            "--tag-classifier-tta",
            "Average the classifier over four rotations of each crop "
            "(default: the checkpoint's setting, which its cut-off was "
            "calibrated under).",
        ),
    ):
        p._option_string_actions[flag].help = text
    from yoto.live.track import TRACK_DEFAULTS

    _add_track_args(p, defaults=TRACK_DEFAULTS)
    p.set_defaults(func=_run_live)


def _add_alert_args(p: argparse.ArgumentParser) -> None:
    """The zone alert (Slack) flags of ``yoto live``.

    Every setting is also editable on the page; an unset flag leaves the
    controller's default (or the value from ``--alert-file``) alone.
    """
    from yoto.constants import (
        LIVE_ALERT_CHANNEL,
        LIVE_ALERT_DWELL_S,
        LIVE_ALERT_REARM_BOX_CONF,
        LIVE_ALERT_REARM_CHOICES,
        LIVE_ALERT_REARM_EMPTY_S,
        LIVE_ALERT_FILL_MIN_CONF,
        LIVE_ALERT_TOKEN_FILE,
    )

    g = p.add_argument_group("zone alert (Slack)")
    g.add_argument(
        "--alert",
        type=_str_to_bool,
        default=None,
        metavar="BOOL",
        help="Send a Slack message when a tagged ant stays in the zone "
        "(default: False; True when --alert-file is given). The zone is "
        "drawn on the page or loaded with --alert-file.",
    )
    g.add_argument(
        "--alert-file",
        default=None,
        metavar="PATH",
        help="Zone + alert settings saved from the page (JSON). Loaded at "
        "start; explicit --alert-* flags override its values.",
    )
    g.add_argument(
        "--slack-token-file",
        default=LIVE_ALERT_TOKEN_FILE,
        metavar="PATH",
        help="File holding the Slack Bot User OAuth Token (xoxb-…, scope "
        f"chat:write; default: {LIVE_ALERT_TOKEN_FILE}). Keep it chmod 600.",
    )
    g.add_argument(
        "--alert-channel",
        default=None,
        metavar="NAME",
        help=f"Slack channel (default: {LIVE_ALERT_CHANNEL})",
    )
    g.add_argument(
        "--alert-time-in-zone",
        "--alert-dwell",
        dest="alert_dwell",
        type=float,
        default=None,
        metavar="SEC",
        help=f"Seconds in the zone before the message (default: {LIVE_ALERT_DWELL_S})",
    )
    g.add_argument(
        "--alert-rearm",
        choices=LIVE_ALERT_REARM_CHOICES,
        default=None,
        help="manual: a button on the page re-arms; auto: re-arm once the "
        "zone has been empty for --alert-rearm-empty seconds (default: manual)",
    )
    g.add_argument(
        "--alert-rearm-empty",
        type=float,
        default=None,
        metavar="SEC",
        help=f"Empty-zone seconds before auto re-arm "
        f"(default: {LIVE_ALERT_REARM_EMPTY_S})",
    )
    g.add_argument(
        "--alert-ids",
        default=None,
        metavar="IDS",
        help="Watch list, e.g. '12, 67, 100-110'. Empty: any tag (default).",
    )
    g.add_argument(
        "--alert-fill-min-conf",
        type=float,
        default=None,
        metavar="P",
        help="A YOLO fill counts toward the time in zone only if unambiguous and "
        f"at least this confident (default: {LIVE_ALERT_FILL_MIN_CONF})",
    )
    g.add_argument(
        "--alert-rearm-box-conf",
        type=float,
        default=None,
        metavar="P",
        help="For auto re-arm, a YOLO box this confident in the zone means "
        f"an ant is still there (default: {LIVE_ALERT_REARM_BOX_CONF})",
    )


def _build_alert_controller(args: argparse.Namespace) -> Any:
    """The process-lifetime zone alert, from ``--alert-file`` then flags.

    Exits with a readable message on a bad file or value, before any
    camera is opened.
    """
    from yoto.live.alert import AlertController

    alert = AlertController(os.path.expanduser(args.slack_token_file))
    changes: dict[str, Any] = {}
    for flag, key in (
        ("alert_channel", "channel"),
        ("alert_dwell", "dwell_s"),
        ("alert_rearm", "rearm"),
        ("alert_rearm_empty", "rearm_empty_s"),
        ("alert_ids", "ids"),
        ("alert_fill_min_conf", "fill_min_conf"),
        ("alert_rearm_box_conf", "rearm_box_conf"),
    ):
        value = getattr(args, flag, None)
        if value is not None:
            changes[key] = value
    enabled = args.alert if args.alert is not None else args.alert_file is not None
    try:
        if args.alert_file is not None:
            alert.load(os.path.expanduser(args.alert_file))
        if changes:
            alert.update(changes)
        if enabled:
            alert.update({"enabled": True})
    except ValueError as exc:
        print(f"Error: zone alert: {exc}")
        sys.exit(1)
    if enabled:
        state = alert.describe()
        settings = state["settings"]
        print(
            f"Zone alert on: {settings['dwell_s']:g} s in the zone -> "
            f"{settings['channel'] or '(no channel set)'}, "
            f"re-arm {settings['rearm']}"
            + ("" if state["zone"] else " — draw the zone on the page")
        )
        problem = state["slack"].get("problem")
        if problem:
            print(f"  Slack: {problem} — messages will not be sent until fixed")
    return alert


def _add_replay_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``replay`` sub-command."""
    p = subparsers.add_parser(
        "replay",
        help="Score the live position estimate against a recorded session",
    )
    p.add_argument(
        "pickle",
        help="A raw live pickle. Its _yolo and _frames companions are "
        "found beside it.",
    )
    p.add_argument(
        "--mm-per-px",
        type=float,
        default=None,
        metavar="MM",
        help="Report error in millimetres as well as pixels.",
    )
    p.add_argument(
        "--csv",
        default=None,
        metavar="PATH",
        help="Also write one row per scored prediction to this CSV.",
    )
    _add_track_args(p, defaults=None)
    p.set_defaults(func=_run_replay)


def _run_replay(args: argparse.Namespace) -> None:
    from yoto.live.replay import run_replay

    run_replay(args)


def _build_live_source(args: argparse.Namespace, api_key: str | None = None) -> Any:
    """Build the live frame source, resolving a Motif key when needed.

    ``api_key`` lets a caller that already resolved the key (``_run_live``)
    pass it through instead of hitting the key file a second time; it is
    resolved fresh here when omitted, so this stays usable standalone.
    """
    from yoto.live.motif import resolve_api_key
    from yoto.live.sources import MOTIF_SCHEME, parse_source

    if api_key is None and args.source.startswith(MOTIF_SCHEME):
        host = args.source[len(MOTIF_SCHEME) :].split("/")[0]
        api_key = resolve_api_key(host, args.api_key_file)
    return parse_source(
        args.source,
        api_key=api_key,
        bayer=args.bayer,
        replay_speed=getattr(args, "replay_speed", 1.0),
        replay_loop=getattr(args, "replay_loop", False),
    )


def _build_live_source_for(
    args: argparse.Namespace, source: str, api_key: str | None = None
) -> Any:
    """Build a live frame source for *source*, resolving a Motif key.

    ``source`` generalizes ``_build_live_source`` beyond ``args.source`` so
    a session spec (``yoto.live.manager.SessionSpec``) can name a source
    distinct from the one the process started with.  Always delegates to
    ``_build_live_source``, rebinding ``args.source`` when it differs, so
    there is exactly one implementation and the ``_build_live_source``
    monkeypatch seam covers this generalized branch too.
    """
    from yoto.live.sources import MOTIF_SCHEME

    if source.startswith(MOTIF_SCHEME):
        host = source[len(MOTIF_SCHEME) :].split("/")[0]
        if not host:
            from yoto.exceptions import LiveSessionError

            raise LiveSessionError(
                f"Malformed source {source!r}; expected "
                "'motif://<host>/<camera-serial>'"
            )
    if source != args.source:
        args = argparse.Namespace(**{**vars(args), "source": source})
    return _build_live_source(args, api_key=api_key)


def _live_attrs(
    args: argparse.Namespace,
    serial: str | None,
    recording_filename: str | None,
    params: LiveParams,
) -> dict[str, Any]:
    """The provenance block stamped onto a live pickle.

    The editable knobs are read from *params*, never from the launch
    ``args``: an edit made in the browser with no session running is
    applied to the next session, so the args no longer describe what the
    session will run.  Stamping them from the args wrote a provenance
    block that confidently disagreed with the data, with no mid-run flag
    to warn anyone — ``changed_midrun`` marks edits *during* a run, which
    an idle edit is not.

    Only the values a live session cannot change — the YOLO weights and
    the preset the run started from — come from the args.
    """
    from datetime import datetime, timezone

    snap = params.snapshot()
    silence = snap.silence_ids
    track = params.track_config()
    return {
        "yoto_camera_serial": serial,
        "yoto_recording_filename": recording_filename,
        "yoto_preset": args.apriltag_preset,
        "yoto_tag_family": params.tag_family,
        "yoto_no_enhance": bool(snap.apriltag_params.get("no_enhance", False)),
        "yoto_pad_ratio": snap.pad_ratio,
        "yoto_max_tag_id": snap.max_tag_id,
        "yoto_silence_ids": [] if silence is None else [int(v) for v in silence],
        "yoto_yolo_weights": args.yoloweights,
        # With the _frames table, these are what let a prediction the
        # loop acted on be recomputed offline from the recording — which
        # is why there is no per-frame prediction log.
        "yoto_track_horizon_s": track.horizon_s,
        "yoto_track_max_speed": track.max_speed,
        "yoto_track_fill": track.fill,
        "yoto_track_fill_mode": "motion",
        "yoto_track_no_interpolation": track.no_interpolation,
        "yoto_nb_tags": track.nb_tags,
        "yoto_tag_classifier": getattr(
            getattr(args, "live_classifier", None), "path", None
        ),
        "yoto_tag_classifier_tta": getattr(
            getattr(args, "live_classifier", None), "tta", None
        ),
        "yoto_clf_reads": track.clf_reads,
        "yoto_clf_veto": track.clf_veto,
        "yoto_clf_min_conf": track.clf_min_conf,
        "yoto_live_started_utc": datetime.now(timezone.utc).isoformat(),
    }


def _build_recording_watchdog(
    api: Any,
    serial: str | None,
    recording_filename: str | None,
) -> Any:
    """Stop the session when the recording it is tracking finishes.

    Armed whenever the session has a recording to watch, whichever path
    started that recording: Stop Recording is the only control that ends
    a recording, and it must end the tracking on it too, or the session
    keeps appending frames with no video behind them into a pickle named
    after a recording that is over.  Only when no recording was observed
    at all is there nothing to notice the end of.  Polled on a fixed
    frame interval rather than per frame, so it costs one Motif call per
    few dozen frames.
    """
    if api is None or serial is None or recording_filename is None:
        return None

    from yoto.live.motif import active_recording_filename

    def _recording_finished() -> bool:
        try:
            current = active_recording_filename(api, serial)
            if current is None:
                print("Recording finished — ending the live session.")
                return True
            if current != recording_filename:
                print(
                    "Recording rolled over to a new file — ending the live "
                    "session so tracking does not land in the wrong pickle."
                )
                return True
        except Exception:
            logging.getLogger(__name__).debug(
                "Could not check recording state", exc_info=True
            )
        return False

    return _recording_finished


_REMOVED_TRACK_FLAGS = (
    "track_window",
    "track_fill_multiplier",
    "track_fill_max_chain",
    "track_fill_max_drift",
)


def _note_removed_track_flags(args: argparse.Namespace) -> None:
    for name in _REMOVED_TRACK_FLAGS:
        if getattr(args, name, None) is not None:
            print(
                f"Note: --{name.replace('_', '-')} is no longer used "
                "(live now uses clean's motion fill)"
            )
            setattr(args, name, None)


def _live_classifier_problem(classifier: Any, tag_family: str) -> str | None:
    """Why *classifier* cannot run with *tag_family*, or None."""
    if classifier.family and classifier.family != tag_family:
        return (
            f"the tag classifier reads {classifier.family} tags but the "
            f"session decodes {tag_family}; use the classifier trained for "
            f"{tag_family}, or set --tag-family {classifier.family}"
        )
    return None


def _build_live_params(args: argparse.Namespace) -> LiveParams:
    """Build the process-lifetime parameter object from the CLI args.

    Mirrors what ``_build_live_detect_fn`` used to bake into its closure:
    the simple-pipeline defaults, the preset merge, ``--no-enhance``, and
    the resolved tag-ID ceiling.
    """
    from yoto.constants import default_max_tag_id_for_family
    from yoto.detection import _build_apriltag_params_simple
    from yoto.live.params import PARAM_SPEC, LiveParams
    from yoto.live.track import TrackConfig

    # The weights are loaded from ``args`` each session, so a file that
    # names other weights has to set them there, before anything reads them.
    file_values: dict[str, Any] | None = None
    if getattr(args, "params_file", None):
        from yoto.live.paramfile import read_params_file

        file_values = read_params_file(args.params_file)
        weights = file_values.pop("yolo_weights", None)
        if weights:
            args.yoloweights = weights

    apriltag_params = _build_apriltag_params_simple()
    if args.apriltag_preset is not None:
        from yoto.apriltag_presets import load_preset, merge_preset

        apriltag_params = merge_preset(
            apriltag_params, load_preset(args.apriltag_preset)
        )
    if args.no_enhance:
        apriltag_params["no_enhance"] = True

    # A few values (e.g. `kernel_size`) ship as an (h, w) tuple even though
    # PARAM_SPEC declares them `int`-kind — `_enhance_and_detect` accepts
    # either, but `describe()` would hand a tuple to a numeric browser
    # control, which renders blank until the user touches it.
    for name, value in list(apriltag_params.items()):
        spec = PARAM_SPEC.get(name)
        if spec is not None and spec.kind is int and isinstance(value, (tuple, list)):
            apriltag_params[name] = value[0]

    max_tag_id = args.max_tag_id
    if max_tag_id is None:
        max_tag_id = default_max_tag_id_for_family(args.tag_family)

    _note_removed_track_flags(args)
    track_config = TrackConfig(
        horizon_s=args.track_horizon_s,
        max_speed=args.track_max_speed,
        fill=args.track_fill,
        no_interpolation=bool(getattr(args, "no_interpolation", False)),
        nb_tags=getattr(args, "nb_tags", None),
    )
    classifier = getattr(args, "live_classifier", None)

    params = LiveParams(
        apriltag_params,
        conf=args.conf,
        iou=args.iou,
        pad_ratio=args.pad_ratio,
        max_offset_ratio=(
            float("inf") if not args.tag_offset_filter else args.max_tag_offset_ratio
        ),
        max_tag_id=max_tag_id,
        silence_ids=_parse_id_list(getattr(args, "silence_ids", None), "--silence-ids"),
        tag_family=args.tag_family,
        yolo_weights=args.yoloweights,
        no_yolo=bool(getattr(args, "no_yolo", False)),
        track=track_config,
        clf_min_conf=None if classifier is None else classifier.threshold,
    )
    if file_values is not None:
        params.load_values(file_values)
    return params


def _load_live_model(args: argparse.Namespace) -> Any:
    """Load the YOLO model for a live session."""
    from ultralytics import YOLO

    from yoto.exceptions import ModelLoadError

    try:
        return YOLO(args.yoloweights, task="detect")
    except Exception as exc:
        raise ModelLoadError(args.yoloweights, str(exc)) from exc


def _build_live_detect_fn(
    args: argparse.Namespace, params: LiveParams, holder: DetectorHolder
) -> Any:
    """Build the per-frame detect function for a live session.

    Reads a :class:`~yoto.live.params.ParamSnapshot` once per frame and
    takes the detector from *holder*, so a parameter change lands on the
    next frame without rebuilding anything the session owns.
    """
    from yoto.detection import (
        _process_frame_cpu,
        _process_frame_full,
        fp16_predict_kwargs,
    )
    from yoto.live.sinks import FrameResult

    # Both paths are built every session, because ``no_yolo`` is a live
    # knob now: the operator flips it from the browser to answer "is YOLO
    # missing the tags, or is the decoder failing on them?" without
    # ending a run.  The model is the expensive half, so it is loaded
    # eagerly only when the session starts in YOLO mode; otherwise the
    # request that switches YOLO on pays for it (see ``_yolo_model``).
    model_box: list[Any] = [None if args.no_yolo else _load_live_model(args)]

    def _yolo_model() -> Any:
        """The YOLO model, loaded on first use.

        Called from the control thread when the operator unticks the box
        on a session that started with ``--no-yolo``, so a multi-second
        weights load lands on their click rather than stalling the
        detection thread mid-experiment.
        """
        if model_box[0] is None:
            model_box[0] = _load_live_model(args)
        return model_box[0]

    params.on_enable_yolo = _yolo_model
    # The tag classifier, loaded once per process in _run_live (None = off).
    # It needs every box with its coordinates, so with it the _yolo rows are
    # always built, whatever --save-yolo says.
    classifier = getattr(args, "live_classifier", None)
    want_boxes = bool(args.save_yolo or classifier is not None)

    def detect_full(frame: Any) -> Any:
        snap = params.snapshot()
        rows = _process_frame_full(
            frame.frame_number,
            frame.image,
            snap.apriltag_params,
            holder.current(),
            snap.max_tag_id,
        )
        return FrameResult(frame.frame_number, frame.timestamp, rows, [])

    # Resolved once: passing the deprecated `half=True` logs a warning on
    # every predict call, which is one line per frame over a multi-day run.
    fp16 = fp16_predict_kwargs()

    def detect_yolo(frame: Any, snap: Any) -> Any:
        model = model_box[0]
        if model is None:
            # Weights are not loaded and this is the detection thread, so
            # loading here would stall the run.  Decode the whole frame
            # instead; the control path loads them when the operator asks
            # for YOLO.
            return detect_full(frame)
        result = model.predict(
            source=frame.image,
            conf=snap.conf,
            iou=snap.iou,
            stream=False,
            verbose=False,
            **fp16,
            task="detect",
        )[0]
        boxes_np = result.boxes.xyxy.cpu().numpy()
        confs_np = result.boxes.conf.cpu().numpy() if want_boxes else None
        height, width = frame.image.shape[0], frame.image.shape[1]
        detection_rows, _quads, yolo_rows = _process_frame_cpu(
            frame.frame_number,
            frame.image,
            boxes_np,
            width,
            height,
            snap.pad_ratio,
            snap.apriltag_params,
            holder.current(),
            confs_np=confs_np,
            max_offset_ratio=snap.max_offset_ratio,
            max_tag_id=snap.max_tag_id,
            silence_ids=snap.silence_ids,
            save_yolo=want_boxes,
            save_quads=False,
            min_crop_px=args.min_crop_px,
        )
        logits = None
        if classifier is not None:
            logits = classifier.classify(frame.image, yolo_rows)
            classifier.record_agreement(yolo_rows, snap.clf_min_conf)
        return FrameResult(
            frame.frame_number, frame.timestamp, detection_rows, yolo_rows, logits
        )

    def detect(frame: Any) -> Any:
        """Dispatch per frame, so the toggle lands on the next one."""
        snap = params.snapshot()
        if snap.no_yolo:
            return detect_full(frame)
        return detect_yolo(frame, snap)

    detect.classifier = classifier  # type: ignore[attr-defined]
    return detect


def _run_live(args: argparse.Namespace) -> None:
    """Execute the live sub-command."""
    import signal
    import threading

    from yoto.exceptions import YotoError
    from yoto.live.manager import SessionManager, SessionSpec, run_session

    from yoto.live.console import watch_terminal

    # Before logging is set up, so log messages are seen by the status
    # block and never erased by its redraw.
    watch_terminal()
    _configure_logging(args.debug)
    args.dataname = _normalize_dataname(args.dataname)

    # Demo mode: show names instead of tag numbers, and show only what
    # was actually read this frame.  YOLO off because a full-frame decode
    # needs no crops and one less moving part is worth more than the
    # throughput here; the position estimate off because a demo should
    # not draw a marker for an ant it is guessing about.  Both stay
    # flippable from the browser, so this is a starting point, not a cage.
    science_names: dict[int, str] | None = None
    if getattr(args, "sciencesaturday", None):
        from yoto.live.names import load_names

        try:
            science_names = load_names(args.sciencesaturday)
        except YotoError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        args.no_yolo = True
        args.no_interpolation = True
        print(f"Science Saturday: {len(science_names)} name(s) loaded")

    # Resolved once, here, so a mistyped duration fails before a camera
    # is opened rather than when the recording is asked for.
    args.recording_seconds = None
    if getattr(args, "recording_duration", None):
        from yoto.live.duration import parse_hms

        try:
            args.recording_seconds = parse_hms(args.recording_duration)
        except ValueError as exc:
            print(f"Error: --recording-duration {exc}")
            sys.exit(1)

    if not args.serve and not args.source:
        print(
            "Error: no source given and --serve False, so there is nothing "
            "to do. Pass a source, or leave --serve True to pick one in "
            "the browser."
        )
        sys.exit(1)

    stop = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"\nStopping (signal {signum})…")
        stop.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def _announce(path: str | None) -> None:
        if path:
            print(f"Tracking data → {path}")
        else:
            print("Monitor only (--save-tracking False): nothing will be written")

    def _format_summary(
        processed: int,
        elapsed: float,
        mean_fps: float,
        capture_fps: float,
        dropped: int,
        failed: int,
        read_errors: int,
        tag_count: int,
        stalled: bool,
        sink_errors: int,
    ) -> str:
        return (
            f"Processed {processed} frame(s) in {elapsed:.0f}s "
            f"({mean_fps:.1f} fps processed, {capture_fps:.1f} fps captured) "
            f"| dropped {dropped} | failed {failed} "
            f"| read errors {read_errors} "
            f"| {tag_count} unique tag ID(s) "
            f"| stalled {stalled} | sink errors {sink_errors}"
        )

    def _summary(stats: Any) -> None:
        mean_fps = stats.processed / stats.elapsed if stats.elapsed else 0.0
        captured = stats.processed + stats.dropped
        capture_fps = captured / stats.elapsed if stats.elapsed else 0.0
        print(
            _format_summary(
                stats.processed,
                stats.elapsed,
                mean_fps,
                capture_fps,
                stats.dropped,
                stats.failed,
                stats.read_errors,
                len(stats.tag_ids),
                stats.stalled,
                stats.sink_errors,
            )
        )

    def _notice(still_recording: str | None) -> None:
        # Nothing but the explicit Stop control (or the Motif interface)
        # ever stops a recording this process started, so every exit path
        # that leaves one running must say so — a clean finish, a bounded
        # run completing, Ctrl-C, or a crash — or it goes unnoticed.
        if still_recording:
            print(
                f"NOTE: recording {still_recording} is still running. "
                "yoto does not stop recordings automatically — use the "
                "Stop control in the live view, or the Motif interface."
            )

    # One for the whole process, like the params: the zone and the armed
    # state outlive any single session.  Built before a camera is opened
    # so a bad --alert-file or value fails first.
    alert = _build_alert_controller(args)
    # The tag classifier, once per process, before the parameters: its
    # calibrated cut-off is the cut-off's starting value.
    args.live_classifier = None
    if getattr(args, "tag_classifier", None):
        from yoto.live.classifier import LiveClassifier

        try:
            args.live_classifier = LiveClassifier(
                args.tag_classifier, tta=args.tag_classifier_tta
            )
        except Exception as exc:  # noqa: BLE001 - any load failure is fatal
            print(f"Error: --tag-classifier {args.tag_classifier}: {exc}")
            sys.exit(1)
    # Likewise built once and early, so a bad --params-file fails here.
    try:
        params = _build_live_params(args)
    except (OSError, ValueError, YotoError) as exc:
        print(f"Error: parameters: {exc}")
        sys.exit(1)
    clf = args.live_classifier
    if clf is not None:
        problem = _live_classifier_problem(clf, params.tag_family)
        if problem:
            print(f"Error: {problem}")
            sys.exit(1)
        cut = params.snapshot().clf_min_conf
        print(
            f"Classifier: {clf.path} ({clf.family}, cut-off {cut:.4f}, "
            f"on {'GPU' if clf.on_gpu else 'CPU'})"
        )
    if getattr(args, "params_file", None):
        print(
            f"Parameters from {args.params_file} "
            f"(tag family {params.tag_family}, weights {args.yoloweights})"
        )

    if not args.serve:
        spec = SessionSpec(
            source=args.source,
            save_tracking=args.save_tracking,
            output_dir=args.output_dir,
        )
        recording: dict[str, str | None] = {}

        def _capture_motif(
            api: Any,
            serial: str,
            filename: str | None,
            started: bool,
            source: str,
        ) -> None:
            if started:
                recording["filename"] = filename

        try:
            try:
                stats = run_session(
                    args,
                    spec,
                    stop_event=stop,
                    on_output=_announce,
                    params=params,
                    on_motif=_capture_motif,
                    alert=alert,
                )
            except YotoError as exc:
                print(f"Error: {exc}")
                sys.exit(1)
        finally:
            _notice(recording.get("filename"))
            alert.shutdown()
        _summary(stats)
        return

    from yoto.live.server import (
        DEFAULT_LIVE_PORT,
        PORT_SEARCH,
        build_app,
        run_server,
    )
    from yoto.live.view import ViewSink

    view = ViewSink(scale=args.view_scale, quality=args.view_quality)
    view.names = science_names
    view.alert = alert
    manager = SessionManager(args, view=view, params=params, alert=alert)
    # The browser shows the output path, but an operator watching the
    # terminal must see it too — the served path used to swallow it.
    manager.on_output = _announce
    app = build_app(
        manager,
        view,
        api_key_file=args.api_key_file,
        probe_webcams=args.probe_webcams,
        alert=alert,
        hub_child=args.hub_child,
        camera=(
            args.source.rstrip("/").rsplit("/", 1)[-1]
            if args.hub_child and args.source
            else None
        ),
    )
    # An explicit --port is honoured exactly; without one, walk up from
    # the default so a docs server (or a previous run) on the way does
    # not stop the operator getting a view.
    if args.port is not None:
        candidates = [args.port]
    else:
        candidates = list(range(DEFAULT_LIVE_PORT, DEFAULT_LIVE_PORT + PORT_SEARCH))

    try:
        last_error: OSError | None = None
        for candidate in candidates:
            try:
                run_server(app, args.host, candidate, args.open)
                args.port = candidate
                last_error = None
                break
            except OSError as exc:
                last_error = exc
        if last_error is not None:
            where = (
                f"{args.host}:{candidates[0]}"
                if len(candidates) == 1
                else f"{args.host}:{candidates[0]}-{candidates[-1]}"
            )
            print(
                f"Error: cannot serve the live view on {where} — "
                f"{last_error}\n"
                "       Pass --port N for a different port, or --serve "
                "False to run headless."
            )
            sys.exit(1)

        if args.source:
            try:
                manager.start(
                    SessionSpec(
                        source=args.source,
                        save_tracking=args.save_tracking,
                        output_dir=args.output_dir,
                        preview_when_idle=args.hub_child,
                    )
                )
            except YotoError as exc:
                print(f"Error: {exc}")
                sys.exit(1)
        else:
            print("No source given — pick a camera in the browser.")

        # A bounded run must not keep holding the port once its session
        # ends by itself; with the picker, or an unbounded CLI session,
        # the server outliving the session is the point of the design.
        bounded = args.max_frames is not None or args.max_duration is not None
        if args.source and bounded:
            manager.wait(stop, until_session_ends=True)
        else:
            manager.wait(stop)
    finally:
        _notice(manager.status().still_recording)

    status = manager.status()
    if status.running or status.processed:
        print(
            _format_summary(
                status.processed,
                status.elapsed,
                status.processed_fps,
                status.capture_fps,
                status.dropped,
                status.failed,
                status.read_errors,
                status.tag_count,
                status.stalled,
                status.sink_errors,
            )
        )
    else:
        print("No session ran.")

    # Terminal, unlike the per-session close() the session loop calls:
    # the process is exiting, so the view is retired for good.
    view.shutdown()
    alert.shutdown()


def _run_single_video(
    vpath: str,
    use_nvdec: bool,
    output_dir: str | None,
    yolo_weights: str,
    data_suffix: str,
    debug: bool,
    preset: str | None = None,
    conf: float | None = None,
    iou: float | None = None,
    pad_ratio: float | None = None,
    max_tag_offset_ratio: float | None = None,
    save_yolo: bool = True,
    save_quads: bool = False,
    tag_family: str | None = None,
    batch_size: int | None = None,
    max_tag_id: int | None = None,
    silence_ids: list[int] | None = None,
    no_yolo: bool = False,
    no_enhance: bool = False,
    tag_classifier: str | None = None,
    tag_classifier_tta: bool | None = None,
    allowed_ids: list[int] | None = None,
    no_apriltag: bool = False,
    min_crop_px: int = 0,
) -> tuple[str, str | None]:
    """Run detection on one video. Returns ``(vpath, None)`` on success,
    or ``(vpath, traceback_text)`` on failure."""
    import traceback

    from yoto.constants import (
        DEFAULT_BATCH_SIZE,
        DEFAULT_CONF_THRESHOLD,
        DEFAULT_IOU_THRESHOLD,
        DEFAULT_MAX_TAG_OFFSET_RATIO,
        DEFAULT_PAD_RATIO,
        DEFAULT_TAG_FAMILY,
    )

    if conf is None:
        conf = DEFAULT_CONF_THRESHOLD
    if iou is None:
        iou = DEFAULT_IOU_THRESHOLD
    if pad_ratio is None:
        pad_ratio = DEFAULT_PAD_RATIO
    if max_tag_offset_ratio is None:
        max_tag_offset_ratio = DEFAULT_MAX_TAG_OFFSET_RATIO
    if tag_family is None:
        tag_family = DEFAULT_TAG_FAMILY
    if batch_size is None:
        batch_size = DEFAULT_BATCH_SIZE

    if output_dir is None:
        output_dir = _tracking_layout(_recording_dir_for_video(vpath))["raw_data"]

    try:
        if no_yolo:
            from yoto.detection import run_detection_simple

            run_detection_simple(
                video_path=vpath,
                output_path=output_dir,
                yolo_weights=yolo_weights,
                data_suffix=data_suffix,
                preset=preset,
                conf_threshold=conf,
                iou_threshold=iou,
                pad_ratio=pad_ratio,
                max_offset_ratio=max_tag_offset_ratio,
                save_yolo=False,
                save_quads=False,
                tag_family=tag_family,
                max_tag_id=max_tag_id,
                silence_ids=silence_ids,
                no_yolo=True,
                no_enhance=no_enhance,
            )
        elif use_nvdec:
            from yoto.detection import run_detection_fast

            run_detection_fast(
                video_path=vpath,
                output_path=output_dir,
                yolo_weights=yolo_weights,
                data_suffix=data_suffix,
                debug=debug,
                preset=preset,
                conf_threshold=conf,
                iou_threshold=iou,
                pad_ratio=pad_ratio,
                max_offset_ratio=max_tag_offset_ratio,
                save_yolo=save_yolo,
                save_quads=save_quads,
                tag_family=tag_family,
                batch_size=batch_size,
                max_tag_id=max_tag_id,
                silence_ids=silence_ids,
                no_enhance=no_enhance,
                tag_classifier=tag_classifier,
                tag_classifier_tta=tag_classifier_tta,
                allowed_ids=allowed_ids,
                no_apriltag=no_apriltag,
                min_crop_px=min_crop_px,
            )
        else:
            from yoto.detection import run_detection_simple

            run_detection_simple(
                video_path=vpath,
                output_path=output_dir,
                yolo_weights=yolo_weights,
                data_suffix=data_suffix,
                preset=preset,
                conf_threshold=conf,
                iou_threshold=iou,
                pad_ratio=pad_ratio,
                max_offset_ratio=max_tag_offset_ratio,
                save_yolo=save_yolo,
                save_quads=save_quads,
                tag_family=tag_family,
                max_tag_id=max_tag_id,
                silence_ids=silence_ids,
                no_enhance=no_enhance,
                min_crop_px=min_crop_px,
            )
        return (vpath, None)
    except Exception:
        return (vpath, traceback.format_exc())


def _build_worker_cmd(
    vpath: str,
    args: argparse.Namespace,
) -> list[str]:
    """Build the ``yoto detect`` command GNU parallel runs for one video.

    *vpath* is the video path, or ``"{}"`` when building the template that
    GNU parallel expands once per video.
    """
    cmd = [sys.executable, "-m", "yoto.cli", "detect", vpath]
    if args.output_dir:
        cmd.append(args.output_dir)
    cmd.extend(["--yoloweights", args.yoloweights])
    cmd.extend(["--dataname", args.dataname])
    cmd.extend(["--use-nvdec", str(args.use_nvdec)])
    if args.debug:
        cmd.append("--debug")
    if getattr(args, "apriltag_preset", None):
        cmd.extend(["--apriltag-preset", args.apriltag_preset])
    if getattr(args, "conf", None) is not None:
        cmd.extend(["--conf", str(args.conf)])
    if getattr(args, "iou", None) is not None:
        cmd.extend(["--iou", str(args.iou)])
    if getattr(args, "pad_ratio", None) is not None:
        cmd.extend(["--pad-ratio", str(args.pad_ratio)])
    if getattr(args, "max_tag_offset_ratio", None) is not None:
        cmd.extend(["--max-tag-offset-ratio", str(args.max_tag_offset_ratio)])
    if getattr(args, "tag_family", None):
        cmd.extend(["--tag-family", args.tag_family])
    if getattr(args, "batch_size", None) is not None:
        cmd.extend(["--batch-size", str(args.batch_size)])
    if getattr(args, "max_tag_id", None) is not None:
        cmd.extend(["--max-tag-id", str(args.max_tag_id)])
    silence = _parse_id_list(getattr(args, "silence_ids", None), "--silence-ids")
    if silence:
        cmd.extend(["--silence-ids", ",".join(str(i) for i in silence)])
    cmd.extend(["--save-yolo", str(args.save_yolo)])
    cmd.extend(["--save-quads", str(args.save_quads)])
    if getattr(args, "no_yolo", False):
        cmd.append("--no-yolo")
    if getattr(args, "no_enhance", False):
        cmd.append("--no-enhance")
    return cmd


def _format_duration(seconds: float) -> str:
    """Format a duration in seconds as a short human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def _format_tqdm_line(current: int, total: int, elapsed: float) -> str:
    """Format a tqdm-like progress string:
    ``'164/18000 [00:03<07:04, 42.06it/s]'``."""

    def _hms(s: float) -> str:
        s_int = max(0, int(s))
        h, rem = divmod(s_int, 3600)
        m, sec = divmod(rem, 60)
        if h:
            return f"{h:02d}:{m:02d}:{sec:02d}"
        return f"{m:02d}:{sec:02d}"

    rate = current / elapsed if elapsed > 0 else 0.0
    remaining = (total - current) / rate if rate > 0 and total > current else 0.0
    return f"{current}/{total} " f"[{_hms(elapsed)}<{_hms(remaining)}, {rate:.2f}it/s]"


def _write_progress_txt(
    progress_path: str,
    video_paths: list[str],
    joblog_path: str,
    start_time: float,
    jobs: int,
    status_dir: str | None = None,
    final_wall_time: float | None = None,
) -> None:
    """Write a simple human-readable progress summary based on the joblog.

    Refreshed every few seconds during a parallel run so users can check
    progress with ``cat`` or ``tail -f`` without parsing a TSV.
    """
    import datetime
    import time as _time

    completed: list[tuple[int, str, float, str]] = []
    if os.path.isfile(joblog_path):
        try:
            with open(joblog_path) as f:
                for line in f.readlines()[1:]:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 7:
                        continue
                    try:
                        seq = int(parts[0])
                    except ValueError:
                        continue
                    try:
                        runtime = float(parts[3])
                    except ValueError:
                        runtime = 0.0
                    exitval = parts[6]
                    if 1 <= seq <= len(video_paths):
                        completed.append((seq, video_paths[seq - 1], runtime, exitval))
        except OSError:
            pass

    done_seqs = {s for s, *_ in completed}
    ok_count = sum(1 for _, _, _, e in completed if e == "0")
    fail_count = len(completed) - ok_count
    elapsed = (
        final_wall_time if final_wall_time is not None else _time.time() - start_time
    )
    status = "FINISHED" if final_wall_time is not None else "RUNNING"

    lines: list[str] = []
    lines.append(f"YOTO parallel run — {len(video_paths)} video(s), {jobs} worker(s)")
    lines.append(
        f"Started:  "
        f"{datetime.datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')}"
    )
    lines.append(f"Updated:  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Elapsed:  {_format_duration(elapsed)}")
    lines.append(f"Status:   {status}")
    lines.append("")
    lines.append(
        f"Progress: {len(completed)}/{len(video_paths)} complete "
        f"({ok_count} ok, {fail_count} failed)"
    )

    if completed:
        lines.append("")
        lines.append("Completed (in finish order):")
        # Sort by completion time = starttime + runtime, ascending.
        for seq, vpath, runtime, exitval in sorted(completed, key=lambda x: x[0]):
            marker = "OK  " if exitval == "0" else f"FAIL{exitval:>2}"
            lines.append(
                f"  [{seq:>3} {marker}] {_format_duration(runtime):>10}  "
                f"{os.path.basename(vpath)}"
            )

    pending = [
        (i + 1, video_paths[i])
        for i in range(len(video_paths))
        if (i + 1) not in done_seqs
    ]
    if pending and final_wall_time is None:
        from yoto._progress import read_status

        active: list[tuple[int, str, str]] = []
        queued: list[tuple[int, str]] = []
        for seq, vpath in pending:
            state = read_status(status_dir, vpath) if status_dir is not None else None
            if state is not None:
                current, total, p_start, updated = state
                # Treat a stale status file (>15s since last write) as queued.
                if _time.time() - updated <= 15.0:
                    active.append(
                        (
                            seq,
                            vpath,
                            _format_tqdm_line(current, total, updated - p_start),
                        )
                    )
                    continue
            queued.append((seq, vpath))

        lines.append("")
        lines.append(f"Remaining: {len(active)} running, {len(queued)} queued")
        name_w = max((len(os.path.basename(p)) for _, p, _ in active), default=0)
        for seq, vpath, tq in active:
            lines.append(f"  [{seq:>3}] {os.path.basename(vpath):<{name_w}}  {tq}")
        for seq, vpath in queued[:10]:
            lines.append(f"  [{seq:>3}] {os.path.basename(vpath)}  (queued)")
        if len(queued) > 10:
            lines.append(f"  ... and {len(queued) - 10} more queued")

    try:
        with open(progress_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        pass


def _run_parallel_gnu(
    video_paths: list[str],
    worker_tmpl: list[str],
    jobs: int,
    input_root: str,
    results_root_tmpl: str = "{//}",
    recording_dir_for: Callable[[str], str] = _recording_dir_for_video,
) -> tuple[list[tuple[str, str | None]], dict[str, float], float]:
    """Dispatch one subprocess per input item via GNU parallel.

    ``worker_tmpl`` is the full ``yoto <sub>`` command with ``{}`` as the
    item placeholder (a video path for ``detect``/``render``, a raw pickle
    for ``clean``).  Each worker is a fully independent OS process, so a
    crash in one has no effect on the others.  Exit codes are captured via
    ``--joblog`` and mapped back to items.  A human-readable
    ``progress.txt`` is refreshed every 3 seconds alongside the joblog.

    ``results_root_tmpl`` is a GNU-parallel template that expands to each
    item's *recording root* (where its ``tracking/logs/`` lives).  It is
    ``"{//}"`` (the item's own dir) for videos, whose dir *is* the
    recording root; ``clean`` passes ``"{//}/../.."`` because its pickles
    sit two levels down in ``tracking/raw_data/``.  ``recording_dir_for``
    is the Python equivalent, used to reconstruct log paths for failures.
    """
    import datetime
    import shutil
    import subprocess
    import threading
    import time

    if shutil.which("parallel") is None:
        print(
            "Error: --parallel requires GNU parallel.\n"
            "Install on Ubuntu with: sudo apt install parallel"
        )
        sys.exit(1)

    # Everything for this run lives under a single dated folder.
    logs_dir = _tracking_layout(input_root)["logs"]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(logs_dir, f"yoto-parallel-{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    joblog = os.path.join(run_dir, "joblog.tsv")
    progress_txt = os.path.join(run_dir, "progress.txt")
    status_dir = os.path.join(run_dir, "status")
    os.makedirs(status_dir, exist_ok=True)

    # Per-worker stdout/stderr: each video's logs land under its OWN
    # recording dir (tracking/logs/yoto-parallel-<timestamp>/<seq>-<stem>).
    # GNU parallel's {//} placeholder expands to the video's dirname.
    worker_results = os.path.join(
        results_root_tmpl,
        TRACKING_DIR,
        TRACKING_SUBDIRS["logs"],
        f"yoto-parallel-{timestamp}",
        "{#}-{/.}",
    )

    parallel_cmd = [
        "parallel",
        "--jobs",
        str(jobs),
        "--joblog",
        joblog,
        "--results",
        worker_results,
        "-q",
        *worker_tmpl,
        ":::",
        *video_paths,
    ]

    print(f"Launching {jobs} GNU parallel workers " f"for {len(video_paths)} video(s).")
    print("")
    print("Check progress at any time with:")
    print(f"  cat {progress_txt}")
    print(f"  watch -n 5 cat {progress_txt}")
    print("")
    print(f"Run folder: {run_dir}/")
    print("  progress.txt — human-readable summary (refreshed every 3s)")
    print("  joblog.tsv   — GNU parallel joblog (one line per finished video)")
    print(
        "  <recording>/tracking/logs/"
        f"yoto-parallel-{timestamp}/<seq>-<stem>/stdout  "
        "— per-worker output"
    )
    print("")

    # Disable in-worker tqdm so per-video log files stay readable; workers
    # publish their progress via YOTO_STATUS_DIR status files instead.
    worker_env = os.environ.copy()
    worker_env["YOTO_NO_PROGRESS"] = "1"
    worker_env["YOTO_STATUS_DIR"] = status_dir

    wall_start = time.time()

    # Seed progress.txt before parallel starts so `cat` works immediately.
    _write_progress_txt(
        progress_txt,
        video_paths,
        joblog,
        wall_start,
        jobs,
        status_dir=status_dir,
    )

    # Background thread refreshes progress.txt every 3s while parallel runs.
    stop_event = threading.Event()

    def _watch() -> None:
        while not stop_event.wait(3.0):
            _write_progress_txt(
                progress_txt,
                video_paths,
                joblog,
                wall_start,
                jobs,
                status_dir=status_dir,
            )

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()

    try:
        subprocess.run(parallel_cmd, env=worker_env)
    finally:
        stop_event.set()
        watcher.join(timeout=2.0)

    wall_time = time.time() - wall_start
    _write_progress_txt(
        progress_txt,
        video_paths,
        joblog,
        wall_start,
        jobs,
        status_dir=status_dir,
        final_wall_time=wall_time,
    )

    # Parse the joblog to build success/failure map. GNU parallel joblog:
    # Seq  Host  Starttime  JobRuntime  Send  Receive  Exitval  Signal  Command
    results: list[tuple[str, str | None]] = []
    runtimes: dict[str, float] = {}
    try:
        with open(joblog) as f:
            lines = f.readlines()
        # Skip header
        for line in lines[1:]:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            seq = int(parts[0])
            try:
                runtime = float(parts[3])
            except ValueError:
                runtime = 0.0
            exitval = parts[6]
            signal = parts[7] if len(parts) > 7 else "0"
            vpath = video_paths[seq - 1]
            runtimes[vpath] = runtime
            if exitval == "0":
                results.append((vpath, None))
            else:
                err = f"exit code {exitval}"
                if signal not in ("0", ""):
                    err += f" (signal {signal})"
                stem = os.path.splitext(os.path.basename(vpath))[0]
                worker_log = os.path.join(
                    _tracking_layout(recording_dir_for(vpath))["logs"],
                    f"yoto-parallel-{timestamp}",
                    f"{seq}-{stem}",
                )
                err += f" — see log dir: {worker_log}"
                results.append((vpath, err))
    except FileNotFoundError:
        print(f"Warning: GNU parallel did not produce a joblog at {joblog}")

    # Mark any videos missing from the joblog as failures (parallel crashed)
    seen = {p for p, _ in results}
    for vpath in video_paths:
        if vpath not in seen:
            results.append((vpath, "no joblog entry — worker never ran"))

    return results, runtimes, wall_time


def _is_image_input(path: str) -> bool:
    """Return True if *path* is an image file or a directory of images (no videos)."""
    if os.path.isfile(path):
        return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS
    if os.path.isdir(path):
        entries = [f for f in os.listdir(path) if not f.startswith(".")]
        has_images = any(
            os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS for f in entries
        )
        has_videos = any(
            os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS for f in entries
        )
        return has_images and not has_videos
    return False


def _run_detect(args: argparse.Namespace) -> None:
    """Execute the detect sub-command."""
    _configure_logging(args.debug)
    args.dataname = _normalize_dataname(args.dataname)
    if args.no_apriltag and (not args.use_nvdec or args.no_yolo):
        bad = "--use-nvdec False" if not args.use_nvdec else "--no-yolo"
        raise SystemExit(f"--no-apriltag is not supported with {bad}")
    if args.tag_classifier and (not args.use_nvdec or args.no_yolo):
        # The classifier crops from the decoder's GPU-resident Y plane, which
        # only the NVDEC path has, and it classifies YOLO boxes, so there is
        # nothing to run it on without them.
        p = "--use-nvdec False" if not args.use_nvdec else "--no-yolo"
        raise SystemExit(f"--tag-classifier is not supported with {p}")
    if not args.tag_offset_filter:
        args.max_tag_offset_ratio = float("inf")

    # Route image files / image-only folders to the image pipeline.
    if _is_image_input(args.video):
        from yoto.detection import run_detection_images

        output_root = args.output_dir or None
        try:
            dfs = run_detection_images(
                image_path=args.video,
                output_root=output_root,
                yolo_weights=args.yoloweights,
                data_suffix=args.dataname,
                conf_threshold=args.conf,
                pad_ratio=args.pad_ratio,
                max_offset_ratio=args.max_tag_offset_ratio,
                preset=args.apriltag_preset,
                tag_family=args.tag_family,
                max_tag_id=args.max_tag_id,
                no_yolo=args.no_yolo,
                no_enhance=args.no_enhance,
            )
        except FileNotFoundError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        if dfs and "tag_id" in dfs[0].columns:
            n_detections = sum(len(df) for df in dfs)
            n_ids = sum(int(df["tag_id"].nunique()) for df in dfs)
        else:
            n_detections = sum(
                len(df.columns.get_level_values(0).unique()) for df in dfs
            )
            n_ids = n_detections
        tag_summary = (
            f"{n_detections} detection(s) across {n_ids} unique ID(s)"
            if n_detections != n_ids
            else f"{n_detections} detection(s)"
        )
        print(
            f"Processed {len(dfs)} image(s), {tag_summary}. "
            f"Overlays → tracking/image_output/  |  Pickles → tracking/data/"
        )
        return

    video_paths = _resolve_video_paths(args.video)
    if not video_paths:
        print(f"No video files found in: {args.video}")
        sys.exit(1)

    video_paths = _apply_video_nb(video_paths, args.video_nb)

    if args.parallel is not None and args.parallel < 1:
        print("Error: --parallel must be >= 1")
        sys.exit(1)

    if args.use_nvdec and args.parallel and args.parallel > 1:
        print(
            f"WARNING: --use-nvdec True with --parallel {args.parallel} runs "
            "multiple NVDEC sessions on one GPU. The RTX A6000 has a limited "
            "number of NVDEC engines (2–3); oversubscription may hurt "
            "throughput and contend on VRAM. The Ultralytics streaming "
            "pipeline (--use-nvdec False) parallelises more cleanly at high "
            "worker counts."
        )

    use_parallel = (
        args.parallel is not None and args.parallel > 1 and len(video_paths) > 1
    )

    if len(video_paths) > 1:
        mode = (
            f"parallel ({args.parallel} GNU parallel workers)"
            if use_parallel
            else "sequentially"
        )
        print(f"Processing {len(video_paths)} video(s) {mode}")

    results: list[tuple[str, str | None]]
    runtimes: dict[str, float] = {}
    wall_time: float = 0.0
    if use_parallel:
        # "{}" is GNU parallel's per-video placeholder.
        worker_tmpl = _build_worker_cmd("{}", args)
        input_root = (
            args.video
            if os.path.isdir(args.video)
            else os.path.dirname(os.path.abspath(args.video))
        )
        results, runtimes, wall_time = _run_parallel_gnu(
            video_paths=video_paths,
            worker_tmpl=worker_tmpl,
            jobs=args.parallel,
            input_root=input_root,
        )
    else:
        results = []
        for idx, vpath in enumerate(video_paths, start=1):
            if len(video_paths) > 1:
                print(f"\n[{idx}/{len(video_paths)}] {vpath}")
            result = _run_single_video(
                vpath=vpath,
                use_nvdec=args.use_nvdec,
                output_dir=args.output_dir,
                yolo_weights=args.yoloweights,
                data_suffix=args.dataname,
                debug=args.debug,
                preset=args.apriltag_preset,
                conf=args.conf,
                iou=args.iou,
                pad_ratio=args.pad_ratio,
                max_tag_offset_ratio=args.max_tag_offset_ratio,
                save_yolo=args.save_yolo,
                save_quads=args.save_quads,
                tag_family=args.tag_family,
                batch_size=args.batch_size,
                max_tag_id=args.max_tag_id,
                silence_ids=_parse_id_list(args.silence_ids, "--silence-ids"),
                no_yolo=args.no_yolo,
                no_enhance=args.no_enhance,
                tag_classifier=args.tag_classifier,
                tag_classifier_tta=args.tag_classifier_tta,
                allowed_ids=_parse_id_list(args.allowed_ids, "--allowed-ids") or None,
                no_apriltag=args.no_apriltag,
                min_crop_px=args.min_crop_px,
            )
            if result[1] is not None:
                logging.getLogger(__name__).error(
                    "Detection failed for %s:\n%s", vpath, result[1]
                )
            results.append(result)

    failures = [(p, e) for p, e in results if e is not None]
    successes = len(results) - len(failures)

    if len(results) > 1 or failures:
        print("")
        print("─" * 60)
        print(f"Summary: {successes} succeeded, {len(failures)} failed")
        print("─" * 60)

        if use_parallel and runtimes:
            total_cpu_time = sum(runtimes.values())
            print(f"Total wall time:     {_format_duration(wall_time)}")
            print(
                f"Per videos time: {_format_duration(total_cpu_time/len(video_paths))} "
            )
            print("")
            print("Per-video runtime (longest first):")
            errors = {p: e for p, e in results}
            for vpath, rt in sorted(runtimes.items(), key=lambda x: x[1], reverse=True):
                status = "OK  " if errors.get(vpath) is None else "FAIL"
                name = os.path.basename(vpath)
                print(f"  [{status}] {_format_duration(rt):>12}  {name}")
            print("")

        if failures:
            print("Failed videos (retry individually with --video-nb):")
            for path, err in failures:
                summary_line = err.strip().splitlines()[-1] if err else ""
                print(f"  - {path}")
                print(f"      {summary_line}")
            sys.exit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Sub-command: clean
# ---------------------------------------------------------------------------


def _add_clean_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``clean`` sub-command."""
    p = subparsers.add_parser(
        "clean",
        help="Clean and interpolate raw tracking data",
    )
    p.add_argument(
        "input_pkl",
        help="Path to a raw-detection pickle, a video file (the matching "
        "raw pickle is looked up via --dataname), a directory of pickles, "
        "or a directory of recording sub-folders. Files ending "
        "'_clean.pkl' are skipped.",
    )
    p.add_argument(
        "--dataname",
        default="_apriltagDetect14",
        help="Suffix used to locate the raw pickle when a video file is "
        "passed as input (default: _apriltagDetect14)",
    )
    p.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output pickle path (default: <input>_clean.pkl). "
        "Only valid when input_pkl is a single file.",
    )
    p.add_argument(
        "--nb-tags",
        type=int,
        default=None,
        metavar="N",
        help="How many tags the recording actually contains (e.g. 40). "
        "Changes no filtering: it reports the kept-ID count and the "
        "per-frame occupancy against a known total, names the IDs that "
        "fell just below the detection floor, and makes the shortfall "
        "explicit instead of silent.",
    )
    from yoto.constants import CLEAN_MODES, DEFAULT_CLEAN_MODE

    p.add_argument(
        "--clean-mode",
        choices=list(CLEAN_MODES),
        default=DEFAULT_CLEAN_MODE,
        help="Which clean to run (default: %(default)s).  'default': motion "
        "fill (each tag's speed and direction predict where to look, so fast "
        "and still ants are both tracked without a --tag-size-multiplier "
        "trade-off), misread and speed checks, a body-heading column, and the "
        "tag classifier when its _clf_logits.npz sidecar exists.  "
        "'prototype': the classic chain matcher, with the tracklet registry "
        "under --clf-verify.  'legacy': the v1.1.0 clean, frozen.",
    )
    p.add_argument(
        "--use-classifier",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Default mode: use the tag classifier's _clf_logits.npz sidecar "
        "when it exists -- confident reads start fills inside long gaps and "
        "forbid boxes read as another tag (default: True; without the sidecar "
        "the clean runs on positions alone).",
    )
    p.add_argument(
        "--min-detections",
        type=int,
        default=None,
        help="Absolute override: minimum detections to keep a tag ID. "
        "Default is derived from --min-detection-frac.",
    )
    p.add_argument(
        "--min-detection-frac",
        type=float,
        default=MIN_DETECTION_FRAC,
        # argparse runs help text through %-formatting, so a literal
        # percent sign has to be doubled or --help raises TypeError.
        help="Minimum share of the recording a tag must be seen in to be "
        f"kept (default: {MIN_DETECTION_FRAC:g} = "
        f"{MIN_DETECTION_FRAC * 100:g}%% of the frames)",
    )
    p.add_argument(
        "--interp-limit",
        type=int,
        default=None,
        help="Longest gap (frames) closed by interpolation.  Default: "
        f"{DEFAULT_MODE_INTERPOLATION_LIMIT} in default mode (gaps an ant "
        f"would cross faster than {INTERP_SPEED_SIDES:g} tag sides/frame stay "
        f"open), {DEFAULT_INTERPOLATION_LIMIT} in prototype and legacy",
    )
    p.add_argument(
        "--max-jump",
        type=float,
        default=100.0,
        help="Max pixel distance before jump deletion (default: 100)",
    )
    p.add_argument(
        "--video-nb",
        type=str,
        default=None,
        metavar="SPEC",
        help="When input is a recording directory, clean only the pickle(s) "
        "for the video(s) at these 0-based indices in the resolved video "
        "list. Accepts a single index, a comma list, and/or inclusive "
        "ranges: e.g. '3', '0,2,5', '0-9'.",
    )
    p.add_argument(
        "--csv",
        action="store_true",
        help="Also write CSV copies alongside the pickles: a "
        "<stem>_clean.csv next to each cleaned pickle, and a "
        "<stem>.csv next to the input raw pickle.",
    )
    from yoto.constants import (
        DEFAULT_MAX_CONSECUTIVE_MISSES,
        DEFAULT_TAG_SIZE_MULTIPLIER,
        DEFAULT_YOLO_FILL_LIMIT,
    )

    p.add_argument(
        "--yolo-fill",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Run the YOLO-fill pass that bridges gaps using the "
        "undecoded YOLO boxes from <stem>_yolo.pkl (default: True). "
        "Set to False to skip step 6 entirely and rely only on linear "
        "interpolation.",
    )
    p.add_argument(
        "--yolo-fill-limit",
        type=int,
        default=DEFAULT_YOLO_FILL_LIMIT,
        metavar="N",
        help=f"Hard cap on frames since last anchor refresh before the "
        f"chain breaks regardless of misses (default: "
        f"{DEFAULT_YOLO_FILL_LIMIT}; 0 disables the cap). Normally "
        "--max-consecutive-misses is the right knob; this is a safety "
        "net for pathological cases.",
    )
    p.add_argument(
        "--tag-size-multiplier",
        type=float,
        default=DEFAULT_TAG_SIZE_MULTIPLIER,
        metavar="FLOAT",
        help=f"Multiplier on the median tag side (px) that sets the maximum "
        f"distance a YOLO box can be from a tag's anchor to be accepted "
        f"(default: {DEFAULT_TAG_SIZE_MULTIPLIER}). Constant cap — does NOT "
        "grow with gap length.",
    )
    p.add_argument(
        "--max-consecutive-misses",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_MISSES,
        metavar="N",
        help=f"Chain breaks after this many consecutive frames where no "
        f"YOLO box is within the search radius (default: "
        f"{DEFAULT_MAX_CONSECUTIVE_MISSES}). Tolerates short bursts of "
        "bad YOLO detection while still cutting the chain when the tag "
        "has truly left.",
    )
    from yoto.constants import (
        DEFAULT_CLF_MAX_ROUNDS as _CLF_MAX_ROUNDS_DEFAULT,
        CLF_LONG_GAPS_SEED_MIN_READS as _CLF_LONG_GAPS_SEED,
        DEFAULT_CLF_LONG_GAPS as _CLF_LONG_GAPS_DEFAULT,
        DEFAULT_CLF_MIN_MARGIN as _CLF_MIN_MARGIN_DEFAULT,
        DEFAULT_CLF_VERIFY as _CLF_VERIFY_DEFAULT,
        DEFAULT_CLF_VERIFY_MAX_HAMMING as _CLF_MAX_HAMMING_DEFAULT,
        DEFAULT_CLF_VERIFY_MIN_RUN as _CLF_MIN_RUN_DEFAULT,
        DEFAULT_CLF_VERIFY_MIN_SUPPORT as _CLF_MIN_SUPPORT_DEFAULT,
        DEFAULT_CLF_VERIFY_WINDOW as _CLF_WINDOW_DEFAULT,
        DEFAULT_FINAL_JUMP_PASS as _FINAL_JUMP_PASS_DEFAULT,
        DEFAULT_MIN_GAP_RECOVERY_FRAMES as _MIN_GAP_RECOVERY_FRAMES_DEFAULT,
        DEFAULT_RECHAIN_AFFECTED_ONLY as _RECHAIN_AFFECTED_ONLY_DEFAULT,
        DEFAULT_RECOVER_LONG_GAPS as _RECOVER_LONG_GAPS_DEFAULT,
    )

    p.add_argument(
        "--rechain-affected-only",
        type=_str_to_bool,
        default=_RECHAIN_AFFECTED_ONLY_DEFAULT,
        metavar="BOOL",
        help=f"In the re-chain pass (step 6c), restrict candidate tags "
        f"to only those whose YOLO fills were pruned in step 6b "
        f"(default: {_RECHAIN_AFFECTED_ONLY_DEFAULT}). False (default) "
        f"lets every tag compete for the freed YOLO boxes.",
    )
    p.add_argument(
        "--clf-verify",
        type=_str_to_bool,
        default=_CLF_VERIFY_DEFAULT,
        metavar="BOOL",
        help=f"Fill gaps through the tracklet registry instead of the "
        f"legacy fill: every chain of YOLO boxes is read by the tag "
        f"classifier, cut where its identity or its trajectory breaks, and "
        f"placed so that no box or animal carries two ids and nothing moves "
        f"faster than an ant.  Pieces may be handed to the tag they read "
        f"as, or dropped.  Needs the _clf_logits.npz sidecar written by "
        f"`detect --tag-classifier`; without it the legacy fill runs "
        f"unchanged (default: {_CLF_VERIFY_DEFAULT}).",
    )
    p.add_argument(
        "--clf-verify-min-run",
        type=int,
        default=_CLF_MIN_RUN_DEFAULT,
        metavar="N",
        help=f"Shortest tracklet --clf-verify will read, in frames.  A "
        f"shorter one gets no verdict and is kept only where it joins its "
        f"tag's verified track (default: {_CLF_MIN_RUN_DEFAULT}).",
    )
    p.add_argument(
        "--clf-verify-max-hamming",
        type=int,
        default=_CLF_MAX_HAMMING_DEFAULT,
        metavar="N",
        help=f"Largest bit disagreement that still counts as agreement.  "
        f"Bounded by the codebook: tag36ARTag's codewords are 12 apart, "
        f"but only 10 across rotations, so 4 is the largest radius that "
        f"cannot reach two codewords at once "
        f"(default: {_CLF_MAX_HAMMING_DEFAULT}).",
    )
    p.add_argument(
        "--clf-verify-min-support",
        type=int,
        default=_CLF_MIN_SUPPORT_DEFAULT,
        metavar="N",
        help=f"Fewest legible boxes a tracklet needs before its verdict is "
        f"acted on (default: {_CLF_MIN_SUPPORT_DEFAULT}).",
    )
    p.add_argument(
        "--clf-min-margin",
        type=float,
        default=_CLF_MIN_MARGIN_DEFAULT,
        metavar="M",
        help=f"Bit-margin floor a frame must clear to contribute to an "
        f"identity read.  The gate is legibility, not presence: a tag only "
        f"reads when it faces the camera, and 98.8%% of AprilTag-decodable "
        f"boxes clear 2.0 against 0.9%% of the rest "
        f"(default: {_CLF_MIN_MARGIN_DEFAULT:g}).",
    )
    p.add_argument(
        "--clf-verify-window",
        type=int,
        default=_CLF_WINDOW_DEFAULT,
        metavar="N",
        help=f"Legible frames pooled per rolling window when reading a "
        f"tracklet.  Smaller localises a switch more tightly; larger "
        f"outvotes more bad reads "
        f"(default: {_CLF_WINDOW_DEFAULT}).",
    )
    p.add_argument(
        "--clf-max-rounds",
        type=int,
        default=_CLF_MAX_ROUNDS_DEFAULT,
        metavar="N",
        help=f"Rounds of read / cut / place / re-chain before --clf-verify "
        f"stops.  Each round only re-chains into holes the last one opened "
        f"(default: {_CLF_MAX_ROUNDS_DEFAULT}).",
    )
    p.add_argument(
        "--clf-long-gaps",
        type=_str_to_bool,
        default=None,
        metavar="BOOL",
        help="Default mode (on unless set False, needs the classifier "
        "sidecar): admit ids decoded too rarely but read as one animal, and, "
        "with --nb-tags and ids still missing, track a tag whose code never "
        "reads under a placeholder id (10000 upward).  "
        "Prototype mode, with --clf-verify: the long-gap stage, for ids the decodes "
        "alone leave missing.  Turns on --clf-seed-min-reads "
        f"{_CLF_LONG_GAPS_SEED} (chains grown from classifier reads inside "
        "long gaps) and --clf-admit-ids (ids decoded too rarely but read as "
        "one animal), then, with --nb-tags and ids still missing, the "
        "unreadable-tag search: a tag YOLO and the classifier see whose code "
        "never reads is tracked under a placeholder id (10000 upward).  "
        "The two flags below override their part "
        f"(prototype default: {_CLF_LONG_GAPS_DEFAULT}).",
    )
    p.add_argument(
        "--clf-seed-min-reads",
        type=int,
        default=None,
        metavar="N",
        help="With --clf-verify: after the decode-seeded rounds, start chains "
        "from free YOLO boxes the classifier legibly reads as a tag missing "
        "at that frame -- this recovers tracking inside long gaps.  Such a "
        "tracklet needs N legible reads for a verdict; 0 turns seeding off "
        f"(default: {_CLF_LONG_GAPS_SEED} with --clf-long-gaps, else 0).",
    )
    p.add_argument(
        "--clf-admit-ids",
        type=_str_to_bool,
        default=None,
        metavar="BOOL",
        help="With --clf-verify: keep a tag decoded too rarely to pass the "
        "detection floor when the classifier reads it as one coherent "
        "animal (at least one decode, many legible reads, never in two "
        "places, never too fast).  With --nb-tags, at most the missing "
        "number are admitted (default: --clf-long-gaps).",
    )
    p.add_argument(
        "--recover-long-gaps",
        type=_str_to_bool,
        default=_RECOVER_LONG_GAPS_DEFAULT,
        metavar="BOOL",
        help=f"Experimental.  After step 7, for each tag with a NaN gap "
        f"longer than --min-gap-recovery-frames, match each gap frame to "
        f"the closest unclaimed YOLO box within median_tag_side * "
        f"--tag-size-multiplier of the gap's leading or trailing anchor "
        f"(anchors are fixed — they don't drift) "
        f"(default: {_RECOVER_LONG_GAPS_DEFAULT}).",
    )
    p.add_argument(
        "--min-gap-recovery-frames",
        type=int,
        default=_MIN_GAP_RECOVERY_FRAMES_DEFAULT,
        metavar="N",
        help=f"Minimum gap length (frames) for --recover-long-gaps to "
        f"fire on a given gap "
        f"(default: {_MIN_GAP_RECOVERY_FRAMES_DEFAULT}).",
    )
    p.add_argument(
        "--final-jump-pass",
        type=_str_to_bool,
        default=_FINAL_JUMP_PASS_DEFAULT,
        metavar="BOOL",
        help=f"Experimental.  Run an extra _delete_jump_blocks round at "
        f"step 9 on the fully-recovered data "
        f"(default: {_FINAL_JUMP_PASS_DEFAULT}).",
    )
    p.add_argument(
        "--debug-snapshots",
        type=_str_to_bool,
        default=False,
        metavar="BOOL",
        help="Debug.  Pickle the frame_data at each major cleaning "
        "checkpoint to "
        "<clean_dir>/<stem>_snapshots/step{6a,6b,6c,6e,7,8}_*.pkl. "
        "Inspect them in a notebook to see exactly what each step "
        "did.  Off by default.",
    )
    from yoto.constants import DEFAULT_TAG_SIZE_MM as _TAG_SIZE_MM_DEFAULT

    p.add_argument(
        "--tag-size",
        type=float,
        default=_TAG_SIZE_MM_DEFAULT,
        metavar="MM",
        help=f"Physical side length of one AprilTag border, in "
        f"millimetres (default: {_TAG_SIZE_MM_DEFAULT}). Used to "
        f"compute a mm_per_px scale from decoded tag corners; stored "
        f"on the clean pkl as the 'yoto_mm_per_px' attr.",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=None,
        metavar="N",
        help="Clean N pickles concurrently in separate worker processes "
        "via GNU parallel (no default — must be set explicitly). Cleaning "
        "is pure CPU/pandas, so workers scale near-linearly across cores.",
    )
    p.set_defaults(func=_run_clean)


def _write_csv(df: pd.DataFrame, path: str) -> None:
    """Write *df* to CSV with a flattened single-row header.

    Drops the per-detection ``corners`` column (each cell is a 4x2
    ndarray that bloats the CSV and dominates write time). The pickle
    keeps it.
    """
    keep = [c for c in df.columns if not (isinstance(c, tuple) and c[1] == "corners")]
    flat = df[keep].reset_index()
    flat.columns = [
        "_".join(str(p) for p in c if p != "") if isinstance(c, tuple) else str(c)
        for c in flat.columns
    ]
    flat.to_csv(path, index=False)


def _clean_mode_conflicts(args: argparse.Namespace) -> list[str]:
    """Flags set to a non-default value that the chosen --clean-mode ignores."""
    from yoto.constants import (
        DEFAULT_MAX_CONSECUTIVE_MISSES,
        DEFAULT_MAX_JUMP_DISTANCE,
        DEFAULT_TAG_SIZE_MULTIPLIER,
        DEFAULT_YOLO_FILL_LIMIT,
    )

    clf_only = [
        ("--clf-verify", bool(args.clf_verify)),
        ("--clf-seed-min-reads", args.clf_seed_min_reads is not None),
        ("--clf-admit-ids", args.clf_admit_ids is not None),
    ]
    if args.clean_mode == "default":
        checks = clf_only + [
            (
                "--tag-size-multiplier",
                args.tag_size_multiplier != DEFAULT_TAG_SIZE_MULTIPLIER,
            ),
            (
                "--max-consecutive-misses",
                args.max_consecutive_misses != DEFAULT_MAX_CONSECUTIVE_MISSES,
            ),
            ("--yolo-fill-limit", args.yolo_fill_limit != DEFAULT_YOLO_FILL_LIMIT),
            ("--max-jump", args.max_jump != DEFAULT_MAX_JUMP_DISTANCE),
            ("--rechain-affected-only", bool(args.rechain_affected_only)),
            ("--recover-long-gaps", bool(args.recover_long_gaps)),
            ("--final-jump-pass", bool(args.final_jump_pass)),
            ("--debug-snapshots", bool(args.debug_snapshots)),
        ]
    elif args.clean_mode == "legacy":
        checks = clf_only + [("--clf-long-gaps", args.clf_long_gaps is not None)]
    else:
        checks = []
    return [flag for flag, is_set in checks if is_set]


def _print_scale(cleaned: pd.DataFrame) -> None:
    _n = cleaned.attrs.get("yoto_scale_sample_count", 0)
    if _n:
        print(
            f"  scale: {cleaned.attrs.get('yoto_mm_per_px', float('nan')):.5f}"
            f" mm/px (median tag side "
            f"{cleaned.attrs.get('yoto_median_tag_side_px', float('nan')):.2f} px,"
            f" n={_n})"
        )


def _clean_one_legacy(
    pkl_path: str,
    frame_data: pd.DataFrame,
    output_path: str,
    undecoded_df: pd.DataFrame | None,
    min_detections: int | None,
    interp_limit: int,
    max_jump: float,
    yolo_fill_limit: int,
    tag_size_multiplier: float,
    max_consecutive_misses: int,
    rechain_affected_only: bool,
    recover_long_gaps: bool,
    min_gap_recovery_frames: int,
    final_jump_pass: bool,
    tag_size_mm: float,
    debug_snapshot_dir: str | None,
    write_csv: bool,
    raw_csv: str | None,
) -> tuple[str, str | None]:
    """--clean-mode legacy: the frozen v1.1.0 clean."""
    from yoto.cleaning_legacy import MIN_DETECTIONS_PER_ID
    from yoto.cleaning_legacy import clean_tracking_data as legacy_clean

    floor = MIN_DETECTIONS_PER_ID if min_detections is None else min_detections
    cleaned, id_list, m = legacy_clean(
        frame_data,
        min_detections=floor,
        interpolation_limit=interp_limit,
        max_jump_distance=max_jump,
        undecoded_df=undecoded_df,
        yolo_fill_limit=yolo_fill_limit,
        tag_size_multiplier=tag_size_multiplier,
        max_consecutive_misses=max_consecutive_misses,
        rechain_affected_only=rechain_affected_only,
        recover_long_gaps=recover_long_gaps,
        min_gap_recovery_frames=min_gap_recovery_frames,
        final_jump_pass=final_jump_pass,
        tag_size_mm=tag_size_mm,
        debug_snapshot_dir=debug_snapshot_dir,
    )
    cleaned.attrs["yoto_clean_mode"] = "legacy"
    cleaned.to_pickle(output_path)
    print(f"Cleaned: {output_path}")
    print("  clean mode: legacy (v1.1.0, frozen)")
    _print_scale(cleaned)
    if write_csv:
        clean_csv = strip_pickle_ext(output_path) + ".csv"
        _write_csv(cleaned, clean_csv)
        print(f"  CSV:   {raw_csv}")
        print(f"  CSV:   {clean_csv}")
    n = int(m["total_samples"])
    print(f"  ids: {len(id_list)} kept (>= {floor} detections)")
    print(
        f"  raw: {m['total_detections']}/{n}"
        f" ({100 * m['total_detections'] / max(n, 1):.1f}%)"
        f"  ->  final: {m['final_count']}/{n}"
        f" ({100 * m['final_count'] / max(n, 1):.1f}%)"
    )
    print(
        f"    errors={m['original_bad_count']} ({m['error_pct']:.2f}%)"
        f" | interp={m['filled_count']}"
        f" | yolo={m['yolo_inferred_count']}/{m['total_gaps']} gaps"
        f" ({m['yolo_inferred_pct_of_gaps']:.1f}%)"
        f" | pruned={m['yolo_pruned_count']}"
        f" | rechained={m['yolo_rechained_count']}"
    )
    return (pkl_path, None)


def _clean_one_default(
    pkl_path: str,
    frame_data: pd.DataFrame,
    output_path: str,
    undecoded_df: pd.DataFrame | None,
    clf_logits: Any,
    clf_codebook: Any,
    min_detections: int | None,
    min_detection_frac: float,
    nb_tags: int | None,
    interp_limit: int,
    clf_min_margin: float,
    clf_long_gaps: bool,
    tag_size_mm: float,
    write_csv: bool,
    raw_csv: str | None,
) -> tuple[str, str | None]:
    """--clean-mode default: :mod:`yoto.cleaning_default`."""
    from yoto.cleaning import coverage_line
    from yoto.cleaning_default import (
        classifier_confidence,
        clean_tracking_data_default,
    )

    confident = None
    source = ""
    if clf_logits is not None and undecoded_df is not None:
        confident, source = classifier_confidence(pkl_path)
    cleaned, _ids, m = clean_tracking_data_default(
        frame_data,
        min_detections=min_detections,
        min_detection_frac=min_detection_frac,
        nb_tags=nb_tags,
        interpolation_limit=interp_limit,
        undecoded_df=undecoded_df,
        clf_logits=clf_logits,
        clf_codebook=clf_codebook,
        clf_confident=confident,
        clf_min_margin=clf_min_margin,
        clf_long_gaps=clf_long_gaps,
        tag_size_mm=tag_size_mm,
    )
    cleaned.to_pickle(output_path)
    print(f"Cleaned: {output_path}")
    if confident is not None:
        clf_txt = (
            f"classifier on (confident >= {confident:.4f}, from "
            f"{os.path.basename(source)}), long gaps "
            + ("on" if cleaned.attrs.get("yoto_clf_long_gaps") else "off")
        )
    else:
        clf_txt = (
            "classifier off (no _clf_logits.npz sidecar or --use-classifier False)"
        )
    print(f"  clean mode: default -- {clf_txt}")
    _print_scale(cleaned)
    if write_csv:
        clean_csv = strip_pickle_ext(output_path) + ".csv"
        _write_csv(cleaned, clean_csv)
        print(f"  CSV:   {raw_csv}")
        print(f"  CSV:   {clean_csv}")
    nb = int(m["nb_tags"])
    adm = cleaned.attrs.get("yoto_clf_admitted_ids") or []
    unread = cleaned.attrs.get("yoto_clf_unreadable_tracks") or []

    def _of(k: int) -> str:
        return f"{k}/{nb}" if nb else f"{k}"

    n1 = int(m["n_decoded_ids"])
    print(f"  [1] ids from decodes: {_of(n1)} (>= {m['min_detections']} detections)")
    if adm:
        shown = ", ".join(
            f"tag {a['tag_id']} ({a['decodes']} decodes, {a['reads']} reads)"
            for a in adm
        )
        print(f"  [2] admitted on classifier reads: {shown}")
    for u in unread:
        print(
            f"  [3] unreadable tag: id {u['tag_id']} -- {u['cells']} cells"
            f" ({100 * u['cover']:.0f}%), never read; bits nearest tag"
            f" {u['nearest_id']} ({u['nearest_hamming']} off)"
        )
    print(f"      -> {_of(int(m['n_kept_ids']))} ids")
    print(
        f"  located/frame: mean {m['occupancy_mean']:.1f}"
        f"  median {m['occupancy_median']:.0f}"
        f"  range {int(m['occupancy_min'])}-{int(m['occupancy_max'])}"
        + (f"  ({100 * m['occupancy_frac']:.0f}% of {nb})" if nb else "")
    )
    print(coverage_line(m))
    print(
        f"    misreads={m['misreads_deleted']}"
        f" | fills={m['yolo_inferred_count']}"
        f" | anchors={m['anchors']} (dropped {m['anchors_dropped']})"
        f" | speed check removed={m['final_check_removed']}"
        f" | look-alike boxes={m['lookalike_boxes']}"
        f" | interp={m['filled_count']}"
        f" | heading for {m['heading_ants']}/{m['n_kept_ids']} ants"
        f" | {m['seconds']:.1f}s"
    )
    return (pkl_path, None)


def _clean_one_pickle(
    pkl_path: str,
    output_path: str | None,
    min_detections: int | None,
    min_detection_frac: float,
    nb_tags: int | None,
    interp_limit: int,
    max_jump: float,
    write_csv: bool = False,
    yolo_fill: bool = True,
    yolo_fill_limit: int | None = None,
    tag_size_multiplier: float | None = None,
    max_consecutive_misses: int | None = None,
    rechain_affected_only: bool | None = None,
    clf_verify: bool | None = None,
    clf_verify_min_run: int | None = None,
    clf_verify_max_hamming: int | None = None,
    clf_verify_min_support: int | None = None,
    clf_min_margin: float | None = None,
    clf_verify_window: int | None = None,
    clf_max_rounds: int | None = None,
    clf_long_gaps: bool | None = None,
    clf_seed_min_reads: int | None = None,
    clf_admit_ids: bool | None = None,
    recover_long_gaps: bool | None = None,
    min_gap_recovery_frames: int | None = None,
    final_jump_pass: bool | None = None,
    tag_size_mm: float | None = None,
    debug_snapshots: bool = False,
    clean_mode: str = "default",
    use_classifier: bool = True,
) -> tuple[str, str | None]:
    """Clean a single pickle. Returns ``(pkl_path, None)`` on success,
    or ``(pkl_path, error_message)`` on failure."""
    import traceback

    from yoto.cleaning import clean_tracking_data, coverage_line
    from yoto.exceptions import EmptyTrackingError
    from yoto.constants import (
        DEFAULT_FINAL_JUMP_PASS,
        DEFAULT_MAX_CONSECUTIVE_MISSES,
        DEFAULT_MIN_GAP_RECOVERY_FRAMES,
        DEFAULT_RECHAIN_AFFECTED_ONLY,
        DEFAULT_RECOVER_LONG_GAPS,
        DEFAULT_TAG_SIZE_MULTIPLIER,
        DEFAULT_TAG_SIZE_MM,
        DEFAULT_YOLO_FILL_LIMIT,
    )

    if yolo_fill_limit is None:
        yolo_fill_limit = DEFAULT_YOLO_FILL_LIMIT
    if tag_size_multiplier is None:
        tag_size_multiplier = DEFAULT_TAG_SIZE_MULTIPLIER
    if max_consecutive_misses is None:
        max_consecutive_misses = DEFAULT_MAX_CONSECUTIVE_MISSES
    if rechain_affected_only is None:
        rechain_affected_only = DEFAULT_RECHAIN_AFFECTED_ONLY
    if clf_verify is None:
        clf_verify = DEFAULT_CLF_VERIFY
    if clf_verify_min_run is None:
        clf_verify_min_run = DEFAULT_CLF_VERIFY_MIN_RUN
    if clf_verify_max_hamming is None:
        clf_verify_max_hamming = DEFAULT_CLF_VERIFY_MAX_HAMMING
    if clf_verify_min_support is None:
        clf_verify_min_support = DEFAULT_CLF_VERIFY_MIN_SUPPORT
    if clf_min_margin is None:
        clf_min_margin = DEFAULT_CLF_MIN_MARGIN
    if clf_verify_window is None:
        clf_verify_window = DEFAULT_CLF_VERIFY_WINDOW
    if clf_max_rounds is None:
        clf_max_rounds = DEFAULT_CLF_MAX_ROUNDS
    default_long_gaps = True if clf_long_gaps is None else bool(clf_long_gaps)
    if clf_long_gaps is None:
        clf_long_gaps = DEFAULT_CLF_LONG_GAPS
    # --clf-long-gaps sets the stage; the two finer flags override their part.
    if clf_seed_min_reads is None:
        clf_seed_min_reads = (
            CLF_LONG_GAPS_SEED_MIN_READS
            if clf_long_gaps
            else DEFAULT_CLF_SEED_MIN_READS
        )
    if clf_admit_ids is None:
        clf_admit_ids = True if clf_long_gaps else DEFAULT_CLF_ADMIT_IDS
    clf_find_unreadable = bool(clf_long_gaps) or DEFAULT_CLF_FIND_UNREADABLE
    if recover_long_gaps is None:
        recover_long_gaps = DEFAULT_RECOVER_LONG_GAPS
    if min_gap_recovery_frames is None:
        min_gap_recovery_frames = DEFAULT_MIN_GAP_RECOVERY_FRAMES
    if final_jump_pass is None:
        final_jump_pass = DEFAULT_FINAL_JUMP_PASS
    if tag_size_mm is None:
        tag_size_mm = DEFAULT_TAG_SIZE_MM

    try:
        frame_data = pd.read_pickle(pkl_path)

        # No detections at all → nothing to clean.  Warn and skip; do not
        # write a clean pickle (matches user expectation that an empty
        # raw pickle short-circuits the whole pipeline).
        if frame_data.empty or frame_data.shape[1] == 0:
            logging.getLogger(__name__).warning(
                "No tag detections in %s — skipping (no clean pickle written).",
                pkl_path,
            )
            return (pkl_path, None)

        # Write the raw CSV *before* clean_tracking_data, which mutates the
        # input frame in place.
        if write_csv:
            raw_csv = strip_pickle_ext(pkl_path) + ".csv"
            _write_csv(frame_data, raw_csv)

        # Auto-discover the YOLO-fill source next to the raw pickle.
        # The _yolo.pkl sidecar is the single source of YOLO boxes; we
        # filter to the undecoded subset (decoded==False) for the fill.
        undecoded_df = None
        clf_logits = None
        clf_codebook = None
        if yolo_fill and is_pickle(pkl_path):
            yolo_path = find_pickle(strip_pickle_ext(pkl_path) + "_yolo")
            if yolo_path is not None:
                yolo_df = pd.read_pickle(yolo_path)
                undecoded_mask = ~yolo_df["decoded"].astype(bool)
                undecoded_df = yolo_df[undecoded_mask].copy()
                print(
                    f"YOLO-fill source: {os.path.basename(yolo_path)} "
                    f"(filtered to {len(undecoded_df)} undecoded boxes)"
                )
                # The logit sidecar covers every YOLO box, so it is sliced
                # with the same mask that produced undecoded_df.
                if clean_mode == "default" and use_classifier:
                    from yoto.tag_decode import load_verification_logits

                    clf_logits, clf_codebook = load_verification_logits(
                        pkl_path, yolo_df, undecoded_mask.to_numpy()
                    )
                elif clf_verify and clean_mode == "prototype":
                    from yoto.tag_decode import load_verification_logits

                    clf_logits, clf_codebook = load_verification_logits(
                        pkl_path, yolo_df, undecoded_mask.to_numpy()
                    )
                    if clf_logits is None:
                        print(
                            "classifier verification requested but "
                            "unavailable — continuing without it"
                        )
            else:
                # Said out loud: without the sidecar clean only interpolates,
                # and a misnamed copy is otherwise easy to miss.
                print(
                    "WARNING: no YOLO-fill source "
                    f"({os.path.basename(strip_pickle_ext(pkl_path))}_yolo"
                    f"{PICKLE_EXT} next to the raw pickle) -- YOLO-fill"
                    + (" and the classifier stages" if clf_verify else "")
                    + " skipped"
                )

        # Resolve output_path up-front so debug snapshots land in the
        # same directory.  When --output is set, the dir is the parent
        # of that path; otherwise it's tracking/clean_data next to the
        # input pickle.
        if output_path is None:
            clean_dir = _tracking_layout(_recording_dir_for_pickle(pkl_path))[
                "clean_data"
            ]
            os.makedirs(clean_dir, exist_ok=True)
            stem = strip_pickle_ext(os.path.basename(pkl_path))
            output_path = os.path.join(clean_dir, f"{stem}_clean{PICKLE_EXT}")

        debug_snapshot_dir: str | None = None
        if debug_snapshots:
            stem = strip_pickle_ext(os.path.basename(output_path))
            debug_snapshot_dir = os.path.join(
                os.path.dirname(output_path), f"{stem}_snapshots"
            )

        if clean_mode == "legacy":
            return _clean_one_legacy(
                pkl_path,
                frame_data,
                output_path,
                undecoded_df,
                min_detections,
                interp_limit,
                max_jump,
                yolo_fill_limit,
                tag_size_multiplier,
                max_consecutive_misses,
                rechain_affected_only,
                recover_long_gaps,
                min_gap_recovery_frames,
                final_jump_pass,
                tag_size_mm,
                debug_snapshot_dir,
                write_csv,
                raw_csv if write_csv else None,
            )
        if clean_mode == "default":
            return _clean_one_default(
                pkl_path,
                frame_data,
                output_path,
                undecoded_df,
                clf_logits,
                clf_codebook,
                min_detections,
                min_detection_frac,
                nb_tags,
                interp_limit,
                clf_min_margin,
                default_long_gaps,
                tag_size_mm,
                write_csv,
                raw_csv if write_csv else None,
            )
        cleaned, _id_list, metrics = clean_tracking_data(
            frame_data,
            min_detections=min_detections,
            min_detection_frac=min_detection_frac,
            nb_tags=nb_tags,
            interpolation_limit=interp_limit,
            max_jump_distance=max_jump,
            undecoded_df=undecoded_df,
            yolo_fill_limit=yolo_fill_limit,
            tag_size_multiplier=tag_size_multiplier,
            max_consecutive_misses=max_consecutive_misses,
            rechain_affected_only=rechain_affected_only,
            clf_logits=clf_logits,
            clf_codebook=clf_codebook,
            clf_verify_min_run=clf_verify_min_run,
            clf_verify_max_hamming=clf_verify_max_hamming,
            clf_verify_min_support=clf_verify_min_support,
            clf_min_margin=clf_min_margin,
            clf_verify_window=clf_verify_window,
            clf_max_rounds=clf_max_rounds,
            clf_seed_min_reads=clf_seed_min_reads,
            clf_admit_ids=clf_admit_ids,
            clf_find_unreadable=clf_find_unreadable,
            recover_long_gaps=recover_long_gaps,
            min_gap_recovery_frames=min_gap_recovery_frames,
            final_jump_pass=final_jump_pass,
            tag_size_mm=tag_size_mm,
            debug_snapshot_dir=debug_snapshot_dir,
        )
        if debug_snapshot_dir is not None:
            print(f"Debug snapshots: {debug_snapshot_dir}")
        cleaned.attrs["yoto_clean_mode"] = "prototype"
        cleaned.to_pickle(output_path)
        print("  clean mode: prototype")
        print(f"Cleaned: {output_path}")
        _mm_per_px = cleaned.attrs.get("yoto_mm_per_px", float("nan"))
        _side_px = cleaned.attrs.get("yoto_median_tag_side_px", float("nan"))
        _n_scale = cleaned.attrs.get("yoto_scale_sample_count", 0)
        if _n_scale:
            print(
                f"  scale: {_mm_per_px:.5f} mm/px "
                f"(median tag side {_side_px:.2f} px, n={_n_scale})"
            )
        if write_csv:
            clean_csv = strip_pickle_ext(output_path) + ".csv"
            _write_csv(cleaned, clean_csv)
            print(f"  CSV:   {raw_csv}")
            print(f"  CSV:   {clean_csv}")
        _nb = int(metrics["nb_tags"])
        _adm = cleaned.attrs.get("yoto_clf_admitted_ids") or []
        _below = cleaned.attrs.get("yoto_below_floor_ids") or []
        _unread = cleaned.attrs.get("yoto_clf_unreadable_tracks") or []
        _long_gaps_on = bool(clf_seed_min_reads or clf_admit_ids)
        # The long-gap stage runs on the classifier; asked for without it, the
        # summary says why nothing happened instead of reporting a search.
        _no_clf = not cleaned.attrs.get("yoto_clf_verify")
        if _nb:

            def _left(n_ids: int) -> str:
                miss = _nb - n_ids
                return f"{miss} missing" if miss > 0 else "all found"

            _n1 = int(metrics["n_decoded_ids"])
            _n2 = _n1 + len(_adm)
            _n3 = int(metrics["n_kept_ids"])
            print(
                f"  [1] main clean:   {_n1}/{_nb} ids from AprilTag decodes"
                f" (>= {metrics['min_detections']} detections) -- {_left(_n1)}"
            )
            if not _long_gaps_on:
                print("  [2] long gaps:    off (--clf-long-gaps)")
            elif _no_clf:
                print(
                    "  [2] long gaps:    not run -- needs the classifier"
                    " (--clf-verify True and the _clf_logits.npz sidecar)"
                )
            elif _n1 >= _nb and not metrics.get("fill_seeds"):
                print("  [2] long gaps:    nothing missing")
            else:
                print(f"  [2] long gaps:    classifier reads, {_left(_n1)}")
                if _adm:
                    _shown = ", ".join(
                        f"tag {a['tag_id']} ({a['decodes']} decodes,"
                        f" {a['reads']} reads)"
                        for a in _adm
                    )
                    print(f"        admitted: {_shown}")
                if metrics.get("fill_seeds"):
                    print(
                        f"        seeds: {metrics['fill_seeds']} ->"
                        f" {metrics['fill_seeded_tracklets_assigned']} tracklets"
                        f" ({metrics['fill_seeded_cells_assigned']} cells)"
                    )
                _tail = ""
                if _n2 < _nb and _below:
                    _tail = (
                        " (best below floor: "
                        + ", ".join(f"tag {i} ({n})" for i, n in _below[: _nb - _n2])
                        + ")"
                    )
                print(f"        -> {_n2}/{_nb} ids -- {_left(_n2)}{_tail}")
            if not clf_find_unreadable:
                print("  [3] last stretch: off (--clf-long-gaps)")
            elif _no_clf:
                print("  [3] last stretch: not run -- needs the classifier")
            elif _n2 >= _nb:
                print("  [3] last stretch: nothing missing")
            else:
                print(f"  [3] last stretch: {_left(_n2)}, unreadable-tag search")
                for u in _unread:
                    print(
                        f"        found: id {u['tag_id']} -- {u['cells']} cells"
                        f" ({100 * u['cover']:.0f}%), f{u['first_frame']}-"
                        f"f{u['last_frame']}, never read; bits nearest tag"
                        f" {u['nearest_id']} ({u['nearest_hamming']} off,"
                        f" next {u['second_hamming']})"
                    )
                if not _unread:
                    print("        none found")
                print(f"        -> {_n3}/{_nb} ids -- {_left(_n3)}")
        else:
            print(
                f"  ids: {metrics['n_kept_ids']}/{metrics['n_input_ids']} kept "
                f"(>= {metrics['min_detections']} detections)"
            )
            if _adm:
                _shown = ", ".join(
                    f"tag {a['tag_id']} ({a['decodes']} decodes, {a['reads']} reads)"
                    for a in _adm
                )
                print(f"    admitted on classifier reads: {_shown}")
        print(
            f"  located/frame: mean {metrics['occupancy_mean']:.1f}"
            f"  median {metrics['occupancy_median']:.0f}"
            f"  range {int(metrics['occupancy_min'])}-"
            f"{int(metrics['occupancy_max'])}"
            + (
                f"  ({100 * metrics['occupancy_frac']:.0f}% of "
                f"{int(metrics['nb_tags'])})"
                if metrics["nb_tags"]
                else ""
            )
        )
        print(coverage_line(metrics))
        print(
            f"    errors={metrics['original_bad_count']} ({metrics['error_pct']:.2f}%)"
            f" | interp={metrics['filled_count']}"
            f" | yolo={metrics['yolo_inferred_count']}/{metrics['total_gaps']} gaps"
            f" ({metrics['yolo_inferred_pct_of_gaps']:.1f}%)"
            f" | pruned={metrics['yolo_pruned_count']}"
            f" | rechained={metrics['yolo_rechained_count']}"
            f" | recovered={metrics['long_gap_recovered_count']}"
            f" | jump_del={metrics['final_jump_deleted_count']}"
            f" | max_move={metrics['max_move_px']:.1f}px"
        )
        if metrics["fill_tracklets_total"]:
            print(
                f"    registry: {metrics['fill_tracklets_assigned']}/"
                f"{metrics['fill_tracklets_total']} tracklets placed"
                f" ({metrics['fill_cells_assigned']} cells,"
                f" {metrics['fill_cells_unverified']} unread)"
                f" | handed over={metrics['clf_cells_reassigned']}"
                f" | cuts: identity={metrics['fill_cuts_classifier']}"
                f" trajectory={metrics['fill_cuts_trajectory']}"
                f" | dropped: same-animal="
                f"{metrics['fill_cells_dropped_same_animal']}"
                f" conflict={metrics['fill_cells_dropped_conflict']}"
                f" decode={metrics['fill_cells_dropped_decode']}"
                f" unjoined={metrics['fill_cells_dropped_continuity']}"
                f" | interp removed: speed={metrics['fill_interp_removed_speed']}"
                f" same-animal={metrics['fill_interp_removed_same_animal']}"
                f" | noted={metrics['clf_candidates']}"
                f" | rounds={metrics['fill_rounds_used']}"
            )
        return (pkl_path, None)
    except EmptyTrackingError as exc:
        # No usable tracks (empty input, or every tag below min_detections).
        # Skip cleanly, same shape as the early empty-pickle short-circuit.
        logging.getLogger(__name__).warning(
            "%s — skipping %s (no clean pickle written).", exc, pkl_path
        )
        return (pkl_path, None)
    except Exception:
        return (pkl_path, traceback.format_exc())


def _run_clean(args: argparse.Namespace) -> None:
    """Execute the clean sub-command."""
    _configure_logging(False)
    args.dataname = _normalize_dataname(args.dataname)

    if args.parallel is not None and args.parallel < 1:
        print("Error: --parallel must be >= 1")
        sys.exit(1)

    conflicts = _clean_mode_conflicts(args)
    if conflicts:
        print(
            f"Error: --clean-mode {args.clean_mode} does not use "
            + ", ".join(conflicts)
            + ".  Drop the flag(s), or pick the mode that uses them "
            "(--clean-mode prototype / legacy)."
        )
        sys.exit(1)
    if args.interp_limit is None:
        args.interp_limit = (
            DEFAULT_MODE_INTERPOLATION_LIMIT
            if args.clean_mode == "default"
            else DEFAULT_INTERPOLATION_LIMIT
        )

    if args.video_nb is not None:
        # Resolve videos in the directory, pick the selected one(s), then
        # look up each raw pickle by --dataname suffix.
        video_paths = _resolve_video_paths(args.input_pkl)
        if not video_paths:
            print(f"No video files found in: {args.input_pkl}")
            sys.exit(1)
        pkl_paths = []
        for selected in _apply_video_nb(video_paths, args.video_nb):
            pkl = _find_pickle_for_video(selected, args.dataname, raw_only=True)
            if pkl is None:
                print(f"No raw pickle found for {selected} (suffix {args.dataname!r})")
                sys.exit(1)
            pkl_paths.append(pkl)
    else:
        pkl_paths = _resolve_pickle_paths(args.input_pkl, args.dataname)

    if not pkl_paths:
        print(f"No raw-detection pickle files found in: {args.input_pkl}")
        sys.exit(1)

    if args.output is not None and len(pkl_paths) > 1:
        print(
            "Error: --output can only be used with a single input pickle. "
            f"Found {len(pkl_paths)} pickles; outputs will be written "
            "next to each input by default."
        )
        sys.exit(1)

    use_parallel = (
        args.parallel is not None and args.parallel > 1 and len(pkl_paths) > 1
    )

    if len(pkl_paths) > 1:
        mode = (
            f"parallel ({args.parallel} GNU parallel workers)"
            if use_parallel
            else "sequentially"
        )
        print(f"Processing {len(pkl_paths)} pickle file(s) {mode}")

    results: list[tuple[str, str | None]] = []
    runtimes: dict[str, float] = {}
    wall_time: float = 0.0

    if use_parallel:
        worker_tmpl = [sys.executable, "-m", "yoto.cli", "clean", "{}"]
        worker_tmpl.extend(["--dataname", args.dataname])
        if args.min_detections is not None:
            worker_tmpl.extend(["--min-detections", str(args.min_detections)])
        worker_tmpl.extend(["--min-detection-frac", str(args.min_detection_frac)])
        if args.nb_tags is not None:
            worker_tmpl.extend(["--nb-tags", str(args.nb_tags)])
        worker_tmpl.extend(["--interp-limit", str(args.interp_limit)])
        worker_tmpl.extend(["--max-jump", str(args.max_jump)])
        if args.csv:
            worker_tmpl.append("--csv")
        worker_tmpl.extend(["--yolo-fill", str(args.yolo_fill)])
        worker_tmpl.extend(["--yolo-fill-limit", str(args.yolo_fill_limit)])
        worker_tmpl.extend(["--tag-size-multiplier", str(args.tag_size_multiplier)])
        worker_tmpl.extend(
            ["--max-consecutive-misses", str(args.max_consecutive_misses)]
        )
        worker_tmpl.extend(["--rechain-affected-only", str(args.rechain_affected_only)])
        worker_tmpl.extend(["--clf-verify", str(args.clf_verify)])
        worker_tmpl.extend(["--clf-verify-min-run", str(args.clf_verify_min_run)])
        worker_tmpl.extend(
            ["--clf-verify-max-hamming", str(args.clf_verify_max_hamming)]
        )
        worker_tmpl.extend(
            ["--clf-verify-min-support", str(args.clf_verify_min_support)]
        )
        worker_tmpl.extend(["--clf-min-margin", str(args.clf_min_margin)])
        worker_tmpl.extend(["--clf-verify-window", str(args.clf_verify_window)])
        worker_tmpl.extend(["--clf-max-rounds", str(args.clf_max_rounds)])
        worker_tmpl.extend(["--clean-mode", args.clean_mode])
        worker_tmpl.extend(["--use-classifier", str(args.use_classifier)])
        if args.clf_long_gaps is not None:
            worker_tmpl.extend(["--clf-long-gaps", str(args.clf_long_gaps)])
        if args.clf_seed_min_reads is not None:
            worker_tmpl.extend(["--clf-seed-min-reads", str(args.clf_seed_min_reads)])
        if args.clf_admit_ids is not None:
            worker_tmpl.extend(["--clf-admit-ids", str(args.clf_admit_ids)])
        worker_tmpl.extend(["--recover-long-gaps", str(args.recover_long_gaps)])
        worker_tmpl.extend(
            ["--min-gap-recovery-frames", str(args.min_gap_recovery_frames)]
        )
        worker_tmpl.extend(["--final-jump-pass", str(args.final_jump_pass)])
        worker_tmpl.extend(["--tag-size", str(args.tag_size)])
        worker_tmpl.extend(["--debug-snapshots", str(args.debug_snapshots)])
        input_root = (
            args.input_pkl
            if os.path.isdir(args.input_pkl)
            else os.path.dirname(os.path.abspath(args.input_pkl))
        )
        results, runtimes, wall_time = _run_parallel_gnu(
            video_paths=pkl_paths,
            worker_tmpl=worker_tmpl,
            jobs=args.parallel,
            input_root=input_root,
            results_root_tmpl=os.path.join("{//}", "..", ".."),
            recording_dir_for=_recording_dir_for_pickle,
        )
    else:
        for idx, pkl in enumerate(pkl_paths, start=1):
            if len(pkl_paths) > 1:
                print(f"\n[{idx}/{len(pkl_paths)}] {pkl}")
            result = _clean_one_pickle(
                pkl_path=pkl,
                output_path=args.output if len(pkl_paths) == 1 else None,
                min_detections=args.min_detections,
                min_detection_frac=args.min_detection_frac,
                nb_tags=args.nb_tags,
                interp_limit=args.interp_limit,
                max_jump=args.max_jump,
                write_csv=args.csv,
                yolo_fill=args.yolo_fill,
                yolo_fill_limit=args.yolo_fill_limit,
                tag_size_multiplier=args.tag_size_multiplier,
                max_consecutive_misses=args.max_consecutive_misses,
                rechain_affected_only=args.rechain_affected_only,
                clf_verify=args.clf_verify,
                clf_verify_min_run=args.clf_verify_min_run,
                clf_verify_max_hamming=args.clf_verify_max_hamming,
                clf_verify_min_support=args.clf_verify_min_support,
                clf_min_margin=args.clf_min_margin,
                clf_verify_window=args.clf_verify_window,
                clf_max_rounds=args.clf_max_rounds,
                clf_long_gaps=args.clf_long_gaps,
                clf_seed_min_reads=args.clf_seed_min_reads,
                clf_admit_ids=args.clf_admit_ids,
                recover_long_gaps=args.recover_long_gaps,
                min_gap_recovery_frames=args.min_gap_recovery_frames,
                final_jump_pass=args.final_jump_pass,
                tag_size_mm=args.tag_size,
                debug_snapshots=args.debug_snapshots,
                clean_mode=args.clean_mode,
                use_classifier=args.use_classifier,
            )
            if result[1] is not None:
                logging.getLogger(__name__).error(
                    "Cleaning failed for %s:\n%s", pkl, result[1]
                )
            results.append(result)

    failures = [(p, e) for p, e in results if e is not None]
    successes = len(results) - len(failures)

    if len(results) > 1 or failures:
        print("")
        print("─" * 60)
        print(f"Summary: {successes} succeeded, {len(failures)} failed")
        print("─" * 60)
        if use_parallel and runtimes:
            total_cpu_time = sum(runtimes.values())
            print(f"Total wall time:     {_format_duration(wall_time)}")
            print(
                f"Sum of worker time:  {_format_duration(total_cpu_time)} "
                f"across {len(pkl_paths)} pickle(s)"
            )
        if failures:
            print("Failed pickles:")
            for path, err in failures:
                summary_line = err.strip().splitlines()[-1] if err else ""
                print(f"  - {path}")
                print(f"      {summary_line}")
            sys.exit(1)


# ---------------------------------------------------------------------------
# Sub-command: render
# ---------------------------------------------------------------------------


def _add_render_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``render`` sub-command."""
    p = subparsers.add_parser(
        "render",
        help="Render tracking overlay video",
    )
    p.add_argument(
        "video_path",
        help="Path to a video file, a directory of videos, "
        "or a directory of recording sub-folders",
    )
    p.add_argument(
        "--dataname",
        default="_apriltagDetect14",
        help="Suffix used to locate the tracking pickle and name the "
        "output video (default: _apriltagDetect14)",
    )
    p.add_argument(
        "--pkl",
        default=None,
        help="Explicit path to pickle file (single-video mode only; "
        "overrides --dataname pickle lookup)",
    )
    p.add_argument(
        "--short",
        action="store_true",
        help="Process only first 2000 frames",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Output resolution scale factor (default: 1.0)",
    )
    p.add_argument(
        "--no-trails",
        action="store_true",
        help="Disable per-tag motion trails in the overlay",
    )
    p.add_argument(
        "--raw",
        action="store_true",
        help="Use the raw (un-interpolated) detection pickle and skip the "
        "cleaning pass. Implies --no-trails since raw data is gap-heavy.",
    )
    p.add_argument(
        "--quads",
        action="store_true",
        help="Overlay undecoded raw quads (white polygons) from the "
        "<stem>_quads.pkl sidecar, for visually verifying which gaps "
        "have a candidate AprilTag quad nearby.",
    )
    p.add_argument(
        "--undecoded",
        action="store_true",
        help="Overlay YOLO boxes (yellow rectangles) that AprilTag "
        "failed to decode, from the <stem>_yolo.pkl sidecar filtered "
        "to decoded==False. Coarser than --quads but more reliable.",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Debug overlay: every YOLO box from <stem>_yolo.pkl coloured "
        "by post-Phase-2 state (green=decoded original, yellow=matched by "
        "YOLO-fill, red=still unrecovered) plus AprilTag decoded quads "
        "(green polygons) for ORIGINAL tags.",
    )
    p.add_argument(
        "--text-scale",
        type=float,
        default=1.0,
        metavar="FACTOR",
        help="Multiplier for label/counter text size (default: 1.0; "
        "use <1 for smaller text, e.g. 0.5)",
    )
    p.add_argument(
        "--codec",
        choices=("auto", "h264", "hevc"),
        default="auto",
        help="Video encoder family (default: auto = hevc_nvenc first, "
        "then h264_nvenc, then libx264). Use 'h264' for smooth VLC "
        "playback; 'hevc' for smaller files.",
    )
    p.add_argument(
        "--highlight-ids",
        nargs="+",
        default=None,
        metavar="IDS",
        help="Tag ID(s) to visually highlight in the overlay. Accepts "
        "space-separated (--highlight-ids 42 87 103), comma-separated "
        "(--highlight-ids 42,87,103), or any mix (--highlight-ids "
        "42,87 103). Highlighted tags get the --highlight-color label "
        "and, when --highlight-bold True, a thicker label stroke.",
    )
    p.add_argument(
        "--highlight-color",
        default="red",
        metavar="NAME_OR_RGB",
        help="Color for highlighted tag labels. Either a named color "
        "(red, green, blue, yellow, cyan, magenta, white, black) or a "
        "comma-separated 'R,G,B' triple in 0-255 (default: red).",
    )
    p.add_argument(
        "--highlight-bold",
        type=_str_to_bool,
        default=True,
        metavar="BOOL",
        help="Draw highlighted tag labels with a thicker stroke "
        "(default: True). Set False to keep normal weight and change "
        "only the color.",
    )
    p.add_argument(
        "--crops",
        action="store_true",
        help="Instead of one overlay video, export one small video per tag, "
        "cropped to the animal and centred on its tag. A clip covers a "
        "contiguous run of tracked frames and stops at the first frame with "
        "no position, so every exported frame holds a real observation. "
        "Clips land in tracking/crop_video/<dataname>/clips/ with an index "
        "in manifest.csv. No overlay is drawn.",
    )
    p.add_argument(
        "--ant-size",
        type=float,
        default=DEFAULT_ANT_SIZE_MM,
        metavar="MM",
        help=f"Body length of the animal in mm, which sets the crop window "
        f"(default: {DEFAULT_ANT_SIZE_MM}). Converted to pixels via the "
        f"'yoto_mm_per_px' scale from 'clean --tag-size', or failing that "
        f"the measured tag side scaled against --tag-size.",
    )
    p.add_argument(
        "--crop-size",
        type=int,
        default=None,
        metavar="PX",
        help="Crop window side in pixels, overriding --ant-size. Rounded up "
        "to an even number. Use when the pickle carries no measured scale.",
    )
    p.add_argument(
        "--crop-min-frames",
        type=int,
        default=DEFAULT_MIN_SEGMENT_FRAMES,
        metavar="N",
        help=f"Drop exported clips shorter than this many frames "
        f"(default: {DEFAULT_MIN_SEGMENT_FRAMES}, one full training window "
        f"for a frame-label model).",
    )
    p.add_argument(
        "--crop-bridge",
        action="store_true",
        help="Keep a clip running across a gap when the tag reappears "
        "well inside the window it was last seen in: the animal "
        "plausibly never left the crop, so the missing centres are "
        "interpolated instead of cutting the clip in two. Off by "
        "default, since the position during the gap is a guess.",
    )
    p.add_argument(
        "--crop-bridge-fraction",
        type=float,
        default=DEFAULT_CROP_BRIDGE_FRACTION,
        metavar="FRAC",
        help=f"How far inside the window a tag must reappear for "
        f"--crop-bridge to join the clip, as a fraction of the window "
        f"(default: {DEFAULT_CROP_BRIDGE_FRACTION} — inside the middle "
        f"three quarters, not at the border). 1.0 accepts a return "
        f"anywhere still in the window.",
    )
    p.add_argument(
        "--crop-tag-ids",
        type=str,
        default=None,
        metavar="IDS",
        help="Export crops for these tag IDs only, comma-separated "
        "(default: every tag in the pickle).",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=None,
        metavar="N",
        help="Render N videos concurrently in separate worker processes "
        "(no default — must be set explicitly)",
    )
    p.add_argument(
        "--video-nb",
        type=int,
        default=None,
        metavar="INDEX",
        help="Render only the video at this 0-based index in the resolved "
        "list (useful for re-running a single failed video)",
    )
    p.set_defaults(func=_run_render)


def _render_single_video(
    vpath: str,
    pkl_override: str | None,
    data_suffix: str,
    scale: float,
    short: bool,
    draw_trails: bool,
    text_scale_factor: float,
    raw: bool,
    codec: str,
    overlay_quads: bool = False,
    overlay_undecoded: bool = False,
    debug: bool = False,
    highlight_ids: set[int] | None = None,
    highlight_color: tuple[int, int, int] = (0, 0, 255),
    highlight_bold: bool = True,
    crops: bool = False,
    ant_size_mm: float = DEFAULT_ANT_SIZE_MM,
    crop_size_px: int | None = None,
    crop_min_frames: int = DEFAULT_MIN_SEGMENT_FRAMES,
    crop_bridge_fraction: float = 0.0,
    crop_tag_ids: set[int] | None = None,
) -> tuple[str, str | None]:
    """Render one video. Returns ``(vpath, None)`` on success, or
    ``(vpath, traceback_text)`` on failure."""
    import traceback

    import numpy as np

    from yoto.cleaning import clean_tracking_data
    from yoto.constants import COL_ASS_TYPE
    from yoto.video import render_overlay_video

    try:
        if pkl_override is not None:
            pkl_path: str | None = pkl_override
        else:
            pkl_path = _find_pickle_for_video(vpath, data_suffix, raw_only=raw)
        if pkl_path is None or not os.path.isfile(pkl_path):
            where = (
                "tracking/raw_data/"
                if raw
                else "tracking/clean_data/ or tracking/raw_data/"
            )
            return (
                vpath,
                f"No pickle found for {vpath} "
                f"(expected under {where} with suffix {data_suffix!r})",
            )

        frame_data = pd.read_pickle(pkl_path)

        from yoto.cleaning import _ensure_wide

        frame_data = _ensure_wide(frame_data)

        # If the pickle was produced by `yoto clean`, it already contains
        # `ass_type` columns; re-running clean_tracking_data on it would
        # duplicate those columns and break .loc indexing.  Detect by
        # column content rather than filename to be robust to renames.
        already_cleaned = COL_ASS_TYPE in frame_data.columns.get_level_values(1)

        if raw:
            cleaned = frame_data
            id_list = np.unique(cleaned.columns.get_level_values(0))
            print(f"Using raw pickle (no interpolation): {os.path.basename(pkl_path)}")
        elif already_cleaned:
            cleaned = frame_data
            id_list = np.unique(cleaned.columns.get_level_values(0))
            print(f"Using pre-cleaned pickle: {os.path.basename(pkl_path)}")
        else:
            cleaned, id_list, metrics = clean_tracking_data(frame_data)
            print(
                f"Data quality ({os.path.basename(pkl_path)}): "
                f"detections={metrics['total_detections']}"
                f"/{metrics['total_samples']} | "
                f"errors={metrics['original_bad_count']} "
                f"({metrics['error_pct']:.2f}%) | "
                f"filled={metrics['filled_count']}/{metrics['total_gaps']} gaps "
                f"({metrics['filled_pct_of_gaps']:.2f}% recovered)"
            )

        if crops:
            from yoto.crops import export_tag_crop_videos

            # One directory per dataname, so two cleanings of the same
            # recording do not interleave their clips in one folder.
            crop_out_dir = _crop_out_dir(vpath, data_suffix)
            manifest = export_tag_crop_videos(
                vpath,
                cleaned,
                id_list,
                crop_out_dir,
                ant_size_mm=ant_size_mm,
                crop_size_px=crop_size_px,
                min_segment_frames=crop_min_frames,
                bridge_fraction=crop_bridge_fraction,
                tag_ids=crop_tag_ids,
            )
            print(f"Crop clips: {os.path.join(crop_out_dir, 'clips')}")
            print(f"Index:      {manifest}")
            return (vpath, None)

        # Place the output under <recording>/tracking/video_output/.
        video_out_dir = _tracking_layout(_recording_dir_for_video(vpath))[
            "video_output"
        ]
        os.makedirs(video_out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(vpath))[0]
        raw_tag = "_raw" if raw else ""
        short_tag = "_short" if short else ""
        debug_tag = "_debug" if debug else ""
        if scale != 1.0:
            out_name = (
                f"{stem}{data_suffix}{raw_tag}{short_tag}{debug_tag}"
                f"_scaled{scale:.2f}.mp4"
            )
        else:
            out_name = f"{stem}{data_suffix}{raw_tag}{short_tag}{debug_tag}.mp4"
        output_path = os.path.join(video_out_dir, out_name)

        quads_data = None
        if overlay_quads:
            quads_path = _find_pickle_for_video(
                vpath, data_suffix + "_quads", raw_only=True
            )
            if quads_path is None or not os.path.isfile(quads_path):
                print(
                    f"WARNING: --quads requested but no _quads.pkl sidecar "
                    f"found for {vpath}; rendering without it."
                )
            else:
                quads_data = pd.read_pickle(quads_path)
                print(f"Overlaying quads from: {quads_path}")

        undecoded_data = None
        if overlay_undecoded:
            # Read _yolo.pkl and filter to undecoded boxes.
            yolo_path_for_und = _find_pickle_for_video(
                vpath, data_suffix + "_yolo", raw_only=True
            )
            if yolo_path_for_und is not None and os.path.isfile(yolo_path_for_und):
                yolo_df = pd.read_pickle(yolo_path_for_und)
                undecoded_data = yolo_df[~yolo_df["decoded"].astype(bool)].copy()
                print(
                    f"Overlaying undecoded boxes from: {yolo_path_for_und} "
                    f"({len(undecoded_data)} rows)"
                )
            else:
                print(
                    f"WARNING: --undecoded requested but no _yolo.pkl "
                    f"sidecar found for {vpath}; rendering without it."
                )

        yolo_data = None
        if debug:
            yolo_path = _find_pickle_for_video(
                vpath, data_suffix + "_yolo", raw_only=True
            )
            if yolo_path is None or not os.path.isfile(yolo_path):
                print(
                    f"WARNING: --debug requested but no _yolo.pkl sidecar "
                    f"found for {vpath}; debug boxes will be skipped "
                    "(quads will still draw if available)."
                )
            else:
                yolo_data = pd.read_pickle(yolo_path)
                print(f"Debug YOLO source: {yolo_path}")

        output = render_overlay_video(
            video_path=vpath,
            frame_data=cleaned,
            id_list=id_list,
            output_path=output_path,
            data_name=data_suffix,
            scale=scale,
            short=short,
            draw_trails=draw_trails,
            text_scale_factor=text_scale_factor,
            codec=codec,
            quads_data=quads_data,
            undecoded_data=undecoded_data,
            debug=debug,
            yolo_data=yolo_data,
            highlight_ids=highlight_ids,
            highlight_color=highlight_color,
            highlight_bold=highlight_bold,
        )
        print(f"Output: {output}")
        return (vpath, None)
    except Exception:
        return (vpath, traceback.format_exc())


def _run_render(args: argparse.Namespace) -> None:
    """Execute the render sub-command."""
    _configure_logging(False)
    args.dataname = _normalize_dataname(args.dataname)

    highlight_color_bgr = _parse_color_bgr(args.highlight_color)
    highlight_ids_list = _parse_id_list(args.highlight_ids)
    highlight_ids_set: set[int] | None = (
        set(highlight_ids_list) if highlight_ids_list else None
    )
    crop_tag_ids_list = _parse_id_list(args.crop_tag_ids)
    crop_tag_ids_set: set[int] | None = (
        set(crop_tag_ids_list) if crop_tag_ids_list else None
    )

    video_paths = _resolve_video_paths(args.video_path)
    if not video_paths:
        print(f"No video files found in: {args.video_path}")
        sys.exit(1)

    if args.video_nb is not None:
        if args.video_nb < 0 or args.video_nb >= len(video_paths):
            print(
                f"Error: --video-nb {args.video_nb} out of range "
                f"(found {len(video_paths)} video(s), valid indices "
                f"0..{len(video_paths) - 1})"
            )
            sys.exit(1)
        selected = video_paths[args.video_nb]
        print(f"Selected video [{args.video_nb}]: {selected}")
        video_paths = [selected]

    if args.pkl is not None and len(video_paths) > 1:
        print(
            "Error: --pkl can only be used with a single input video. "
            f"Found {len(video_paths)} videos; remove --pkl so each pickle "
            "is looked up per-video via --dataname."
        )
        sys.exit(1)

    if args.pkl is None:
        # Render only what has tracking for this dataname, the way clean
        # works from the raw pickles that exist.  A recording is often
        # tracked in part -- a subset of its chunks detected, or a run
        # still going -- and walking every video only to report a missing
        # pickle per video buries the ones that did work.
        tracked = [
            v
            for v in video_paths
            if _find_pickle_for_video(v, args.dataname, raw_only=args.raw) is not None
        ]
        if not tracked:
            where = (
                "tracking/raw_data/"
                if args.raw
                else "tracking/clean_data/ or tracking/raw_data/"
            )
            print(
                f"No video has a pickle with suffix {args.dataname!r} under "
                f"{where} ({len(video_paths)} video(s) checked). Run 'yoto "
                f"detect' and 'yoto clean' first, or check --dataname."
            )
            sys.exit(1)
        if len(tracked) < len(video_paths):
            print(
                f"Skipping {len(video_paths) - len(tracked)} video(s) with no "
                f"{args.dataname!r} pickle"
            )
        video_paths = tracked

    if args.parallel is not None and args.parallel < 1:
        print("Error: --parallel must be >= 1")
        sys.exit(1)

    use_parallel = (
        args.parallel is not None and args.parallel > 1 and len(video_paths) > 1
    )

    if len(video_paths) > 1:
        mode = (
            f"parallel ({args.parallel} GNU parallel workers)"
            if use_parallel
            else "sequentially"
        )
        print(f"Rendering {len(video_paths)} video(s) {mode}")

    results: list[tuple[str, str | None]]
    runtimes: dict[str, float] = {}
    wall_time: float = 0.0
    if use_parallel:
        worker_tmpl = [sys.executable, "-m", "yoto.cli", "render", "{}"]
        worker_tmpl.extend(["--dataname", args.dataname])
        worker_tmpl.extend(["--scale", str(args.scale)])
        worker_tmpl.extend(["--text-scale", str(args.text_scale)])
        worker_tmpl.extend(["--codec", args.codec])
        if args.short:
            worker_tmpl.append("--short")
        if args.no_trails:
            worker_tmpl.append("--no-trails")
        if args.raw:
            worker_tmpl.append("--raw")
        if args.quads:
            worker_tmpl.append("--quads")
        if args.undecoded:
            worker_tmpl.append("--undecoded")
        if args.debug:
            worker_tmpl.append("--debug")
        if highlight_ids_list:
            worker_tmpl.extend(
                ["--highlight-ids", ",".join(str(i) for i in highlight_ids_list)]
            )
        worker_tmpl.extend(["--highlight-color", args.highlight_color])
        worker_tmpl.extend(["--highlight-bold", str(args.highlight_bold)])
        if args.crops:
            worker_tmpl.append("--crops")
            worker_tmpl.extend(["--ant-size", str(args.ant_size)])
            worker_tmpl.extend(["--crop-min-frames", str(args.crop_min_frames)])
            if args.crop_size is not None:
                worker_tmpl.extend(["--crop-size", str(args.crop_size)])
            if args.crop_bridge:
                worker_tmpl.append("--crop-bridge")
                worker_tmpl.extend(
                    ["--crop-bridge-fraction", str(args.crop_bridge_fraction)]
                )
            if crop_tag_ids_set:
                worker_tmpl.extend(
                    [
                        "--crop-tag-ids",
                        ",".join(str(i) for i in sorted(crop_tag_ids_set)),
                    ]
                )
        input_root = (
            args.video_path
            if os.path.isdir(args.video_path)
            else os.path.dirname(os.path.abspath(args.video_path))
        )
        results, runtimes, wall_time = _run_parallel_gnu(
            video_paths=video_paths,
            worker_tmpl=worker_tmpl,
            jobs=args.parallel,
            input_root=input_root,
        )
        if args.crops:
            # Each worker rebuilds the index after writing its own part,
            # so two finishing at once can leave the last rebuild one
            # part short.  One final pass here is authoritative.
            from yoto.crops import rebuild_manifest

            for out_dir in dict.fromkeys(
                _crop_out_dir(v, args.dataname) for v in video_paths
            ):
                if os.path.isdir(out_dir):
                    rebuild_manifest(out_dir)
    else:
        results = []
        for idx, vpath in enumerate(video_paths, start=1):
            if len(video_paths) > 1:
                print(f"\n[{idx}/{len(video_paths)}] {vpath}")
            result = _render_single_video(
                vpath=vpath,
                pkl_override=args.pkl if len(video_paths) == 1 else None,
                data_suffix=args.dataname,
                scale=args.scale,
                short=args.short,
                draw_trails=(not args.no_trails) and (not args.raw),
                text_scale_factor=args.text_scale,
                raw=args.raw,
                codec=args.codec,
                overlay_quads=args.quads,
                overlay_undecoded=args.undecoded,
                debug=args.debug,
                highlight_ids=highlight_ids_set,
                highlight_color=highlight_color_bgr,
                highlight_bold=args.highlight_bold,
                crops=args.crops,
                ant_size_mm=args.ant_size,
                crop_size_px=args.crop_size,
                crop_min_frames=args.crop_min_frames,
                crop_bridge_fraction=(
                    args.crop_bridge_fraction if args.crop_bridge else 0.0
                ),
                crop_tag_ids=crop_tag_ids_set,
            )
            if result[1] is not None:
                logging.getLogger(__name__).error(
                    "Rendering failed for %s:\n%s", vpath, result[1]
                )
            results.append(result)

    failures = [(p, e) for p, e in results if e is not None]
    successes = len(results) - len(failures)

    if len(results) > 1 or failures:
        print("")
        print("─" * 60)
        print(f"Summary: {successes} succeeded, {len(failures)} failed")
        print("─" * 60)

        if use_parallel and runtimes:
            total_cpu_time = sum(runtimes.values())
            print(f"Total wall time:     {_format_duration(wall_time)}")
            print(
                "Per videos time: "
                f"{_format_duration(total_cpu_time / len(video_paths))} "
            )
            print("")
            print("Per-video runtime (longest first):")
            errors = {p: e for p, e in results}
            for vpath, rt in sorted(runtimes.items(), key=lambda x: x[1], reverse=True):
                status = "OK  " if errors.get(vpath) is None else "FAIL"
                name = os.path.basename(vpath)
                print(f"  [{status}] {_format_duration(rt):>12}  {name}")
            print("")

        if failures:
            print("Failed videos (retry individually with --video-nb):")
            for path, err in failures:
                summary_line = err.strip().splitlines()[-1] if err else ""
                print(f"  - {path}")
                print(f"      {summary_line}")
            sys.exit(1)


# ---------------------------------------------------------------------------
# Sub-command: train
# ---------------------------------------------------------------------------


def _add_build_testset_parser(subparsers: argparse._SubParsersAction) -> None:
    from yoto.constants import (
        DEFAULT_BATCH_SIZE,
        DEFAULT_CONF_THRESHOLD,
        DEFAULT_PAD_RATIO,
    )

    p = subparsers.add_parser(
        "build-testset",
        help=(
            "Sample frames from videos, run YOLO, and save composite strips "
            "with ground-truth tag positions for preset optimisation"
        ),
    )
    p.add_argument(
        "videos",
        nargs="+",
        help="One or more video files",
    )
    p.add_argument(
        "--pickles",
        nargs="*",
        default=None,
        help=(
            "YOTO clean pickle per video (must match the resolved video "
            "count). Default: located via --dataname under each recording's "
            "tracking/clean_data/"
        ),
    )
    p.add_argument(
        "--dataname",
        default="_apriltagDetect14",
        help="Suffix used to locate the clean pickle per video, i.e. "
        "tracking/clean_data/<stem><dataname>_clean.pkl "
        "(default: _apriltagDetect14)",
    )
    p.add_argument(
        "--yoloweights",
        default=DEFAULT_WEIGHTS,
        help=f"YOLO weights file used to locate tag regions "
        f"(default: {DEFAULT_WEIGHTS})",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Root testset directory (default: <recording>/tracking/training/"
        "apriltag_testset, or the legacy tracking/apriltag_testset if it exists)",
    )
    p.add_argument(
        "--gt-source",
        choices=["auto", "clean", "yolo"],
        default="auto",
        help="Ground-truth source. 'clean' = decoded clean pickle (needs "
        "detection to already work). 'yolo' = build from the _yolo.pkl "
        "sidecar with NO ground truth (cold-start preset tuning when nothing "
        "decodes). 'auto' (default) = clean pickle if present, else fall back "
        "to the YOLO sidecar.",
    )
    p.add_argument(
        "--sample-per-video",
        type=int,
        default=50,
        help="Frames to sample per video (default: 50)",
    )
    p.add_argument(
        "--top-n",
        type=int,
        default=1000,
        help="Pool size ranked by tag visibility (default: 1000)",
    )
    p.add_argument(
        "--min-detection-frac",
        type=float,
        default=0.8,
        help=(
            "Minimum fraction of known tags visible for a frame to enter "
            "the pool (default: 0.8)"
        ),
    )
    p.add_argument(
        "--pad-ratio",
        type=float,
        default=DEFAULT_PAD_RATIO,
        help=(
            "Per-axis crop padding — must match yoto detect "
            f"(default: {DEFAULT_PAD_RATIO})"
        ),
    )
    p.add_argument(
        "--conf-thresh",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help=f"YOLO confidence threshold (default: {DEFAULT_CONF_THRESHOLD})",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"YOLO inference batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if a manifest already exists for this video",
    )
    p.add_argument(
        "--sample-strategy",
        choices=["top", "uniform", "mixed"],
        default="mixed",
        help=(
            "Frame sampling strategy: 'top' = highest-visibility only (biased easy), "
            "'uniform' = evenly spaced across the full video, "
            "'mixed' = half top + half uniform (default)"
        ),
    )
    p.add_argument(
        "--video-nb",
        type=str,
        default=None,
        metavar="SPEC",
        help="Process only the video(s) at these 0-based indices in the "
        "resolved list. Accepts a single index, a comma list, and/or "
        "inclusive ranges: e.g. '3', '0,2,5', '0-9'.",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=None,
        metavar="N",
        help="Run N videos concurrently via GNU parallel. Each worker runs "
        "YOLO on the GPU, so high N may contend on VRAM. Cannot be combined "
        "with explicit --pickles.",
    )
    p.set_defaults(func=_run_build_testset)


def _run_build_testset(args: argparse.Namespace) -> None:
    from pathlib import Path

    from yoto.tuning import build_testset

    dataname = _normalize_dataname(args.dataname)

    # Expand any directories in the positional args to actual video files,
    # matching how detect/clean/render accept a recording folder.
    videos: list[str] = []
    for item in args.videos:
        videos.extend(_resolve_video_paths(item))
    if not videos:
        raise SystemExit(f"No video files found in: {', '.join(args.videos)}")

    pickles = args.pickles

    if pickles is not None and len(pickles) != len(videos):
        raise SystemExit(
            f"--pickles count ({len(pickles)}) must match the resolved "
            f"video count ({len(videos)})"
        )

    # --video-nb selects a subset of the videos, and must be applied BEFORE
    # the ground-truth lookup below: that lookup fails the whole command on
    # the first video with no pickle, so filtering afterwards would refuse a
    # selection whose own pickles are all present.  --pickles counts against
    # the full resolved list (checked above), so slice it by the same indices
    # to keep each video paired with its own pickle.
    if args.video_nb is not None:
        try:
            indices = _parse_index_spec(args.video_nb, len(videos))
        except ValueError as exc:
            raise SystemExit(f"Error: {exc}")
        videos = [videos[i] for i in indices]
        if pickles is not None:
            pickles = [pickles[i] for i in indices]
        print(
            f"Selected {len(videos)} video(s) by --video-nb "
            f"{args.video_nb!r}: indices {indices}"
        )

    # gt_modes[i] is "clean" or "yolo" — how build_testset should read pickles[i].
    gt_modes: list[str] = []
    if pickles is not None:
        # Explicit pickles are always treated as decoded clean pickles.
        gt_modes = ["clean"] * len(pickles)
    else:
        pickles = []
        for v in videos:
            stem = Path(v).with_suffix("").name
            layout = _tracking_layout(_recording_dir_for_video(v))
            clean_found = find_pickle(
                str(Path(layout["clean_data"]) / f"{stem}{dataname}_clean")
            )
            sidecar_found = find_pickle(
                str(Path(layout["raw_data"]) / f"{stem}{dataname}_yolo")
            )
            # Fall back to the compressed name purely for error messages.
            clean = (
                Path(clean_found)
                if clean_found
                else Path(layout["clean_data"]) / f"{stem}{dataname}_clean{PICKLE_EXT}"
            )
            sidecar = (
                Path(sidecar_found)
                if sidecar_found
                else Path(layout["raw_data"]) / f"{stem}{dataname}_yolo{PICKLE_EXT}"
            )

            if args.gt_source == "clean":
                if clean_found is None:
                    raise SystemExit(
                        f"Cannot find clean pickle for {v}: tried {clean} "
                        f"(check --dataname, currently {dataname!r})"
                    )
                pickles.append(str(clean))
                gt_modes.append("clean")
            elif args.gt_source == "yolo":
                if sidecar_found is None:
                    raise SystemExit(
                        f"Cannot find YOLO sidecar for {v}: tried {sidecar} "
                        f"(run 'yoto detect' first; check --dataname, "
                        f"currently {dataname!r})"
                    )
                pickles.append(str(sidecar))
                gt_modes.append("yolo")
            else:  # auto: clean pickle if present, else YOLO sidecar
                if clean_found is not None:
                    pickles.append(str(clean))
                    gt_modes.append("clean")
                elif sidecar_found is not None:
                    pickles.append(str(sidecar))
                    gt_modes.append("yolo")
                else:
                    raise SystemExit(
                        f"No ground truth for {v}: found neither clean pickle "
                        f"({clean}) nor YOLO sidecar ({sidecar}). Run "
                        f"'yoto detect' first (check --dataname, currently "
                        f"{dataname!r})."
                    )

    if "yolo" in gt_modes:
        n_yolo = gt_modes.count("yolo")
        print(
            "\n" + "!" * 64 + f"\n!!  YOLO MODE for {n_yolo}/{len(gt_modes)} video(s): "
            "building testset from\n"
            "!!  YOLO boxes with NO GROUND TRUTH (nothing has decoded yet).\n"
            "!!  optimize-preset will target raw decode YIELD, not accuracy.\n"
            + "!" * 64
            + "\n"
        )

    if args.parallel is not None and args.parallel < 1:
        raise SystemExit("Error: --parallel must be >= 1")

    out_dir = args.out_dir or _default_testset_dir(str(Path(videos[0]).parent))

    use_parallel = args.parallel is not None and args.parallel > 1 and len(videos) > 1
    if use_parallel and args.pickles is not None:
        raise SystemExit(
            "--parallel cannot be combined with explicit --pickles; omit "
            "--pickles so each worker resolves its own via --dataname."
        )

    if use_parallel:
        worker_tmpl = [
            sys.executable,
            "-m",
            "yoto.cli",
            "train",
            "build-testset",
            "{}",
            "--yoloweights",
            args.yoloweights,
            "--dataname",
            dataname,
            "--out-dir",
            out_dir,
            "--sample-per-video",
            str(args.sample_per_video),
            "--top-n",
            str(args.top_n),
            "--min-detection-frac",
            str(args.min_detection_frac),
            "--pad-ratio",
            str(args.pad_ratio),
            "--conf-thresh",
            str(args.conf_thresh),
            "--batch-size",
            str(args.batch_size),
            "--sample-strategy",
            args.sample_strategy,
            "--gt-source",
            args.gt_source,
        ]
        if args.force:
            worker_tmpl.append("--force")
        input_root = os.path.dirname(os.path.abspath(videos[0]))
        print(
            f"Processing {len(videos)} video(s) parallel "
            f"({args.parallel} GNU parallel workers)"
        )
        results, runtimes, wall_time = _run_parallel_gnu(
            video_paths=videos,
            worker_tmpl=worker_tmpl,
            jobs=args.parallel,
            input_root=input_root,
        )
        failures = [(p, e) for p, e in results if e is not None]
        print("")
        print("─" * 60)
        print(
            f"Summary: {len(results) - len(failures)} succeeded, "
            f"{len(failures)} failed"
        )
        print("─" * 60)
        if runtimes:
            print(f"Total wall time:    {_format_duration(wall_time)}")
            print(
                f"Sum of worker time: {_format_duration(sum(runtimes.values()))} "
                f"across {len(videos)} video(s)"
            )
        if failures:
            print("Failed videos (retry with --video-nb <index>):")
            for path, err in failures:
                tail = err.strip().splitlines()[-1] if err else ""
                print(f"  - {path}")
                print(f"      {tail}")
            sys.exit(1)
    else:
        for i, (vid, pkl, mode) in enumerate(zip(videos, pickles, gt_modes)):
            print(f"\n{'='*60}")
            print(f"Video {i+1}/{len(videos)}: {vid}  [gt-source: {mode}]")
            build_testset(
                vid,
                pkl,
                out_dir,
                args.yoloweights,
                sample_per_video=args.sample_per_video,
                top_n=args.top_n,
                min_detection_frac=args.min_detection_frac,
                pad_ratio=args.pad_ratio,
                conf_threshold=args.conf_thresh,
                batch_size=args.batch_size,
                force=args.force,
                sample_strategy=args.sample_strategy,
                gt_source=mode,
            )

    from pathlib import Path as _Path
    import json as _json

    all_manifests = sorted(_Path(out_dir).glob("*/manifest.json"))
    total_composites = total_crops = 0
    for mp in all_manifests:
        with open(mp) as f:
            doc = _json.load(f)
        total_composites += len(doc["frames"])
        total_crops += sum(len(e["crops"]) for e in doc["frames"])
    print(f"\n{'='*60}")
    print(f"GLOBAL SUMMARY ({len(all_manifests)} videos in {out_dir})")
    print(f"{'='*60}")
    print(f"Total video folders:  {len(all_manifests)}")
    print(f"Total composites:     {total_composites}")
    print(f"Total crops:          {total_crops}")


def _default_testset_dir(recording_dir: str) -> str:
    """Default testset directory for a recording, under ``tracking/training/``.

    All ``yoto train`` tools share the ``tracking/training/`` base.  Testsets
    built before that move live at the legacy ``tracking/apriltag_testset``;
    when such a directory already exists it keeps being used, so an existing
    testset is never split across two locations.
    """
    base = os.path.join(recording_dir, TRACKING_DIR)
    legacy = os.path.join(base, TESTSET_SUBDIR)
    if os.path.isdir(legacy):
        return legacy
    return os.path.join(base, TRAINING_SUBDIR, TESTSET_SUBDIR)


def _resolve_testset_dir(path: str | None) -> str:
    """Resolve *path* to a testset directory (``*/manifest.json`` inside).

    *path* may be the testset dir itself, a recording folder (uses its
    ``tracking/training/apriltag_testset``, or the legacy
    ``tracking/apriltag_testset`` when that is what exists), or ``None``
    (the current directory).  Returns the best candidate; the caller checks
    it actually has manifests.
    """
    base = path or "."
    if glob.glob(os.path.join(base, "*", "manifest.json")):
        return base
    return _default_testset_dir(base)


def _add_subsample_testset_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "subsample-testset",
        help=(
            "Pick a compact, ID-diverse subset of a testset (greedy set "
            "cover weighted by tag difficulty) for faster optimize-preset runs"
        ),
    )
    p.add_argument(
        "recording",
        nargs="?",
        default=None,
        help="Recording folder (uses its tracking/training/apriltag_testset) or a "
        "testset directory directly. Defaults to the current directory.",
    )
    p.add_argument(
        "--testset-dir",
        default=None,
        help="Explicit testset directory (overrides the positional lookup)",
    )
    p.add_argument(
        "--target",
        type=int,
        default=50,
        metavar="N",
        help="Target number of composites to keep (default: 50)",
    )
    p.add_argument(
        "--min-appearances",
        type=int,
        default=3,
        metavar="N",
        help="Cover each tag ID at least N times (default: 3)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output manifest path (default: <testset-dir>/subset_manifest.json)",
    )
    p.set_defaults(func=_run_subsample_testset)


def _run_subsample_testset(args: argparse.Namespace) -> None:
    from yoto.tuning import subsample_testset

    testset_dir = args.testset_dir or _resolve_testset_dir(args.recording)
    if not glob.glob(os.path.join(testset_dir, "*", "manifest.json")):
        raise SystemExit(
            f"No testset manifests found under {testset_dir}/*/manifest.json. "
            "Run 'yoto train build-testset' first, or pass --testset-dir."
        )
    print(f"Testset: {testset_dir}")
    subsample_testset(
        testset_dir,
        target=args.target,
        min_appearances=args.min_appearances,
        output=args.output,
    )


def _add_compare_presets_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "compare-presets",
        help=(
            "Compare AprilTag preset JSON(s) against each other and/or the "
            "yoto detect defaults, as a parameter diff table"
        ),
    )
    p.add_argument(
        "presets",
        nargs="+",
        help="Preset JSON path(s) or built-in preset name(s) to compare "
        "(e.g. a best_params_*.json from optimize-preset)",
    )
    p.add_argument(
        "--pipeline",
        choices=["fast", "simple"],
        default="fast",
        help="Base defaults for the 'default' column; yoto detect uses "
        "'fast' by default (default: fast)",
    )
    p.add_argument(
        "--no-default",
        action="store_true",
        help="Omit the yoto detect default column",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Show every parameter, not just rows that differ",
    )
    p.add_argument(
        "--raw",
        action="store_true",
        help="Show only the values present in each JSON (unmerged); by "
        "default presets are merged onto the pipeline defaults so each "
        "column shows the params yoto detect would actually use",
    )
    p.add_argument(
        "--testset-dir",
        default=None,
        help="Testset directory (built by build-testset) to also compare "
        "decode performance on. Auto-detected from the preset path when a "
        "preset lives inside a testset dir (e.g. a best_params_*.json).",
    )
    p.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip the on-dataset performance comparison (params table only)",
    )
    p.set_defaults(func=_run_compare_presets)


def _run_compare_presets(args: argparse.Namespace) -> None:
    from yoto.apriltag_presets import load_preset, resolve_preset
    from yoto.detection import (
        _build_apriltag_params_fast,
        _build_apriltag_params_simple,
    )

    base = (
        _build_apriltag_params_fast()
        if args.pipeline == "fast"
        else _build_apriltag_params_simple()
    )

    # Each column: (label, values_dict, keys_set_explicitly_in_source).
    columns: list[tuple[str, dict, set]] = []
    if not args.no_default:
        columns.append((f"default[{args.pipeline}]", dict(base), set()))
    for src in args.presets:
        try:
            raw = load_preset(src)
            label = os.path.splitext(os.path.basename(resolve_preset(src)))[0]
        except FileNotFoundError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        eff = raw if args.raw else {**base, **raw}
        columns.append((label, eff, set(raw)))

    def fmt(v: Any) -> str:
        if v is None:
            return ""
        return f"{v:g}" if isinstance(v, float) else str(v)

    # Skip underscore-prefixed metadata keys (e.g. "_description").
    keys = sorted({k for _, d, _ in columns for k in d if not k.startswith("_")})
    rows: list[tuple[str, list[str], bool]] = []
    for k in keys:
        cells = [fmt(d.get(k)) for _, d, _ in columns]
        differ = len(set(cells)) > 1
        if differ or args.all:
            marked = [
                cell + ("*" if k in rawset else "")
                for (_, _, rawset), cell in zip(columns, cells)
            ]
            rows.append((k, marked, differ))

    if not rows:
        print("No parameters." if args.all else "No differing parameters.")
        return

    labels = [lab for lab, _, _ in columns]
    key_w = max([len("parameter")] + [len(r[0]) for r in rows])
    col_w = [
        max([len(labels[i])] + [len(r[1][i]) for r in rows]) for i in range(len(labels))
    ]
    header = (
        "  "
        + "parameter".ljust(key_w)
        + "  "
        + "  ".join(labels[i].ljust(col_w[i]) for i in range(len(labels)))
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for k, marked, differ in rows:
        prefix = "> " if differ else "  "
        print(
            prefix
            + k.ljust(key_w)
            + "  "
            + "  ".join(marked[i].ljust(col_w[i]) for i in range(len(labels)))
        )
    print("")
    print("  (leading > = differs across columns;  trailing * = set explicitly)")

    # On-dataset performance comparison.
    if args.no_eval:
        return
    testset_dir = args.testset_dir
    if testset_dir is None:
        for src in args.presets:
            try:
                cand = os.path.dirname(os.path.abspath(resolve_preset(src)))
            except FileNotFoundError:
                continue
            if glob.glob(os.path.join(cand, "*", "manifest.json")):
                testset_dir = cand
                break
    if testset_dir is None:
        print(
            "\n  (pass --testset-dir to also compare decode performance "
            "on the dataset)"
        )
        return

    from yoto.tuning.optimize import _evaluate, load_manifests

    print(f"\nEvaluating on testset: {testset_dir}")
    entries, valid_ids, _, detected_family, yield_mode = load_manifests(testset_dir)
    family = detected_family or "tag36ARTag"
    print(f"  {len(entries)} composites, {len(valid_ids)} IDs, family={family}")
    if yield_mode:
        print(
            "  [YOLO MODE] no ground truth — 'recall' below is decode YIELD "
            "(fraction of YOLO boxes that decode), not accuracy."
        )
    print("")

    metric_cols = []
    for lab, eff, _ in columns:
        m = _evaluate(entries, valid_ids, eff, eff, family, yield_mode=yield_mode)
        metric_cols.append((lab, m))

    metric_rows = [
        ("recall", lambda m: f"{m.get('individual_recall', 0.0):.4f}", "max"),
        ("detection_rate", lambda m: f"{m.get('detection_rate', 0.0):.4f}", "max"),
        ("fp_rate", lambda m: f"{m.get('false_positive_rate', 0.0):.4f}", "min"),
        (
            "found/total",
            lambda m: f"{m.get('individual_found', 0)}/{m.get('total_gt_ids', 0)}",
            None,
        ),
        ("avg_ms/comp", lambda m: f"{m.get('avg_total_ms', 0.0):.1f}", "min"),
    ]
    mkey_w = max([len("metric")] + [len(r[0]) for r in metric_rows])
    mcol_w = [
        max([len(lab)] + [len(f(m)) for _, f, _ in metric_rows])
        for lab, m in metric_cols
    ]
    mheader = (
        "  "
        + "metric".ljust(mkey_w)
        + "  "
        + "  ".join(metric_cols[i][0].ljust(mcol_w[i]) for i in range(len(metric_cols)))
    )
    print(mheader)
    print("  " + "-" * (len(mheader) - 2))
    for name, f, better in metric_rows:
        vals = [f(m) for _, m in metric_cols]
        best_i = -1
        if better and len(metric_cols) > 1:
            nums = [float(v) for v in vals]
            best_i = nums.index(max(nums) if better == "max" else min(nums))
        cells = [(v + " *" if i == best_i else v) for i, v in enumerate(vals)]
        cw = [max(mcol_w[i], len(cells[i])) for i in range(len(cells))]
        print(
            "  "
            + name.ljust(mkey_w)
            + "  "
            + "  ".join(cells[i].ljust(cw[i]) for i in range(len(cells)))
        )
    print("")
    print("  (* = best column for that metric)")


def _add_optimize_preset_parser(subparsers: argparse._SubParsersAction) -> None:
    from yoto.constants import DEFAULT_TAG_FAMILY

    p = subparsers.add_parser(
        "optimize-preset",
        help=(
            "Run Optuna to find the best AprilTag preprocessing preset. "
            "Accepts a testset built with build-testset, OR a single image / "
            "folder of images (manifest-free, maximises distinct decodes)"
        ),
    )
    p.add_argument(
        "--testset-dir",
        required=True,
        help="Testset directory built by build-testset, OR an image file / "
        "folder of images (no manifests) to optimise a preset directly on "
        "those images with no ground truth",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Where to write best_params_<study-name>.json (default: --testset-dir)",
    )
    p.add_argument(
        "--search-space",
        choices=["apriltag-only", "minimal", "standard-lite", "standard", "full"],
        default="standard",
        help=(
            "Parameter search space: apriltag-only (the 5 AprilTag detector "
            "params on the raw crop, no image enhancement -- like detect "
            "--no-yolo but still on crops), minimal (decoder + upscale + "
            "contrast, no cv2), standard-lite (+ cv2/unsharp, no "
            "tone-map/wiener; can reproduce the detect default), standard "
            "(+ tone-map/wiener), full (+ invert/bilateral/median/gamma/"
            "adaptive). Default: standard"
        ),
    )
    p.add_argument(
        "--n-trials",
        type=int,
        default=500,
        help="Total Optuna trials (default: 500)",
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help=(
            "Number of parallel workers (default: 1). "
            "With n_jobs > 1, spawns real OS processes sharing a SQLite study — "
            "a DB is auto-created next to the testset unless --storage is given."
        ),
    )
    p.add_argument(
        "--tag-family",
        default=DEFAULT_TAG_FAMILY,
        help=f"AprilTag family string (default: {DEFAULT_TAG_FAMILY})",
    )
    p.add_argument(
        "--study-name",
        default="yoto_preset",
        help=(
            "Optuna study name, also used in the output filename "
            "(default: yoto_preset)"
        ),
    )
    p.add_argument(
        "--storage",
        default=None,
        help="Optuna storage URI for persistent studies, e.g. sqlite:///study.db",
    )
    p.add_argument(
        "--seed-params",
        default=None,
        help="JSON preset file to enqueue as the first trial",
    )
    p.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Limit evaluation to the first N composites (for quick tests)",
    )
    p.add_argument(
        "--subset-manifest",
        default=None,
        help="Path to a subset_manifest.json from 'yoto train "
        "subsample-testset'; evaluates exactly those composites "
        "(takes precedence over --subset)",
    )
    p.add_argument(
        "--pruner-startup-trials",
        type=int,
        default=40,
        help="Trials before the MedianPruner activates (default: 40)",
    )
    p.add_argument(
        "--pruner-warmup-steps",
        type=int,
        default=200,
        help="Composites evaluated before pruning within a trial (default: 200)",
    )
    p.add_argument(
        "--prune-eval-interval",
        type=int,
        default=50,
        help="Report interim score to pruner every N composites (default: 50)",
    )
    p.add_argument(
        "--speed-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for speed penalty in the score. 0 = recall-only; "
            "set > 0 once recall exceeds --speed-floor-recall (default: 0.0)"
        ),
    )
    p.add_argument(
        "--speed-floor-recall",
        type=float,
        default=0.05,
        help="Recall threshold below which speed penalty is suppressed (default: 0.05)",
    )
    p.add_argument(
        "--synthetic-blur",
        action="store_true",
        help=(
            "Apply disk-kernel blur before preprocessing "
            "(brightfield-style augmentation)"
        ),
    )
    p.add_argument(
        "--max-tag-id",
        type=int,
        default=9999,
        help=(
            "Drop decoded IDs above this value (e.g. 512 for tagBCH64). "
            "Default: 9999 (no cap)"
        ),
    )
    p.add_argument(
        "--silence-ids",
        default=None,
        help="Comma-separated tag IDs to unconditionally discard (e.g. 341)",
    )
    p.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip end-of-run visualisation",
    )
    p.add_argument(
        "--viz-samples",
        type=int,
        default=8,
        help="Number of composites to visualise (default: 8)",
    )
    p.add_argument(
        "--viz-dir",
        default=None,
        help="Where to write viz PNGs (default: <testset-dir>/viz_<study-name>/)",
    )
    p.add_argument(
        "--export-trial",
        type=int,
        default=None,
        metavar="N",
        help="Don't optimize — build a preset JSON from trial N of an "
        "existing trials_<study-name>.csv and exit. Reads "
        "<out-dir-or-testset-dir>/trials_<study-name>.csv unless "
        "--trials-csv is given.",
    )
    p.add_argument(
        "--trials-csv",
        default=None,
        help="Explicit trials CSV to read for --export-trial",
    )
    p.add_argument(
        "-o",
        "--out",
        default=None,
        help="Output preset path for --export-trial "
        "(default: <dir>/preset_trial<N>_<study-name>.json)",
    )
    p.set_defaults(func=_run_optimize_preset)


def _run_optimize_preset_parallel(
    args: argparse.Namespace, storage: str, silence_ids: frozenset[int]
) -> None:
    """Spawn n_jobs-1 background workers + run the main worker in-process."""
    import subprocess

    from yoto.tuning import optimize_preset

    n_jobs = args.n_jobs
    per_worker = args.n_trials // n_jobs
    main_trials = args.n_trials - per_worker * (n_jobs - 1)

    out_dir = args.out_dir or args.testset_dir
    os.makedirs(out_dir, exist_ok=True)
    log_dir = os.path.join(out_dir, f"worker_logs_{args.study_name}")
    os.makedirs(log_dir, exist_ok=True)

    # Build the base subprocess command (background workers: no-viz, n_jobs=1)
    base_cmd = [
        sys.executable,
        "-m",
        "yoto.cli",
        "train",
        "optimize-preset",
        "--testset-dir",
        args.testset_dir,
        "--n-trials",
        str(per_worker),
        "--n-jobs",
        "1",
        "--search-space",
        args.search_space,
        "--tag-family",
        args.tag_family,
        "--study-name",
        args.study_name,
        "--storage",
        storage,
        "--pruner-startup-trials",
        str(args.pruner_startup_trials),
        "--pruner-warmup-steps",
        str(args.pruner_warmup_steps),
        "--prune-eval-interval",
        str(args.prune_eval_interval),
        "--speed-weight",
        str(args.speed_weight),
        "--speed-floor-recall",
        str(args.speed_floor_recall),
        "--max-tag-id",
        str(args.max_tag_id),
        "--no-viz",
    ]
    if args.out_dir:
        base_cmd += ["--out-dir", args.out_dir]
    if args.subset is not None:
        base_cmd += ["--subset", str(args.subset)]
    if args.subset_manifest:
        base_cmd += ["--subset-manifest", args.subset_manifest]
    if args.synthetic_blur:
        base_cmd.append("--synthetic-blur")
    if args.silence_ids:
        base_cmd += ["--silence-ids", args.silence_ids]
    # seed_params only on main worker (first trial, not duplicated across workers)

    procs: list[tuple[subprocess.Popen[bytes], str]] = []
    for i in range(n_jobs - 1):
        log_path = os.path.join(log_dir, f"worker_{i + 1}.log")
        log_fh = open(log_path, "wb")
        p = subprocess.Popen(base_cmd, stdout=log_fh, stderr=log_fh)
        procs.append((p, log_path))

    print(
        f"  {n_jobs - 1} background worker(s) started "
        f"({per_worker} trials each) — logs: {log_dir}"
    )
    print(f"  Main worker running {main_trials} trials with live display...\n")

    optimize_preset(
        args.testset_dir,
        out_dir=args.out_dir,
        search_space=args.search_space,
        n_trials=main_trials,
        n_jobs=1,
        tag_family=args.tag_family,
        study_name=args.study_name,
        storage=storage,
        seed_params=args.seed_params,
        subset=args.subset,
        subset_manifest=args.subset_manifest,
        pruner_startup_trials=args.pruner_startup_trials,
        pruner_warmup_steps=args.pruner_warmup_steps,
        prune_eval_interval=args.prune_eval_interval,
        speed_weight=args.speed_weight,
        speed_floor_recall=args.speed_floor_recall,
        synthetic_blur=args.synthetic_blur,
        max_tag_id=args.max_tag_id,
        silence_ids=silence_ids,
        no_viz=True,
        viz_samples=args.viz_samples,
        viz_dir=args.viz_dir,
    )

    print(f"\n  Main worker done. Waiting for {n_jobs - 1} background worker(s)...")
    failed = []
    for i, (p, log_path) in enumerate(procs):
        p.wait()
        if p.returncode != 0:
            failed.append((i + 1, log_path))

    if failed:
        for idx, log_path in failed:
            print(f"  [WARN] Worker {idx} exited non-zero — see {log_path}")

    print(f"  All {n_jobs} workers done. Running final output + viz...")

    # Re-run with 0 new trials just to write the consolidated output and viz.
    optimize_preset(
        args.testset_dir,
        out_dir=args.out_dir,
        search_space=args.search_space,
        n_trials=0,
        n_jobs=1,
        tag_family=args.tag_family,
        study_name=args.study_name,
        storage=storage,
        seed_params=None,
        subset=args.subset,
        subset_manifest=args.subset_manifest,
        pruner_startup_trials=args.pruner_startup_trials,
        pruner_warmup_steps=args.pruner_warmup_steps,
        prune_eval_interval=args.prune_eval_interval,
        speed_weight=args.speed_weight,
        speed_floor_recall=args.speed_floor_recall,
        synthetic_blur=args.synthetic_blur,
        max_tag_id=args.max_tag_id,
        silence_ids=silence_ids,
        no_viz=args.no_viz,
        viz_samples=args.viz_samples,
        viz_dir=args.viz_dir,
    )


def _export_preset_from_trial(args: argparse.Namespace) -> None:
    """Build a preset JSON from one row of a trials_<study>.csv."""
    import json

    import pandas as pd

    out_dir = args.out_dir or args.testset_dir
    csv_path = args.trials_csv or os.path.join(out_dir, f"trials_{args.study_name}.csv")
    if not os.path.isfile(csv_path):
        raise SystemExit(
            f"Trials CSV not found: {csv_path} "
            "(run optimize-preset first, or pass --trials-csv)"
        )
    df = pd.read_csv(csv_path)
    match = df[df["number"] == args.export_trial]
    if match.empty:
        raise SystemExit(f"Trial {args.export_trial} not found in {csv_path}")
    row = match.iloc[0]

    def _clean(prefix: str) -> dict:
        out = {}
        for col in df.columns:
            if col.startswith(prefix) and not pd.isna(row[col]):
                v = row[col]
                v = v.item() if hasattr(v, "item") else v
                if isinstance(v, float) and v.is_integer():
                    v = int(v)  # 11.0 -> 11 (pandas floats integer columns)
                out[col[len(prefix) :]] = v
        return out

    # The CSV records only each trial's *active* params (conditional keys are
    # absent when their branch was off), which is exactly what a preset needs:
    # merged onto the pipeline defaults, inactive keys stay at their defaults.
    params = _clean("params_")
    score = None if pd.isna(row.get("value")) else float(row["value"])
    doc = {
        "score": score,
        "params": params,
        "metrics": _clean("user_attrs_"),
        "_source": {"trials_csv": csv_path, "trial": int(args.export_trial)},
    }
    out_path = args.out or os.path.join(
        out_dir, f"preset_trial{args.export_trial}_{args.study_name}.json"
    )
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"Wrote preset from trial {args.export_trial} (score={score}) to:")
    print(f"  {out_path}")
    print(f"  params: {params}")


def _run_optimize_preset(args: argparse.Namespace) -> None:
    from yoto.tuning import optimize_preset

    # Raw-image input (single image or a folder of images, not a testset
    # dir — whose top level holds only per-video sub-folders): route to the
    # manifest-free image optimizer, which maximises the number of distinct
    # tags decoded (no ground truth needed).  Checked before the
    # file-as-subset-manifest handling below so an image file isn't mistaken
    # for a subset manifest.  Reuses the detect-stage _is_image_input helper.
    if args.export_trial is None and _is_image_input(args.testset_dir):
        from yoto.tuning.optimize import optimize_preset_images

        silence_ids: frozenset[int] = frozenset()
        if args.silence_ids:
            silence_ids = frozenset(
                int(x) for x in args.silence_ids.replace(",", " ").split()
            )
        print("  [info] Input is image(s); running manifest-free image optimizer.")
        optimize_preset_images(
            args.testset_dir,
            out_dir=args.out_dir,
            search_space=args.search_space,
            n_trials=args.n_trials,
            n_jobs=args.n_jobs,
            tag_family=args.tag_family,
            study_name=args.study_name,
            storage=args.storage,
            seed_params=args.seed_params,
            pruner_startup_trials=args.pruner_startup_trials,
            pruner_warmup_steps=args.pruner_warmup_steps,
            prune_eval_interval=args.prune_eval_interval,
            max_tag_id=args.max_tag_id,
            silence_ids=silence_ids,
            synthetic_blur=args.synthetic_blur,
        )
        return

    # Allow --testset-dir to point directly at a subset manifest file
    # (e.g. subset_manifest.json): treat it as --subset-manifest and use its
    # parent as the testset dir.
    if os.path.isfile(args.testset_dir):
        if args.subset_manifest is None:
            args.subset_manifest = args.testset_dir
        args.testset_dir = os.path.dirname(os.path.abspath(args.testset_dir))
        print(
            f"  [info] --testset-dir is a file; using it as --subset-manifest, "
            f"testset dir = {args.testset_dir}"
        )

    if args.export_trial is not None:
        _export_preset_from_trial(args)
        return

    silence_ids = frozenset()
    if args.silence_ids:
        silence_ids = frozenset(
            int(x) for x in args.silence_ids.replace(",", " ").split()
        )

    if args.n_jobs > 1:
        out_dir = args.out_dir or args.testset_dir
        os.makedirs(out_dir, exist_ok=True)
        if args.storage:
            storage = args.storage
        else:
            sqlite_path = os.path.join(
                os.path.abspath(out_dir), f"study_{args.study_name}.db"
            )
            storage = f"sqlite:///{sqlite_path}"
            print(f"  Auto-created study DB: {sqlite_path}")
        # Pre-create the study before spawning workers so they only attach
        # (avoids the cold-start "table studies already exists" race).
        from yoto.tuning.optimize import ensure_study

        ensure_study(args.study_name, storage)
        _run_optimize_preset_parallel(args, storage, silence_ids)
        return

    optimize_preset(
        args.testset_dir,
        out_dir=args.out_dir,
        search_space=args.search_space,
        n_trials=args.n_trials,
        n_jobs=1,
        tag_family=args.tag_family,
        study_name=args.study_name,
        storage=args.storage,
        seed_params=args.seed_params,
        subset=args.subset,
        subset_manifest=args.subset_manifest,
        pruner_startup_trials=args.pruner_startup_trials,
        pruner_warmup_steps=args.pruner_warmup_steps,
        prune_eval_interval=args.prune_eval_interval,
        speed_weight=args.speed_weight,
        speed_floor_recall=args.speed_floor_recall,
        synthetic_blur=args.synthetic_blur,
        max_tag_id=args.max_tag_id,
        silence_ids=silence_ids,
        no_viz=args.no_viz,
        viz_samples=args.viz_samples,
        viz_dir=args.viz_dir,
    )


_CLF_STAGES = ("pool", "train", "calibrate")


def _add_train_classifier_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "train-classifier",
        help="Train the tag classifier: pool -> train -> calibrate",
        description=(
            "Build a synthetic pool from a testset, train the tag classifier, "
            "and calibrate its threshold on one video.  --stages runs any "
            "part; each stage reads the previous one's output from --out-dir."
        ),
    )
    p.add_argument("recording", help="Recording folder (testset and calibration video)")
    p.add_argument(
        "--testset-dir",
        default=None,
        help="Testset directory (default: "
        "<recording>/tracking/training/apriltag_testset)",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output folder (default: <recording>/tracking/training/tag_classifier)",
    )
    p.add_argument(
        "--stages",
        default=",".join(_CLF_STAGES),
        help="Comma list of stages to run (default: pool,train,calibrate)",
    )
    p.add_argument(
        "--overwrite",
        type=_str_to_bool,
        default=False,
        help="Replace a stage's existing output (default: False)",
    )
    p.add_argument(
        "--pool-size",
        type=int,
        default=CLF_TRAIN_POOL_SIZE,
        help=f"Synthetic training samples (default: {CLF_TRAIN_POOL_SIZE})",
    )
    p.add_argument(
        "--negative-frac",
        type=float,
        default=CLF_TRAIN_NEGATIVE_FRAC,
        help=f"Share of no-tag samples (default: {CLF_TRAIN_NEGATIVE_FRAC})",
    )
    p.add_argument(
        "--arch", default=CLF_TRAIN_ARCH, help=f"Model (default: {CLF_TRAIN_ARCH})"
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=CLF_TRAIN_EPOCHS,
        help=f"Epochs (default: {CLF_TRAIN_EPOCHS}; fewer is not comparable)",
    )
    p.add_argument(
        "--seeds",
        default=",".join(map(str, CLF_TRAIN_SEEDS)),
        help="Comma list of training seeds; calibration keeps the best "
        "(default: 101)",
    )
    p.add_argument(
        "--batch",
        type=int,
        default=CLF_TRAIN_BATCH,
        help=f"Batch size (default: {CLF_TRAIN_BATCH})",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=CLF_TRAIN_LR,
        help=f"Peak learning rate (default: {CLF_TRAIN_LR:g})",
    )
    p.add_argument(
        "--device", default="cuda", help="cuda or cpu, for training (default: cuda)"
    )
    p.add_argument(
        "--video-nb",
        default=None,
        help="Calibration video index in <recording> (default: the first)",
    )
    p.add_argument(
        "--dataname",
        default="_apriltagDetect14",
        help="Detect dataname of the calibration video " "(default: _apriltagDetect14)",
    )
    p.add_argument(
        "--precision",
        type=float,
        default=CLF_CALIB_PRECISION,
        help=f"Precision the threshold is set at (default: {CLF_CALIB_PRECISION})",
    )
    p.add_argument(
        "--reference-clean",
        default=None,
        help="Clean file to score against instead of an in-memory clean with "
        "the classifier off",
    )
    p.set_defaults(func=_run_train_classifier)


def _run_train_classifier(args: argparse.Namespace) -> None:
    from yoto.tuning import classifier_pipeline as cp

    # Pool generation, epochs and calibration report through logging; without
    # this a run of twenty minutes prints nothing after "Output:".
    _configure_logging(False)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in _CLF_STAGES]
    if bad:
        print(f"Error: unknown stage(s) {bad} -- choose from {list(_CLF_STAGES)}")
        sys.exit(1)
    rec = os.path.abspath(args.recording)
    out_dir = args.out_dir or os.path.join(
        rec, TRACKING_DIR, TRAINING_SUBDIR, "tag_classifier"
    )
    testset_dir = args.testset_dir or _resolve_testset_dir(rec)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    print(f"Output: {out_dir}")
    try:
        if "calibrate" in stages and not args.dataname:
            raise cp.StageInputError(
                "calibrate needs --dataname (the detect run of the calibration "
                "video)"
            )
        if "pool" in stages:
            print(f"Testset: {testset_dir}")
            cp.pool_stage(
                testset_dir,
                out_dir,
                pool_size=args.pool_size,
                negative_frac=args.negative_frac,
                overwrite=args.overwrite,
            )
        if "train" in stages:
            cp.train_stage(
                out_dir,
                seeds=seeds,
                arch=args.arch,
                epochs=args.epochs,
                batch=args.batch,
                lr=args.lr,
                device=args.device,
                overwrite=args.overwrite,
            )
        if "calibrate" in stages:
            videos = _apply_video_nb(_resolve_video_paths(rec), args.video_nb or "0")
            video = videos[0]
            stem = os.path.splitext(os.path.basename(video))[0]
            raw_dir = _tracking_layout(rec)["raw_data"]
            name = _normalize_dataname(args.dataname)
            raw_path = find_pickle(os.path.join(raw_dir, f"{stem}{name}"))
            yolo_path = find_pickle(os.path.join(raw_dir, f"{stem}{name}_yolo"))
            if raw_path is None or yolo_path is None:
                raise cp.StageInputError(
                    f"no detect output for {stem} with dataname {args.dataname!r} "
                    f"in {raw_dir} (need the raw pickle and its _yolo sidecar)"
                )
            ref = pd.read_pickle(args.reference_clean) if args.reference_clean else None
            res = cp.calibrate_stage(
                out_dir,
                video,
                pd.read_pickle(raw_path),
                pd.read_pickle(yolo_path),
                reference_clean=ref,
                precision=args.precision,
                overwrite=args.overwrite,
                flags={k: v for k, v in vars(args).items() if k != "func"},
            )
            print(
                f"Best seed {res['best_seed']}: threshold {res['threshold_99']:.4f}, "
                f"{res['rescued_at_99']:.0f} boxes rescued at "
                f"{100 * args.precision:.0f}% precision ({res['reference']})"
            )
            for s, e in res["per_seed"].items():
                print(
                    f"  seed {s}: threshold {e['threshold_99']:.4f}  rescued "
                    f"{e['rescued_at_99']:.0f}  new cells {e['new_cells']}  "
                    f"spurious ids {e['spurious_ids']}  non-donor ids read "
                    f"{e['non_donor_reads']}"
                )
            print(f"Wrote {cp.final_path(out_dir)}")
    except cp.StageInputError as exc:
        print(f"Error: {exc}")
        sys.exit(1)


def _add_build_crop_dataset_parser(subparsers: argparse._SubParsersAction) -> None:
    from yoto.tuning.crop_dataset import DEFAULT_COPY_JOBS

    p = subparsers.add_parser(
        "build-crop-dataset",
        help=(
            "Organise the crops written by build-testset into an ImageFolder "
            "classification dataset (per-tag backup ID model)"
        ),
    )
    p.add_argument(
        "recording",
        nargs="?",
        default=None,
        help="Recording folder (uses its tracking/training/apriltag_testset) or "
        "a testset directory directly. Defaults to the current directory.",
    )
    p.add_argument(
        "--testset-dir",
        default=None,
        help="Explicit testset directory (overrides the positional lookup)",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Dataset root (default: <recording>/tracking/training/crop_dataset)",
    )
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.2,
        help="Fraction of experiments held out for validation (default: 0.2)",
    )
    p.add_argument(
        "--ass-types",
        choices=["all", "original"],
        default="all",
        help="Provenance allowed in train: 'all' includes the undecoded "
        "(YOLO-inferred) crops this model exists to recover (default: all)",
    )
    p.add_argument(
        "--val-ass-types",
        choices=["all", "original"],
        default="original",
        help="Provenance allowed in val. Default 'original' keeps the metric "
        "honest — inferred labels partly score the chaining heuristic",
    )
    p.add_argument(
        "--min-count",
        type=int,
        default=100,
        help="Drop tag IDs with fewer usable crops (default: 100)",
    )
    p.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional per-split cap, applied by even stride over time",
    )
    p.add_argument(
        "--symlink",
        type=_str_to_bool,
        default=False,
        help="Symlink instead of copying (default: False)",
    )
    p.add_argument(
        "--force",
        type=_str_to_bool,
        default=False,
        help="Rebuild over an existing dataset directory (default: False)",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_COPY_JOBS,
        help="Parallel file copies. Crops live on NFS where each copy is a few "
        "round-trips on ~2 KB, so this is latency-bound "
        f"(default: {DEFAULT_COPY_JOBS}; 1 = serial)",
    )
    p.set_defaults(func=_run_build_crop_dataset)


def _run_build_crop_dataset(args: argparse.Namespace) -> None:
    from yoto.tuning import crop_dataset

    testset_dir = args.testset_dir or _resolve_testset_dir(args.recording)
    if not glob.glob(os.path.join(testset_dir, "*", "manifest.json")):
        raise SystemExit(
            f"No testset manifests found under {testset_dir}/*/manifest.json. "
            "Run 'yoto train build-testset' first, or pass --testset-dir."
        )

    if args.out_dir:
        out_dir = args.out_dir
    else:
        # The testset lives at <recording>/tracking[/training]/apriltag_testset;
        # put the dataset beside the other training outputs either way.
        base = os.path.dirname(os.path.abspath(testset_dir))
        if os.path.basename(base) != TRAINING_SUBDIR:
            base = os.path.join(base, TRAINING_SUBDIR)
        out_dir = os.path.join(base, "crop_dataset")

    try:
        doc = crop_dataset.build_crop_dataset(
            testset_dir,
            out_dir,
            val_frac=args.val_frac,
            ass_types=args.ass_types,
            val_ass_types=args.val_ass_types,
            min_count=args.min_count,
            max_per_class=args.max_per_class,
            symlink=args.symlink,
            force=args.force,
            jobs=args.jobs,
        )
    except FileExistsError as exc:
        raise SystemExit(f"Error: {exc}") from None
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from None

    n_tr, n_va = doc["n_crops"]["train"], doc["n_crops"]["val"]
    print(f"Crop dataset written to {out_dir}")
    print(f"  Classes:  {doc['n_classes']}")
    print(
        f"  Train:    {n_tr} crops over {len(doc['train_experiments'])} experiment(s)"
    )
    print(f"  Val:      {n_va} crops over {len(doc['val_experiments'])} experiment(s)")
    print(
        f"  Train provenance (1=ORIGINAL 2=INTERP 3=YOLO): {doc['provenance']['train']}"
    )
    if doc["dropped_classes"]:
        print(f"  Dropped {len(doc['dropped_classes'])} class(es) below --min-count")
    if doc["skipped_experiments"]:
        print(f"  Skipped (no/bad manifest): {doc['skipped_experiments']}")


def _add_build_yolo_dataset_parser(subparsers: argparse._SubParsersAction) -> None:
    from yoto.constants import DEFAULT_TAG_FAMILY

    p = subparsers.add_parser(
        "build-yolo-dataset",
        help=(
            "Curate full-frame AprilTag candidates into a YOLO training set "
            "via a browser GUI"
        ),
    )
    p.add_argument(
        "recordings",
        nargs="*",
        default=[],
        help="Recording dir(s) to auto-discover video+pkl from "
        "(positional; same as --recording)",
    )
    p.add_argument(
        "--recording",
        action="append",
        default=[],
        help="Recording dir(s) to auto-discover video+pkl from (repeatable)",
    )
    p.add_argument(
        "--experiment",
        action="append",
        default=[],
        help="Explicit '<pkl>:<video>' pair (repeatable); pkl may be empty",
    )
    p.add_argument(
        "--pkl-suffix",
        default=None,
        help="Disambiguate when several pkls match a video",
    )
    p.add_argument(
        "--no-pkl",
        type=_str_to_bool,
        default=False,
        help="Ignore pkls; even-stride frames, self-seeded thresholds",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output/cache directory "
        "(default: <recording>/tracking/training/yolo_dataset)",
    )
    p.add_argument(
        "--total-frames",
        type=int,
        default=40,
        help="Frames to precompute and review per experiment (default: 40)",
    )
    p.add_argument(
        "--best-fraction",
        type=float,
        default=1.0 / 3.0,
        help=(
            "Share of --total-frames taken from the best-decoding frames; the "
            "rest come from the worst, so the set spans both (default: 1/3)"
        ),
    )
    p.add_argument(
        "--frame-select",
        choices=["auto", "best-worst", "stride"],
        default="auto",
        help=(
            "How to pick frames: 'best-worst' ranks them by decode count from "
            "the pkl, 'stride' spaces them evenly, 'auto' (default) uses "
            "best-worst when a pkl is available and stride otherwise"
        ),
    )
    p.add_argument(
        "--family",
        default=DEFAULT_TAG_FAMILY,
        help=(
            "AprilTag family to detect candidates with "
            f"(default: {DEFAULT_TAG_FAMILY})"
        ),
    )
    p.add_argument("--host", default="127.0.0.1", help="Review server bind address")
    p.add_argument(
        "--port",
        type=int,
        default=YOLO_DATASET_PORT,
        help=f"Review server port (default {YOLO_DATASET_PORT})",
    )
    p.add_argument(
        "--open",
        type=_str_to_bool,
        default=True,
        help="Open the review UI in a browser on start (default: True)",
    )
    p.add_argument(
        "--precompute-only",
        type=_str_to_bool,
        default=False,
        help=(
            "Build the frame cache and exit without starting the review "
            "server — useful on a headless box (default: False)"
        ),
    )
    p.set_defaults(func=_run_build_yolo_dataset)


def _run_build_yolo_dataset(args: argparse.Namespace) -> None:
    from pathlib import Path

    from yoto.detection import _build_apriltag_params_fast, _create_detector
    from yoto.tuning.yolo_dataset import builder, server

    def _chooser(video: Path, pkls: list[Path]) -> Path:
        print(f"Multiple pkls for {video.name}:")
        for i, pk in enumerate(pkls):
            print(f"  [{i}] {pk.name}")
        return pkls[int(input("Select index: "))]

    recordings = list(args.recordings) + list(args.recording)
    exps = builder.resolve_experiments(
        recordings,
        args.experiment,
        args.pkl_suffix,
        args.no_pkl,
        _chooser if sys.stdin.isatty() else None,
    )
    if not exps:
        print("No experiments resolved; pass a recording dir or --experiment.")
        sys.exit(1)

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else builder.default_out_dir(exps[0].video.parent)
    )
    print(f"Output directory: {out_dir}")

    params = _build_apriltag_params_fast()
    detector = _create_detector(params, family=args.family)
    for exp in exps:
        print(f"Precomputing {exp.name} ...")
        builder.precompute_experiment(
            exp,
            out_dir,
            args.total_frames,
            args.best_fraction,
            args.frame_select,
            params,
            detector,
            args.family,
        )

    if args.precompute_only:
        print(f"Cache written to {out_dir}.")
        print("Re-run without --precompute-only to review.")
        return
    server.run_server(out_dir, args.host, args.port, args.open)


def _add_train_parser(subparsers: argparse._SubParsersAction) -> None:
    train_p = subparsers.add_parser(
        "train",
        help=(
            "Preset and model training tools (build-testset, "
            "subsample-testset, optimize-preset, compare-presets, "
            "build-yolo-dataset, build-crop-dataset, train-classifier)"
        ),
    )
    train_sub = train_p.add_subparsers(dest="train_command")
    _add_build_testset_parser(train_sub)
    _add_subsample_testset_parser(train_sub)
    _add_optimize_preset_parser(train_sub)
    _add_compare_presets_parser(train_sub)
    _add_build_yolo_dataset_parser(train_sub)
    _add_build_crop_dataset_parser(train_sub)
    _add_train_classifier_parser(train_sub)
    train_p.set_defaults(func=_run_train)


def _run_train(args: argparse.Namespace) -> None:
    if not hasattr(args, "train_command") or args.train_command is None:
        import sys as _sys

        print(
            "yoto train — available sub-commands: build-testset, "
            "subsample-testset, optimize-preset, compare-presets, "
            "build-yolo-dataset, build-crop-dataset, train-classifier"
        )
        print("Run 'yoto train <sub-command> --help' for details.")
        _sys.exit(1)
    args.func(args)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``yoto`` parser with every sub-command.

    Split out of :func:`main` so tests can inspect the parser without
    executing a command.
    """
    parser = argparse.ArgumentParser(
        prog="yoto",
        description=(
            "YOTO — GPU-accelerated AprilTag tracking pipeline for ant "
            "behavioral studies"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_get_version()}",
    )
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    _add_detect_parser(subparsers)
    _add_live_parser(subparsers)
    # Listed for --help only: main() hands "live-hub" to _run_live_hub
    # before this parser runs, because its options are forwarded as is.
    subparsers.add_parser(
        "live-hub",
        help="One page for every Motif camera, one 'yoto live' per camera "
        "(see 'yoto live-hub --help')",
        add_help=False,
    )
    _add_replay_parser(subparsers)
    _add_clean_parser(subparsers)
    _add_render_parser(subparsers)
    _add_train_parser(subparsers)
    return parser


#: Options ``yoto live-hub`` sets on each camera itself.
_HUB_OWNED = ("--serve", "--hub-child", "--open", "--host", "--port")


def _parse_live_hub(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split ``yoto live-hub`` options from those forwarded to each camera.

    The hub knows only its own few options; every other one is meant for
    the ``yoto live`` process of each camera (model, alert, key files),
    and is checked against ``yoto live``'s parser here so a typo fails
    now, not once per camera.
    """
    from yoto.live.hub import HUB_DEFAULT_PORT

    p = argparse.ArgumentParser(
        prog="yoto live-hub",
        description="One page for every Motif camera: each connected camera "
        "runs its own 'yoto live' (own model, own port). Any other option is "
        "passed to every camera's 'yoto live', e.g. --yoloweights.",
    )
    p.add_argument("--host", default="127.0.0.1", help="Hub bind address")
    p.add_argument("--port", type=int, default=HUB_DEFAULT_PORT, help="Hub page port")
    p.add_argument(
        "--api-key-file",
        default=None,
        help="Motif host/key file (also passed to every camera)",
    )
    p.add_argument(
        "--log-dir",
        default=None,
        help="Where each camera's log goes (default: ~/.cache/yoto/live-hub)",
    )
    p.add_argument(
        "--disk-path",
        default=None,
        help="Folder whose free space the monitor shows (default: home)",
    )
    args, child = p.parse_known_args(argv)
    for opt in child:
        if opt.split("=", 1)[0] in _HUB_OWNED:
            p.error(f"{opt} is set by the hub for each camera")
    if args.api_key_file:
        child = [*child, "--api-key-file", args.api_key_file]
    # Validates the forwarded options with yoto live's own parser.
    build_parser().parse_args(["live", *child])
    return args, child


def _run_live_hub(argv: list[str]) -> None:
    from pathlib import Path

    import uvicorn

    from yoto.live.discovery import discover_sources
    from yoto.live.hub import Hub, default_log_dir
    from yoto.live.hub_server import build_hub_app

    args, child = _parse_live_hub(argv)
    hub = Hub(
        child,
        log_dir=Path(args.log_dir) if args.log_dir else default_log_dir(),
        host=args.host,
    )
    app = build_hub_app(
        hub,
        discover=lambda: discover_sources(
            api_key_file=args.api_key_file, probe_webcams=False
        ),
        disk_path=args.disk_path,
    )
    print(f"Hub at http://{args.host}:{args.port}")
    if args.host in ("127.0.0.1", "localhost"):
        print(
            "  from another machine: ssh -L "
            f"{args.port}:127.0.0.1:{args.port} <this machine>, "
            "or start with --host 0.0.0.0"
        )
    print(f"Camera logs: {hub.log_dir}")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        left = hub.shutdown()
        if left:
            print(
                "Still recording (left running, stop them from their own "
                f"page): {', '.join(left)}"
            )
            for serial, c in hub.children().items():
                print(f"  {serial}: http://{args.host}:{c.port}/  (pid {c.proc.pid})")


def main() -> None:
    """Parse arguments and dispatch to the appropriate sub-command."""
    if sys.argv[1:2] == ["live-hub"]:
        print(f"yoto {_get_version()} — live-hub")
        _run_live_hub(sys.argv[2:])
        return
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    print(f"yoto {_get_version()} — {args.command}")
    args.func(args)


def _get_version() -> str:
    """Return the package version string."""
    from yoto import __version__

    return __version__


if __name__ == "__main__":
    main()
