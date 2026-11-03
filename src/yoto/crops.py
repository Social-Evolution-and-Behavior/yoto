"""Per-tag crop video export for frame-label behaviour toolkits.

Takes a cleaned tracking DataFrame and writes one small video per tag,
cropped to a window the size of the animal and centred on the tag.  The
source video is decoded **once** and every tag's window is sliced out of
each frame, so the cost is one decode pass rather than one per tag.

A clip covers a contiguous run of known positions and stops at the first
frame where the tag has none.  The next run starts a new clip.  That
matters because the consumers of these clips (FERAL and friends) match a
label to a frame *by position in decoded frame order* and read a window
of frames for temporal context: a clip that skipped its missing frames
in place would keep a valid frame count while splicing two moments that
are not adjacent in time, and a clip that padded them with black frames
would demand a behaviour label for an image that holds no animal.
Cutting the clip keeps every exported frame honest.

``--crop-bridge`` relaxes that one step, for the case where the tag
reappears well inside the window it was last seen in: the animal
plausibly never left the crop, so the gap's centres are interpolated and
the clip runs on.  Those frames are still real decoded video of the
animal, so the clip stays continuous in time and every frame is
labelable; only the centre is a guess.

``manifest.csv`` beside the clips maps each one back to the recording —
tag, source video, first and last frame — because a frame-label toolkit
keyed on filenames has no other way back to the original timeline.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import subprocess
from typing import Any, Generator, Iterator

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from yoto.constants import (
    ASS_TYPE_NONE,
    ASS_TYPE_ORIGINAL,
    COL_ASS_TYPE,
    COL_CENTER_X,
    COL_CENTER_Y,
    DEFAULT_ANT_SIZE_MM,
    DEFAULT_MIN_SEGMENT_FRAMES,
    DEFAULT_TAG_SIZE_MM,
)
from yoto.exceptions import EncoderError, VideoReadError

logger = logging.getLogger(__name__)

#: Subdirectory holding the clips themselves.  Kept flat and separate
#: from ``manifest.csv`` so the directory can be handed to a tool that
#: expects a folder of nothing but videos.
CLIPS_SUBDIR: str = "clips"

MANIFEST_NAME: str = "manifest.csv"

#: One CSV per source video, holding exactly that video's rows.  The
#: index is rebuilt from these rather than appended to, so re-exporting
#: a video replaces its rows instead of duplicating them, and two
#: parallel workers never write the same file.
PARTS_SUBDIR: str = "manifest.d"

MANIFEST_COLUMNS: list[str] = [
    "clip",
    "tag_id",
    "source_video",
    "start_frame",
    "end_frame",
    "n_frames",
    "n_interpolated",
    "n_bridged",
    "crop_size_px",
]


# ---------------------------------------------------------------------------
# Crop geometry
# ---------------------------------------------------------------------------


def resolve_crop_size(
    frame_data: pd.DataFrame,
    *,
    ant_size_mm: float = DEFAULT_ANT_SIZE_MM,
    tag_size_mm: float = DEFAULT_TAG_SIZE_MM,
    crop_size_px: int | None = None,
) -> int:
    """Decide the crop window's side length in pixels.

    Preference order, so the window is measured from the recording rather
    than assumed wherever possible:

    1. ``crop_size_px`` if given — an explicit override wins.
    2. ``yoto_mm_per_px`` from ``clean --tag-size``: ``ant_size_mm`` in
       real millimetres converted straight to pixels.
    3. ``yoto_median_tag_side_px``: the measured tag side scaled by the
       ratio of the two physical sizes.

    The result is rounded up to an even number, which H.264 in YUV420
    requires, and is fixed for the whole export — a video's frame size
    cannot change partway through.

    Raises
    ------
    ValueError
        If the pickle carries no scale and no override was given, since
        guessing a window would silently produce the wrong framing.
    """
    if crop_size_px is not None:
        if crop_size_px < 2:
            raise ValueError(f"crop_size_px must be >= 2, got {crop_size_px}")
        return crop_size_px + (crop_size_px % 2)

    if ant_size_mm <= 0 or tag_size_mm <= 0:
        raise ValueError(
            f"ant_size_mm and tag_size_mm must be positive, got "
            f"{ant_size_mm} and {tag_size_mm}"
        )

    attrs = frame_data.attrs
    mm_per_px = attrs.get("yoto_mm_per_px")
    if mm_per_px is not None and np.isfinite(mm_per_px) and mm_per_px > 0:
        side = ant_size_mm / float(mm_per_px)
        logger.info(
            "Crop window %.1f px from the pickle's scale (%.5f mm/px, "
            "%.1f mm animal)",
            side,
            mm_per_px,
            ant_size_mm,
        )
    else:
        tag_side_px = attrs.get("yoto_median_tag_side_px")
        if tag_side_px is None or not np.isfinite(tag_side_px) or tag_side_px <= 0:
            raise ValueError(
                "Cannot size the crop window: the pickle has neither "
                "'yoto_mm_per_px' nor 'yoto_median_tag_side_px'. Re-run "
                "'yoto clean --tag-size 0.4' to measure the scale, or pass "
                "an explicit crop size."
            )
        side = float(tag_side_px) * (ant_size_mm / tag_size_mm)
        logger.info(
            "Crop window %.1f px from the measured tag side (%.1f px tag, "
            "%.1f mm / %.1f mm)",
            side,
            tag_side_px,
            ant_size_mm,
            tag_size_mm,
        )

    size = int(np.ceil(side))
    return max(2, size + (size % 2))


def crop_centred(frame: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray:
    """Cut a ``size``x``size`` window from *frame*, centred on ``(cx, cy)``.

    A window that runs past the frame edge is padded with black rather
    than slid back inside, so the tag stays at the centre of every clip
    and the geometry stays comparable between tags.
    """
    half = size // 2
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    h, w = frame.shape[:2]

    # Overlapping region in source and destination coordinates.
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + size), min(h, y0 + size)

    out = np.zeros((size, size) + frame.shape[2:], dtype=frame.dtype)
    if sx1 <= sx0 or sy1 <= sy0:
        return out  # window entirely outside the frame
    out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return out


# ---------------------------------------------------------------------------
# Segmenting a tag's track into gap-free runs
# ---------------------------------------------------------------------------


def tag_track(
    frame_data: pd.DataFrame,
    tag_id: int,
    *,
    min_segment_frames: int = DEFAULT_MIN_SEGMENT_FRAMES,
    crop_size: int | None = None,
    bridge_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Split one tag's track into runs the crop window can follow.

    A frame counts as known when it has a finite centre and, where the
    column exists, an ``ass_type`` other than :data:`ASS_TYPE_NONE`.  An
    interpolated or YOLO-filled position counts: the animal is visibly
    there and the window is usable.  Only genuinely absent data cuts a
    clip.

    With *bridge_fraction* above zero, two runs separated by a gap are
    joined into one when the first position after the gap sits inside a
    centred box of ``bridge_fraction * crop_size`` around the last
    position before it — the animal came back well inside the window
    rather than at its border, so it plausibly never left, and the gap's
    centres are filled by linear interpolation.  Those frames are real
    decoded video of the animal, merely undetected, so the clip stays
    temporally continuous and every frame still earns a label.  A gap
    reaching this far has already been refused by ``clean``'s own
    interpolation, so it is not short: bridging it is a claim about where
    the animal stayed, not about how long it was missing.

    *min_segment_frames* is applied after bridging, so two runs too short
    to export on their own can merge into one that is long enough.

    Returns
    -------
    (xs, ys, segments)
        Centre coordinates, with any bridged gap filled in, and a list of
        ``(start_pos, end_pos, n_interpolated, n_bridged)`` positional,
        inclusive bounds into *frame_data*'s index.
    """
    empty = np.empty(0, dtype=float)
    if (tag_id, COL_CENTER_X) not in frame_data.columns:
        return empty, empty, []

    xs = frame_data[(tag_id, COL_CENTER_X)].to_numpy(dtype=float).copy()
    ys = frame_data[(tag_id, COL_CENTER_Y)].to_numpy(dtype=float).copy()
    known = np.isfinite(xs) & np.isfinite(ys)

    not_decoded = np.zeros(len(known), dtype=bool)
    if (tag_id, COL_ASS_TYPE) in frame_data.columns:
        ass = frame_data[(tag_id, COL_ASS_TYPE)].to_numpy()
        known &= ass != ASS_TYPE_NONE
        not_decoded = ass != ASS_TYPE_ORIGINAL

    if not known.any():
        return xs, ys, []

    # Run-length encode the boolean mask: edges are where it changes.
    padded = np.concatenate(([False], known, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts, ends = changes[0::2], changes[1::2]  # ends are exclusive

    runs = [
        (
            int(start),
            int(end) - 1,
            int(np.count_nonzero(not_decoded[start:end] & known[start:end])),
            0,
        )
        for start, end in zip(starts, ends)
    ]

    if bridge_fraction > 0.0 and crop_size is not None and len(runs) > 1:
        runs = _bridge_runs(xs, ys, runs, crop_size, bridge_fraction, tag_id)

    return xs, ys, [r for r in runs if r[1] - r[0] + 1 >= min_segment_frames]


def _bridge_runs(
    xs: np.ndarray,
    ys: np.ndarray,
    runs: list[tuple[int, int, int, int]],
    crop_size: int,
    fraction: float,
    tag_id: int,
) -> list[tuple[int, int, int, int]]:
    """Join runs whose gap the animal plausibly spent inside the window.

    Fills the bridged positions in *xs* and *ys* in place.  The test is
    per axis against half of ``fraction * crop_size``, matching the square
    window: a return inside that box is inside the crop with margin to
    spare, so the interpolated path cannot leave the frame either.
    """
    half = fraction * crop_size / 2.0
    merged = [runs[0]]
    for start, end, n_interp, _ in runs[1:]:
        cur_start, cur_end, cur_interp, cur_bridged = merged[-1]
        dx = xs[start] - xs[cur_end]
        dy = ys[start] - ys[cur_end]
        if abs(dx) > half or abs(dy) > half:
            merged.append((start, end, n_interp, 0))
            continue

        # Linear interpolation across the gap, endpoints excluded: both
        # already hold their own measured position.
        n_gap = start - cur_end - 1
        steps = np.arange(1, n_gap + 1, dtype=float) / (n_gap + 1)
        xs[cur_end + 1 : start] = xs[cur_end] + steps * dx
        ys[cur_end + 1 : start] = ys[cur_end] + steps * dy
        logger.debug(
            "Tag %d: bridged %d frame gap, tag moved %.1f px while missing",
            tag_id,
            n_gap,
            float(np.hypot(dx, dy)),
        )
        merged[-1] = (
            cur_start,
            end,
            cur_interp + n_interp,
            cur_bridged + n_gap,
        )
    return merged


# ---------------------------------------------------------------------------
# Writing one clip
# ---------------------------------------------------------------------------


def _open_clip_writer(
    output_path: str, size: int, fps: float, crf: int = 20
) -> subprocess.Popen[bytes]:
    """Open an ffmpeg pipe for one clip, fed raw BGR24 frames.

    Deliberately libx264 and nothing else.  An export opens one encoder
    per tag alive at the same time, and NVENC caps concurrent sessions at
    a handful on consumer cards — a 150x150 clip costs x264 almost
    nothing, so the GPU buys no speed and would cap the tag count.  There
    is also no encoder probe here: the render path validates its one
    encoder with a burst of blank frames, which would be paid a hundred
    times over on this path.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{size}x{size}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        output_path,
    ]
    try:
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:  # pragma: no cover - needs ffmpeg absent
        raise EncoderError(f"ffmpeg not found while writing {output_path}") from exc


class _Clip:
    """One open clip: its writer, its identity, and its row of manifest."""

    def __init__(
        self,
        path: str,
        tag_id: int,
        start_frame: int,
        end_frame: int,
        n_interpolated: int,
        n_bridged: int,
        size: int,
        fps: float,
    ) -> None:
        self.path = path
        self.tag_id = tag_id
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.n_interpolated = n_interpolated
        self.n_bridged = n_bridged
        self.size = size
        self.n_written = 0
        self.proc = _open_clip_writer(path, size, fps)

    def write(self, crop: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(crop.tobytes())
        self.n_written += 1

    def close(self) -> None:
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:  # pragma: no cover - encoder already died
                pass
        code = self.proc.wait()
        if code != 0:
            err = b""
            if self.proc.stderr is not None:
                err = self.proc.stderr.read() or b""
            raise EncoderError(
                f"ffmpeg failed writing {self.path} (exit {code}): "
                f"{err.decode('utf-8', 'replace').strip()}"
            )
        if self.proc.stderr is not None:
            self.proc.stderr.close()


# ---------------------------------------------------------------------------
# Decoding the source once
# ---------------------------------------------------------------------------


def _iter_bgr_frames(video_path: str) -> Generator[np.ndarray, None, None]:
    """Yield every frame of *video_path* as BGR, in decode order.

    Uses the render path's ffmpeg reader (CUDA then CPU) and falls back to
    OpenCV, so a video the overlay renderer can read is readable here.
    """
    from yoto.video import _open_ffmpeg_reader

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise VideoReadError(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    reader, first = _open_ffmpeg_reader(video_path, width, height)
    if reader is None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise VideoReadError(video_path)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        finally:
            cap.release()
        return

    byte_size = width * height * 3 // 2
    try:
        assert reader.stdout is not None
        buf = first
        while buf and len(buf) == byte_size:
            yuv = np.frombuffer(buf, dtype=np.uint8).reshape(height * 3 // 2, width)
            yield cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
            buf = reader.stdout.read(byte_size)
    finally:
        reader.kill()
        reader.wait()


def _write_atomic(path: str, text: str) -> None:
    """Replace *path* with *text* in one step.

    A reader -- or a parallel sibling -- sees either the old file or the
    new one, never a half-written mix.
    """
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as handle:
        handle.write(text)
    os.replace(tmp, path)


def _rows_to_csv(rows: list[dict[str, Any]], *, header: bool = True) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=MANIFEST_COLUMNS)
    if header:
        writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _clip_belongs_to(name: str, stem: str) -> bool:
    """Whether clip filename *name* was written for source video *stem*."""
    return name.startswith("tag") and f"__{stem}__f" in name


def rebuild_manifest(out_dir: str) -> str:
    """Rebuild ``manifest.csv`` from the per-video parts in *out_dir*.

    Rows for a source video come from its part file when one exists.  A
    manifest written before parts existed keeps the rows of any source
    that has no part yet, so an export started under an older version is
    not silently dropped -- and because a part always wins over those
    rows, a video re-exported since then contributes its new rows only.
    Duplicate clip names are collapsed either way.
    """
    manifest_path = os.path.join(out_dir, MANIFEST_NAME)
    parts_dir = os.path.join(out_dir, PARTS_SUBDIR)

    rows: list[dict[str, Any]] = []
    have: set[str] = set()
    if os.path.isdir(parts_dir):
        for name in sorted(os.listdir(parts_dir)):
            if not name.endswith(".csv"):
                continue
            with open(os.path.join(parts_dir, name), newline="") as handle:
                part = list(csv.DictReader(handle))
            rows.extend(part)
            have.update(r["source_video"] for r in part)

    if os.path.isfile(manifest_path):
        with open(manifest_path, newline="") as handle:
            legacy = [
                r for r in csv.DictReader(handle) if r.get("source_video") not in have
            ]
        rows.extend(legacy)

    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        if row["clip"] in seen:
            continue
        seen.add(row["clip"])
        unique.append(row)
    unique.sort(
        key=lambda r: (
            str(r["source_video"]),
            int(r["tag_id"]),
            int(r["start_frame"]),
        )
    )
    _write_atomic(manifest_path, _rows_to_csv(unique))
    return manifest_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def export_tag_crop_videos(
    video_path: str,
    frame_data: pd.DataFrame,
    id_list: Any,
    out_dir: str,
    *,
    ant_size_mm: float = DEFAULT_ANT_SIZE_MM,
    tag_size_mm: float = DEFAULT_TAG_SIZE_MM,
    crop_size_px: int | None = None,
    min_segment_frames: int = DEFAULT_MIN_SEGMENT_FRAMES,
    bridge_fraction: float = 0.0,
    tag_ids: set[int] | None = None,
    fps: float | None = None,
    frames: Iterator[np.ndarray] | None = None,
) -> str:
    """Write one crop video per contiguous run of each tag's track.

    Parameters
    ----------
    video_path:
        Source video.  Decoded once, in order.
    frame_data:
        Cleaned tracking DataFrame, indexed by frame number.
    id_list:
        Tag IDs present in *frame_data*.
    out_dir:
        Destination.  Clips land in ``<out_dir>/clips/`` and the index in
        ``<out_dir>/manifest.csv``.
    ant_size_mm, tag_size_mm, crop_size_px:
        Crop window sizing — see :func:`resolve_crop_size`.
    min_segment_frames:
        Drop runs shorter than this, measured after any bridging.
    bridge_fraction:
        Above zero, join two runs across a gap when the tag reappears
        inside this fraction of the window around its last position —
        see :func:`tag_track`.  Zero cuts a clip at every gap.
    tag_ids:
        Export only these tags.  ``None`` exports every tag in *id_list*.
    fps:
        Output frame rate.  Read from the source when omitted.
    frames:
        Pre-decoded BGR frames, for tests.  Decodes *video_path* when
        omitted.

    Returns
    -------
    str
        Path to the written ``manifest.csv``.
    """
    size = resolve_crop_size(
        frame_data,
        ant_size_mm=ant_size_mm,
        tag_size_mm=tag_size_mm,
        crop_size_px=crop_size_px,
    )

    wanted = [int(t) for t in id_list if tag_ids is None or int(t) in tag_ids]
    index = frame_data.index.to_numpy()

    # Positional segment bounds, bucketed by the frame position they open
    # on, so the frame loop never scans the whole plan.  Positions come
    # back from the same call, since bridging fills gaps the pickle has
    # no centre for.
    opening: dict[int, list[tuple[int, int, int, int, int]]] = {}
    xs: dict[int, np.ndarray] = {}
    ys: dict[int, np.ndarray] = {}
    n_segments = 0
    n_bridged_total = 0
    for tag_id in wanted:
        xs[tag_id], ys[tag_id], segments = tag_track(
            frame_data,
            tag_id,
            min_segment_frames=min_segment_frames,
            crop_size=size,
            bridge_fraction=bridge_fraction,
        )
        for start, end, n_interp, n_bridged in segments:
            opening.setdefault(start, []).append(
                (tag_id, start, end, n_interp, n_bridged)
            )
            n_segments += 1
            n_bridged_total += n_bridged

    if n_segments == 0:
        raise ValueError(
            f"No tag has {min_segment_frames} consecutive tracked frames in "
            f"{video_path}; nothing to export. Lower the minimum segment "
            f"length to export shorter runs."
        )

    source_name = os.path.basename(video_path)
    stem = os.path.splitext(source_name)[0]

    clips_dir = os.path.join(out_dir, CLIPS_SUBDIR)
    os.makedirs(clips_dir, exist_ok=True)

    # Re-exporting a video replaces its previous clips.  Without this the
    # old files stay behind as orphans the manifest no longer lists --
    # which matters because a frame-label toolkit is pointed at the
    # folder, not at the manifest.  Scoped to this video's own clips by
    # the naming scheme, so a sibling video's output is never touched.
    stale = [
        n
        for n in os.listdir(clips_dir)
        if n.endswith(".mp4") and _clip_belongs_to(n, stem)
    ]
    for name in stale:
        os.remove(os.path.join(clips_dir, name))
    if stale:
        logger.info(
            "Replacing %d clip(s) from a previous export of %s",
            len(stale),
            source_name,
        )

    if fps is None:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        cap.release()

    # The export is finished once the last segment closes: decoding the
    # tail of a long video past every clip's end buys nothing.
    last_pos = max(seg[2] for segs in opening.values() for seg in segs)

    rows: list[dict[str, Any]] = []
    open_clips: dict[int, _Clip] = {}
    peak_open = 0
    # Kept separately from *frame_iter* so the early break below can shut
    # the decoder down explicitly rather than leaving an ffmpeg process
    # to a garbage collection that a live traceback can delay.
    if frames is not None:
        decoder: Generator[np.ndarray, None, None] | None = None
        frame_iter: Iterator[np.ndarray] = frames
    else:
        decoder = _iter_bgr_frames(video_path)
        frame_iter = decoder

    # Publishes this video's position to a parallel run's progress.txt;
    # a no-op outside one.  Without it a crops export under --parallel
    # shows as queued for its whole run, since it never enters the
    # overlay render loop that normally reports.
    from yoto._progress import make_status_updater

    status_update = make_status_updater(video_path, last_pos + 1)

    logger.info(
        "Exporting %d clip(s) for %d tag(s) at %dx%d px from %s "
        "(decoding %d frame(s))",
        n_segments,
        len(wanted),
        size,
        size,
        source_name,
        last_pos + 1,
    )
    if n_bridged_total:
        logger.info(
            "Bridged %d frame(s) across gaps where the tag reappeared "
            "within %.2f of the window",
            n_bridged_total,
            bridge_fraction,
        )

    # Opened on the first frame, not before it: the decoder logs which
    # backend it picked as it starts, and that line would land in the
    # middle of the bar.
    progress: Any = None

    try:
        for pos, bgr in enumerate(frame_iter):
            if pos >= len(index):
                break
            if progress is None:
                progress = tqdm(
                    total=last_pos + 1,
                    desc=f"Cropping {source_name}",
                    disable=bool(os.environ.get("YOTO_NO_PROGRESS")),
                )
            status_update(pos + 1)
            progress.update(1)

            for tag_id, start, end, n_interp, n_bridged in opening.get(pos, ()):
                first_frame = int(index[start])
                last_frame = int(index[end])
                name = (
                    f"tag{tag_id:04d}__{stem}__"
                    f"f{first_frame:06d}-{last_frame:06d}.mp4"
                )
                open_clips[tag_id] = _Clip(
                    os.path.join(clips_dir, name),
                    tag_id,
                    first_frame,
                    last_frame,
                    n_interp,
                    n_bridged,
                    size,
                    fps,
                )
            peak_open = max(peak_open, len(open_clips))

            for tag_id, clip in list(open_clips.items()):
                clip.write(crop_centred(bgr, xs[tag_id][pos], ys[tag_id][pos], size))
                if int(index[pos]) >= clip.end_frame:
                    clip.close()
                    rows.append(
                        {
                            "clip": os.path.basename(clip.path),
                            "tag_id": clip.tag_id,
                            "source_video": source_name,
                            "start_frame": clip.start_frame,
                            "end_frame": clip.end_frame,
                            "n_frames": clip.n_written,
                            "n_interpolated": clip.n_interpolated,
                            "n_bridged": clip.n_bridged,
                            "crop_size_px": size,
                        }
                    )
                    del open_clips[tag_id]

            if pos >= last_pos and not open_clips:
                break
    finally:
        if progress is not None:
            progress.close()
        if decoder is not None:
            decoder.close()
        # A clip left open means the source ran short of its track; keep
        # what was written rather than discarding the whole export.
        for tag_id, clip in open_clips.items():
            clip.close()
            rows.append(
                {
                    "clip": os.path.basename(clip.path),
                    "tag_id": clip.tag_id,
                    "source_video": source_name,
                    "start_frame": clip.start_frame,
                    "end_frame": clip.start_frame + clip.n_written - 1,
                    "n_frames": clip.n_written,
                    "n_interpolated": clip.n_interpolated,
                    "n_bridged": clip.n_bridged,
                    "crop_size_px": size,
                }
            )

    rows.sort(key=lambda r: (r["tag_id"], r["start_frame"]))

    # This video's own rows, written where a re-run overwrites them
    # rather than adding to them.  The whole-recording index is then
    # rebuilt from every part, which is also why two parallel workers
    # never contend: each owns one part file.
    parts_dir = os.path.join(out_dir, PARTS_SUBDIR)
    os.makedirs(parts_dir, exist_ok=True)
    _write_atomic(os.path.join(parts_dir, f"{stem}.csv"), _rows_to_csv(rows))
    manifest_path = rebuild_manifest(out_dir)

    total_frames = sum(int(r["n_frames"]) for r in rows)
    logger.info(
        "Wrote %d clip(s), %d frames total, peak %d concurrent encoder(s) -> %s",
        len(rows),
        total_frames,
        peak_open,
        clips_dir,
    )
    return manifest_path
