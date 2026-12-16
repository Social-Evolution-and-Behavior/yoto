# Changelog

## Unreleased

### Added

- **`yoto live-hub`**: one page for every Motif camera, laid out like
  Motif's own. Each connected camera runs its own `yoto live` (own model,
  own port); Record all, one parameter file for all cameras, a GPU/CPU/RAM/
  disk monitor with per-camera frame rates, and a tile per camera that
  opens its own page. Ctrl-C never stops a recording.
- `yoto live`: a **tracking area** (detections outside it are ignored live;
  saved data keeps everything) and **several alert zones** acting as one,
  each deletable on its own from a list. Old single-zone files still load.
- `yoto live`: the overlay starts with tag ids only (YOLO boxes and tag
  quads off); the YOTO logo in the page header.
- `make install-apriltag` (`scripts/install_apriltag.sh`) builds and
  installs the LSEB AprilTag fork into the active environment in one step;
  `make install-all` installs yoto and then AprilTag.
- `motifapi` (and `pyzmq`, which its frame stream needs but does not
  declare) are now dependencies, so `pip install` brings
  everything `yoto live` needs for Motif cameras. The browser's webcam probe
  no longer opens video devices that do not exist, and keeps OpenCV quiet.
- `yoto live` reaches the Motif on its own computer with no key file: for
  `localhost` it asks Motif for the key (`recnode-apikey`), and the
  browser lists the local cameras.
- **Tag classifier in `yoto live`.** `--tag-classifier MODEL.PT` reads
  every YOLO box: a confident read gives a tag a position where AprilTag
  failed (and counts toward the zone alert's time in zone), fills the
  classifier contradicts are refused, and every box's answer is saved
  (`_yolo` columns plus `_clf_logits.npz`) for `clean`. The page shows how
  often it agrees with AprilTag. Runs on the GPU or the CPU; the
  classifier must match the session's tag family.
- **Number of tags in `yoto live`.** `--nb-tags N` shows tags seen and
  missing, and lets the classifier admit a tag AprilTag never decodes
  when its reads are consistent (at most the missing number; removable
  from the page).
- **`yoto live` — real-time tracking.** Runs the same YOLO + AprilTag
  detection as `detect` on a camera stream. Sources are
  `motif://<host>/<serial>`, a webcam index, or an `rtsp://` /
  GStreamer URL. Output is a standard raw pickle plus `_yolo` sidecar in
  `<recording>/tracking/raw_data/`, derived from the Motif recording's
  own path, so `clean` and `render` work on a live session unchanged.
  The pickle's frame axis is session-relative (`yoto_frame_offset`
  records the camera frame it was rebased from), so dropped frames are
  explicit gaps rather than a compressed timeline. `--save-tracking
  False` runs the session without writing anything. See
  [the live guide](guides/live.md).
- **A browser view for `yoto live`.** Served by default on
  `127.0.0.1:8000`: discovers Motif cameras and local webcams, starts and
  stops sessions, and shows the live overlay with adjustable scale and
  quality plus a full-resolution PNG snapshot. Costs nothing when no tab
  is watching — frames are only copied and encoded while the video is on.
  Closing the tab leaves the session running. `--serve False` keeps the
  purely headless behaviour. See [the live guide](guides/live.md).
- `yoto live`'s status line and summary now report **captured** fps
  alongside **processed** fps, so a network-capped stream is
  distinguishable from a detection bottleneck.
- **Live parameter tuning in the browser.** The enhancement stages and
  YOLO thresholds apply on the next frame; the AprilTag decoder
  parameters rebuild the decoder in the background (about 0.4 s on
  `tag36ARTag`) without interrupting tracking. If the new combination is
  one AprilTag rejects, the rebuild fails and the panel reports it, with
  tracking left on the previous decoder. Weights and tag family are
  read-only and need a restart. Parameters lock while a session is
  saving, with an explicit unlock that records
  `yoto_params_changed_midrun` and a change log in the output file.
- **Recording start/stop from the browser.** Starting a recording
  restarts tracking onto it so the pickle always matches its video. If
  the camera is already recording — including from the Motif web
  interface — Start Recording attaches to that recording instead of
  starting a second one.
- **Zone alert for `yoto live` (Slack).** Draw a rectangle, ellipse or
  polygon on the page; the first tagged ant (or one from a watch list)
  that stays inside for the set **time in zone** (`dwell_s`) sends one Slack message. Read
  tags and confident YOLO fills count, predictions only pause the timer.
  Re-arm by a button or automatically once the zone is empty (a confident
  YOLO box still counts as an ant). Zone and settings save to a JSON
  file (`--alert-file`), events go to `<stem>_alerts.csv`, replays are
  marked `[REPLAY]`. Sending runs on its own thread and never slows
  tracking. See [the live guide](guides/live.md#zone-alert-slack).
- **Tag family menu in `yoto live`.** The Parameters panel now picks the
  tag family from the families the decoder knows, and a change rebuilds
  the decoder without restarting (`max_tag_id` follows the family when
  it was still at the old default). The other fixed-choice knobs (the
  enhancement stages, `tone_map`, the upscale method) are menus too;
  they were shown read-only before.
- **Parameter files for `yoto live`.** Save and Load in the Parameters
  panel write every parameter (tag family and YOLO weights included) to a
  JSON file and apply one back; Load also takes any AprilTag preset file.
  `--params-file PATH` starts a session from one.
- **`yoto live` page layout and zone drawing.** Parameters sit under
  Camera and the zone alert under Counters, with the drawing controls at
  the top of the zone box. Clicks are marked on the video while drawing.
  An ellipse is fitted through four or more points clicked around its
  edge. Save and Load open the desktop file dialog.
- **`yoto live` keeps the last 5 status lines on the terminal** instead of
  scrolling forever (`--status-lines N`, `0` for every line). Warnings and
  log messages printed in between are kept, and output to a file still
  gets every line.

### Fixed

- **`yoto live` no longer OOMs on attach.** The persisted pickle's
  frame axis is now rebased to start at 0 instead of the camera's
  absolute (lifetime) frame count, so attaching to a camera already
  deep into a recording no longer makes `clean` allocate a frame axis
  sized to that count.
- **A stuck flush (e.g. a full disk) no longer leaks memory.** The
  flush retry timer now advances even when a flush fails, and buffered
  rows are capped so a persistent failure degrades instead of growing
  memory without bound.

### Changed

- `yoto train train-classifier --dataname` now defaults to
  `_apriltagDetect14`, like every other command, instead of stopping the
  calibrate stage with an error.

- **`yoto live` fills gaps with `clean`'s motion fill.** The same code as
  the default `clean` (forward pass only), shared so fixes reach both. On
  a raid video it put the right tag back on 99% of hidden decodes, against
  70% for the old live fill. `--track-window`, `--track-fill-multiplier`,
  `--track-fill-max-chain` and `--track-fill-max-drift` are no longer
  used (still accepted, with a note).

- **`yoto live`'s browser controls follow the camera, not the session.**
  **Start** now opens the camera and runs detection without writing
  anything, so parameters can be tuned before committing to a recording;
  **Start Recording** takes the optional recording name passed to Motif
  and a "save tracking data" checkbox, which moved off Start. With an
  output folder and a recording, tracking now lands in
  `<folder>/<recording name>/tracking/`, so a yoto running on another
  machine keeps recordings apart instead of writing beside the video.

- **`yoto live` no longer stops a recording automatically.** Previously a
  recording it started was stopped on every exit path, including a
  crash. The video is the irreplaceable artifact, so it is now stopped
  only by the explicit Stop Recording control — not on Ctrl-C, a bounded
  run finishing, a stall, or a failure. The exit message names any
  recording left running.
- **`yoto detect --help` lists its flags in a new order.** Pulling the
  flags shared with `yoto live` into one place moved the five
  video-file-only flags (`--use-nvdec`, `--parallel`, `--video-nb`,
  `--batch-size`, `--save-quads`) to the end of the listing instead of
  interleaved among the shared ones. No flag, type, default, help text,
  or behaviour changed — only where it appears in `--help`.

## v1.2.0 — 2026-12-04

A tag classifier that reads the tags AprilTag cannot, and a reworked clean
built to use it.

### Added

- **`detect --tag-classifier MODEL.PT` — a second tag reader.** A CNN reads
  every YOLO box on the GPU, alongside the AprilTag pass, frame by frame.
  Its answer per box goes into the `_yolo` sidecar (`clf_tag_id`,
  `clf_confidence`, `clf_tag_prob`, `clf_tag_logit`, `clf_bit_margin`) and
  its raw bit logits into a new `<stem>_clf_logits.npz` sidecar. Nothing is
  substituted at detect time: the main pickle stays AprilTag-only, and
  `clean` decides what to trust. `--tag-classifier-tta` averages over four
  rotations; `--allowed-ids` restricts the codebook to the ids printed for
  the colony. Fast pipeline only. See
  [the detection guide](guides/detection.md#key-flags).
- **`yoto train train-classifier` — train the classifier on your own
  recordings.** Three stages: a synthetic pool built from a testset's
  decoded tags, training (one model per `--seeds`), and calibration of the
  confidence threshold at 99% precision on one video. The result,
  `tag_classifier.pt`, carries its threshold (`threshold_99`), the ids it
  had real crops for, and its full provenance. No model is bundled; pass
  the checkpoint's path to `detect`. See
  [the training guide](guides/training.md#training-the-tag-classifier).
- **`yoto clean --clean-mode default|prototype|legacy`.** Three cleans live
  side by side, and every clean pickle records which one made it
  (`yoto_clean_mode`). `legacy` is the v1.1.0 clean, frozen, for
  reproducing earlier output. `prototype` is the classic chain matcher,
  with the classifier's tracklet registry under `--clf-verify True` and the
  long-gap stage under `--clf-long-gaps True`. A flag the chosen mode does
  not use is refused rather than ignored. See
  [the cleaning guide](guides/cleaning.md#clean-modes).
- **`--nb-tags N`** gives `clean` the number of tags in the colony: the
  summary reports ids found against it, names the ids just below the
  detection floor, and (with the classifier) lets the clean look for the
  missing ones.
- **Body heading.** Default mode writes `heading` (toward the ant's head,
  whatever way the tag was glued) and `heading_src` columns per tag.

### Changed

- **`yoto clean` runs the new default clean.** Every threshold is in tag
  sides, so a different camera distance needs no new settings, and fast
  ants (a raid) and still ants (a packed nest) are handled by the same
  settings, with no `--tag-size-multiplier` to choose:
  - *Motion fill:* each tag is tracked with a position and a velocity, and
    the search for its next YOLO box is centred on where the ant should be
    now, reaching further ahead of the ant than beside it. The velocity is
    trusted once it has predicted the ant's moves, so a running ant stays
    followed through a decode and an ant wobbling on the spot does not
    drift. Forward and backward passes are merged conservatively.
  - *Speed checks judged against the ant itself:* misreads, classifier
    reads and the finished tracks are checked against a speed bound that
    also allows 1.5x the ant's own recent speed, so a sprinting ant is
    kept while a teleport is still cut. A read (decode or confident
    classifier read) is never trimmed by a speed check.
  - *Look-alike spots:* a fixed spot holding a YOLO box in at least 25% of
    the frames, where no tag is ever decoded, is set aside instead of
    being filled as an ant.
  - *With the classifier:* confident reads start fills inside long gaps, a
    box read as another tag is never given to this one, ids below the
    detection floor that the classifier reads as one coherent animal are
    admitted, and with `--nb-tags` a tag that is never read can be tracked
    under a placeholder id (10000 upwards).

  Use `--clean-mode legacy` to get v1.1.0 output.
- **Detection floor relative to the recording.** A tag id is kept when it
  is decoded in at least 0.5% of the frames (`--min-detection-frac`),
  instead of a fixed 100 detections; `--min-detections` still sets an
  absolute floor. Legacy mode keeps 100.
- **Short gaps up to 10 frames** are interpolated in default mode
  (`--interp-limit`, 5 in prototype and legacy), unless crossing the gap
  would be too fast for the ant or the line passes over another tag.

## v1.1.0 — 2026-11-03

### Added

- **`yoto render --crops` — one video per tag.** Exports a small clip per
  animal, cropped to a window the size of the animal and centred on its
  tag, for feeding a frame-label behaviour classifier. The source video
  is decoded once for all tags. A clip covers an unbroken run of tracked
  frames and ends at the first frame with no position, so every exported
  frame holds a real observation; `--crop-min-frames` (default 64) drops
  runs too short to annotate. The window is sized from the recording —
  `--ant-size` (default 3 mm) through the `yoto_mm_per_px` scale written
  by `clean --tag-size`, or the measured tag side scaled against
  `--tag-size` — with `--crop-size` as an explicit override. Clips land
  in `<recording>/tracking/crop_video/<dataname>/clips/` beside a
  `manifest.csv` mapping each one back to its tag, source video and
  frame range. See [the video guide](guides/video.md#per-tag-crop-videos).
- **`render --crops --crop-bridge`** keeps a clip running across a gap
  when the tag reappears well inside the window it was last seen in —
  the animal plausibly never left the crop, so the missing centres are
  interpolated instead of cutting the clip in two. Off by default, since
  the position during the gap is a guess; `--crop-bridge-fraction`
  (default 0.75) sets how far inside the window a return must land, and
  `manifest.csv` counts each clip's bridged frames in `n_bridged`.

### Changed

- **`yoto render` now renders the videos that have tracking, instead of
  reporting a missing pickle for every video that does not.** A
  recording is routinely tracked in part — a subset of its chunks
  detected, or a run still in progress — so pointing `render` at the
  recording directory used to print one error per untracked video and
  bury the ones that worked. It now works from the pickles that exist,
  the way `clean` does, printing a single line for what it skipped.
  `--pkl` still names a pickle outright, and `--raw` requires a raw one.

- **The default `--max-tag-id` for the ARTag family is now 239** (was
  237), so IDs 238 and 239 are kept instead of discarded as
  out-of-family misdecodes. Other families are unchanged at 999. Pass
  `--max-tag-id` to override; the value a run used is recorded in the
  pickle as `yoto_max_tag_id`.

### Fixed

- **`yoto train compare-presets --testset-dir` no longer crashes on its
  own default column.** The detect pipeline stores the unsharp kernel as
  a `(width, height)` pair while a preset JSON stores one number, and
  `compare-presets` merges the two to show what `yoto detect` would
  actually run -- so the evaluation raised `TypeError` on the
  `default[...]` column before measuring any preset. The shared
  preprocessing step now accepts either form, as the detect pipeline
  already did.

- **`render --debug` and `--quads` no longer print a `RuntimeWarning` per
  tag.** A cleaned pickle carries corners only on `ORIGINAL` rows, and the
  overlay cast every row to integer pixels before discarding the empty
  ones -- so a render of a well-tracked video opened with two dozen
  `invalid value encountered in cast` warnings that buried the decoder and
  encoder lines. Only the corners actually drawn are cast now.

- **`yoto detect --parallel` no longer crashes once its workers finish.**
  The crop index rebuild that closes a parallel `render --crops` run had
  been attached to `detect`, which has no `--crops` flag, so a parallel
  detection raised `AttributeError` on exit — after every video had
  already been written, losing only the summary.

- **`yoto train build-testset --video-nb` no longer fails on videos you
  did not select.** The ground-truth lookup ran before the selection was
  applied, so a recording whose early videos had no pickle refused the
  whole command while naming a video that was never asked for.

## v1.0.0 — 2026-08-15

First stable release. It closes the two remaining TODOs from the 0.x line —
a semi-automatic retraining pipeline and a documented analysis API — and
changes the on-disk storage format for every pipeline pickle.

Every pickle written by earlier versions still loads. Nothing needs to be
re-detected or re-cleaned.

### Highlights

- **`yoto train`** — a tool suite for retraining the two things `detect`
  depends on: the AprilTag preset and the YOLO weights.
- **`yoto.io`** — a documented loading API (`load_data`, `load_corners`) so
  analysis code never touches the storage layout directly.
- **Smaller, faster pickles** — zstd compression plus flat float32 corner
  columns. A raw pickle drops from 126 MB to 46 MB and its write from 4.9 s
  to 0.06 s.
- **pretrained yolo model ship with the package** — `--yoloweights` is now optional.

### Breaking changes

- **Raw detection pickles are long format.** `detect` now writes one row per
  decoded detection, with plain `tag_id` / `center_x` / `center_y` / corner
  columns indexed by frame number, instead of a wide `(tag_id, metric)`
  MultiIndex. `clean` pivots to wide internally (`_ensure_wide`) and accepts
  either shape, so old raw pickles still clean. `clean` output is unchanged
  in shape: still wide `(tag_id, metric)`.
- **Corners are eight flat `float32` columns** (`c0x` … `c3y`, in the
  AprilTag `lb-rb-rt-lt` order) rather than one object-dtype `corners` column
  holding a `(4, 2)` array per cell. The object column boxed a separate small
  ndarray per detection, costing ~2.6x the bytes of the coordinates and
  dominating read/write time. `float32` resolves a 4512 px coordinate to
  ~0.00024 px, far finer than AprilTag's sub-pixel accuracy.
  **Read corners with `yoto.io.load_corners(df, tag_id=None)`**, which returns
  `(n, 4, 2)` from either format. `constants.COL_CORNERS` still exists for
  reading legacy pickles but nothing writes it any more.
- **Pipeline pickles are zstd-compressed** and written as `.pkl.zst`
  (`PICKLE_EXT`). pandas infers the codec from the extension, so
  `pd.read_pickle(path)` needs no extra argument. Every reader accepts both
  `.pkl.zst` and plain `.pkl` (`PICKLE_EXTS`), and old files are never
  rewritten. Use `yoto.io.strip_pickle_ext()` rather than
  `os.path.splitext()` on a pickle path, and `yoto.io.find_pickle(base)` to
  resolve a path across extensions.
- **`clean --snap-multiplier` is now `--tag-size-multiplier`** (Python:
  `snap_multiplier` → `tag_size_multiplier`), and its meaning changed. The
  YOLO-fill search radius is `median_tag_side_px * tag_size_multiplier` — a
  radius derived from the measured tag size in pixels, not from a percentile
  of how far ants move between frames. `DEFAULT_SNAP_MULTIPLIER` and
  `DEFAULT_GOOD_TRACK_PERCENTILE` are gone, replaced by
  `DEFAULT_TAG_SIZE_MULTIPLIER`. The former `_compute_snap_threshold` is now
  `_compute_max_move_px`, kept only as an informational metric.
- **Step-6 sub-steps relabelled contiguously.** The letters skipped `6b`, a
  leftover from a removed step. They are now `6a`–`6e`, which renames the
  `--debug-snapshots` files: `step6c_after_prune` → `step6b_after_prune`,
  `step6d_after_rechain` → `step6c_after_rechain`, `step6f_after_jump` →
  `step6e_after_jump`. Anything reading snapshots by filename needs updating.
- **`examples/load_clean_folder.py` row index changed** from
  `(source, frame)` to `(frame, source, video_frame)`, matching `load_data`:
  `frame` is a global monotonic counter across the folder, `source` is the
  video stem, `video_frame` is the original per-video frame number.

### Added

#### `yoto train` — retraining and tuning

A new sub-command group. Everything writes under
`<recording>/tracking/training/`, alongside `raw_data/`, `clean_data/` and
`video_output/`. Full workflow in `docs/guides/training.md`.

- `train build-testset` — samples frames, runs YOLO, writes cropped tag
  composites plus a per-video `manifest.json` of the tag IDs actually
  present, which is the ground truth every later step scores against.
  `--gt-source clean|yolo|auto` selects where that ground truth comes from;
  `yolo` is the cold-start path for footage where nothing decodes yet.
  `--sample-strategy mixed` (default) splits frames between the
  highest-visibility ones and an even spread, so a preset cannot look good
  purely by being scored on easy frames.
- `train subsample-testset` — cuts a testset down so an Optuna trial, which
  scores the whole set once per trial, stays affordable.
- `train optimize-preset` — Optuna search over AprilTag decoder parameters,
  with pruning, a speed/recall trade-off (`--speed-weight`,
  `--speed-floor-recall`), resumable studies (`--storage`, `--study-name`),
  seedable starting points (`--seed-params`), and trial export
  (`--export-trial`, `--trials-csv`). Requires the new `tune` extra.
- `train compare-presets` — parameter table plus a decode comparison across
  preset JSONs, showing by default what `yoto detect` would actually use
  (presets merged onto pipeline defaults) rather than the raw JSON.
- `train build-yolo-dataset` — runs AprilTag over full frames to propose tag
  candidates, then serves a browser review UI (FastAPI + uvicorn) to accept
  or reject them and export a YOLO training set. `--frame-select best-worst`
  keeps the set from being all easy cases; `--precompute-only True` lets a
  headless machine do the work and a workstation do the review.
- `train build-crop-dataset` — reorganises `build-testset` crops into an
  ImageFolder / Ultralytics-classification layout for training a classifier
  that reads tags YOLO found but AprilTag could not decode. Splits **by
  experiment**, not by crop, because crops from one recording are correlated
  enough that a per-crop split leaks into training. `--symlink True` avoids
  copying entirely, which matters on NFS where per-file latency dominates.

New modules behind it: `yoto/tuning/{testset,optimize,viz,crop_dataset,preprocess}.py`
and `yoto/tuning/yolo_dataset/` (builder, FastAPI server, static review UI).

#### Data loading API

- New `yoto.io` module, exported from the package root: `load_data`,
  `load_corners`, `corner_row`, `corner_tag_ids`, `has_corners`,
  `find_pickle`, `is_pickle`, `strip_pickle_ext`.
- `load_data(path, dataname, video_nb, corners)` loads a whole recording's
  clean pickles as one DataFrame, or a single video's, with a
  `(frame, source, video_frame)` row MultiIndex and merged `.attrs`
  (including `attrs["scale"]`, the median mm/px). `corners=False` drops the
  corner metrics, which roughly halves the loaded frame — a whole recording
  rarely fits in RAM otherwise. `video_nb` loads one video at a time.
- `clean_video()` is now public and exported: cleans a single raw pickle (or
  a video path, resolving the pickle itself), discovers the `_yolo` sidecar,
  and writes to `tracking/clean_data/` — the Python mirror of `yoto clean`.

#### CLI

- `detect --no-enhance` — skip all image enhancement, including preset
  pre-stages, and decode the raw grayscale crop. For diagnostics and
  already-clean input.
- `clean --parallel N` — GNU parallel batch cleaning, matching `detect` and
  `render`.
- `--yoloweights` is now optional everywhere. Default weights resolve, in
  order, from the `YOTO_WEIGHTS` env var, the copy bundled in the installed
  package, the source-tree `models/`, and `./models/` (`DEFAULT_WEIGHTS`).
  The wheel force-includes `models/detect34.pt` at
  `<site-packages>/yoto/models/detect34.pt`, so an installed `yoto` finds it
  from any working directory.
- `--video-nb` accepts a single index, a comma list, and/or inclusive ranges
  (`0-4,10`) on `detect`, `clean`, `render` and `train build-testset`.

#### Constants

Filesystem layout (`TRACKING_DIR`, `TRACKING_SUBDIRS`, `TRAINING_SUBDIR`,
`TESTSET_SUBDIR`), file discovery (`VIDEO_EXTENSIONS`, `IMAGE_EXTENSIONS`),
storage (`CORNER_COLS`, `CORNER_DTYPE`, `PICKLE_COMPRESSION`, `PICKLE_EXT`,
`PICKLE_EXTS`), `DEFAULT_DATANAME`, and `DEFAULT_WEIGHTS`.

### Fixed

- **Duplicate `(frame, tag_id)` decodes are resolved by trajectory
  continuity.** A physical ant carries one tag, so two decodes of the same ID
  in a frame mean at most one is genuine. `_resolve_duplicate_ids` keeps the
  candidate closest to the position interpolated from frames where that tag
  decoded exactly once, instead of blindly keeping the first row. All
  occurrences are still preserved in the raw pickle.
- `render --quads` and the debug quad overlay read corners through
  `load_corners`, so they work with both storage formats, and quad
  extraction is vectorised rather than per-cell.

### Documentation

- New **Training and Tuning** guide (`docs/guides/training.md`) and **Tuning
  API** reference (`docs/api/tuning.md`).
- New **Data Loading API** reference (`docs/api/io.md`).
- Detection guide documents the long-format output, corner storage, and
  compression, with the measured size/time numbers.
- Cleaning guide documents the output format and the ORIGINAL-only corner
  invariant.
- Quickstart covers `--video-nb`, `--conf` / `--iou`, the retraining step,
  and loading a whole experiment with `load_data` / `load_corners`.
- Logo added to the README, the docs index, and the MkDocs header/favicon;
  header logo sizing fixed so it no longer overhangs the tab bar on scroll.
- MkDocs excludes working documents (`*/specs/`, `*/plans/`) from the built
  site.
- Install instructions corrected: the user-facing install is `pip install .`,
  with no extras needed to run the pipeline. `-e` and `pre-commit install`
  moved into a "Developing YOTO" section that explains what each actually
  does. Fixed two broken links in the docs index that pointed at
  `docs/guides/…` from inside `docs/`.
- New **Installing the AprilTag library** section: the build-from-source
  steps, including the `CMAKE_INSTALL_PREFIX` and `Python3_EXECUTABLE` flags
  that install the wrapper into the active environment instead of
  `/usr/local`, where it lands outside the environment's `sys.path` and
  `import apriltag` fails despite a successful build.

### Packaging

- **`pip install .` is now the complete runtime install.** `fastapi`,
  `uvicorn[standard]`, `zstandard`, `torch`, `pynvvideocodec`, `optuna` and
  `plotly` are all core dependencies. Previously `detect` crashed on a plain
  install with `ModuleNotFoundError: PyNvVideoCodec` — it defaults to
  `--use-nvdec True` and imports the module unconditionally — and
  `train optimize-preset` needed a separate extra.
- The `fast` extra is now **`engines`** and holds only `tensorrt` and
  `onnxruntime-gpu`, for `.engine` / `.trt` / `.onnx` weights. The old name
  also collided with the `fast` *pipeline* (`--pipeline fast`,
  `run_detection_fast`), which is core and always available. The `tune` extra
  is gone.
- Wheels bundle the default YOLO weights.
- mypy ignores missing imports for `pandas.*` and `tqdm.*`; the stub packages
  surface hundreds of errors under a non-strict config for no real safety
  win.
- Trove classifier raised to `Development Status :: 5 - Production/Stable`.
- `.gitignore` covers `runs/` and repo-root `*.txt` scratch files.

### Tests

Six new unit-test modules — `test_io.py`, `test_corner_storage.py`,
`test_crop_dataset.py`, `test_yolo_dataset.py`, `test_testset_yolo_mode.py`,
`test_optimize_image.py` — plus corner-provenance coverage in
`test_cleaning.py` and format updates in `test_detection.py`. 233 tests pass.

## v0.10.1 and earlier

See the [release history](https://github.com/Social-Evolution-and-Behavior/yoto/releases).
