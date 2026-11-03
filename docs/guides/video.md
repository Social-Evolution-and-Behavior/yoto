# Video Overlay

Render annotated videos showing tag labels and motion trails.

## Usage

### Command line

```bash
# Single video — pickle is auto-resolved from <recording>/tracking/clean_data/
yoto render /path/to/experiment.mp4

# Half-resolution H.264 preview
yoto render /path/to/experiment.mp4 --scale 0.5 --codec h264

# Batch over a directory tree, 3 workers in parallel
yoto render /path/to/recordings/ --parallel 3

# Render the raw (uninterpolated) detections
yoto render /path/to/experiment.mp4 --raw --no-trails

# Highlight specific tags (bold red labels by default).
# IDs can be space- or comma-separated; both forms can be mixed.
yoto render /path/to/experiment.mp4 --highlight-ids 42,87,103
yoto render /path/to/experiment.mp4 --highlight-ids 42 87
yoto render /path/to/experiment.mp4 --highlight-ids 42 --highlight-color yellow
yoto render /path/to/experiment.mp4 --highlight-ids 42 --highlight-bold False
```

### Python API

```python
from yoto.video import render_overlay_video

render_overlay_video(
    "/path/to/experiment.mp4",
    cleaned_dataframe,
    id_list,
    scale=0.5,                  # half-resolution output
    short=True,                 # first 2000 frames only
    codec="auto",               # "auto" (HEVC first), "hevc", or "h264"
    highlight_ids={42, 87},     # set / list / iterable of tag IDs
    highlight_color=(0, 0, 255),  # BGR triple (default: red)
    highlight_bold=True,        # thicker label stroke for highlighted tags
)
```

## Features

- **Per-tag coloured trails** with thickness ramp (thin = old, thick = recent)
- **Tag ID labels** drawn at each detection position
- **Tag highlighting** — `--highlight-ids` redraws a subset of labels with a configurable color and an optional bold stroke, useful for calling out individuals of interest in a busy colony
- **Frame counter** and visible-tag count overlay
- **3-thread pipeline** (ffmpeg decode → draw → ffmpeg encode) with
  YUV420 pipes — ~2-3× faster than a single-threaded
  `cv2.VideoWriter` loop
- **GPU-accelerated** decode (`-hwaccel cuda`) and encode
  (`hevc_nvenc` / `h264_nvenc`), with automatic CPU fallbacks
- **Scalable output** — reduce resolution for quick previews

## Highlight Flags

| Flag | Default | Effect |
|------|---------|--------|
| `--highlight-ids` | *(none)* | Tag IDs to highlight. Space- or comma-separated, mixable: `--highlight-ids 42 87`, `--highlight-ids 42,87,103`, `--highlight-ids 42,87 103` |
| `--highlight-color` | `red` | Label color for highlighted tags. Named (`red`, `green`, `blue`, `yellow`, `cyan`, `magenta`, `white`, `black`) or `R,G,B` triple in 0–255 (e.g. `255,128,0`) |
| `--highlight-bold` | `True` | Draw highlighted labels with a thicker stroke (~1.6× the regular weight). Set `False` to keep normal weight and change only the color |

## Architecture

```
reader thread          main thread              writer thread
(ffmpeg CUDA decode)   (YUV↔BGR + drawing)      (pipe I/O, GIL-free)
         │                      │                       │
         └── YUV420 ndarray ────▶ cv2 overlays ────────▶ ffmpeg encoder
```

YUV420 halves pipe bandwidth vs BGR24. Conversions are pinned to the
main thread so the writer's pipe write fully overlaps with drawing.

## Codec Selection

The `codec` argument (CLI: `--codec`) picks the encoder family:

| Value   | Candidate order                              | Notes                               |
|---------|----------------------------------------------|-------------------------------------|
| `auto`  | `hevc_nvenc` → `h264_nvenc` → `libx264`      | Default. Smallest files.            |
| `hevc`  | `hevc_nvenc` → `libx264`                     | Same as auto minus h264_nvenc.      |
| `h264`  | `h264_nvenc` → `libx264`                     | Smooth VLC playback; ≤4096 px wide. |

Each candidate is validated with a short burst of blank frames before
the real render starts — NVENC device-capability failures manifest
only after the first buffered frame, so a single-frame probe would let
a broken encoder through.

## Per-Tag Crop Videos

`--crops` exports one small video per tag instead of a single overlay
video, cropped to a window the size of the animal and centred on its
tag. It is meant for feeding a frame-label behaviour classifier.

```bash
# One clip per ant per tracked stretch, no overlay drawn
yoto render /path/to/recording --dataname apriltagDetect14 --crops

# Only two ants, and keep clips down to 2 s at 10 fps
yoto render /path/to/recording --crops --crop-tag-ids 42,105 --crop-min-frames 20
```

Output lands beside the other tracking products:

```
<recording>/tracking/crop_video/<dataname>/
├── clips/
│   ├── tag0042__000000__f000000-000899.mp4
│   └── tag0042__000000__f001200-002399.mp4
├── manifest.d/             # one CSV per source video, the index's parts
└── manifest.csv
```

`clips/` holds nothing but videos, so it can be handed straight to a
tool that expects a folder of videos and nothing else. `manifest.csv`
sits outside it and records, per clip, the tag, the source video, and
the first and last frame it covers — that is the only way back from a
clip to a moment in the recording.

### A clip stops at a gap

A clip covers an unbroken run of frames where the tag has a position.
At the first frame with none, the clip ends; the next run starts a new
clip. So every exported frame shows the animal where the tracking says
it was.

This matters because frame-label models read a window of consecutive
frames and match one label per decoded frame. Skipping the missing
frames inside one file would keep the frame count right while splicing
together two moments minutes apart; padding them with black frames
would demand a behaviour label for an image with no animal in it.
Cutting avoids both.

Interpolated and YOLO-filled positions do **not** cut a clip — the
animal is visibly there and the window is usable. Only genuinely absent
data does. Since `clean` already bridges short gaps, clips usually run
long. `manifest.csv` records how many frames of each clip came from
something other than a decode, in `n_interpolated`.

`--crop-min-frames` (default 64) drops runs too short to be worth
annotating. Clips also do not span source videos, so an animal tracked
across `000000.mp4` into `000001.mp4` gets one clip per file.

### Re-running an export

Exporting a video again replaces that video's output: its rows in
`manifest.csv` and its clip files. Only that video's — a sibling chunk
exported earlier is untouched, so a run interrupted halfway can simply
be restarted.

The index is assembled from one small CSV per source video under
`manifest.d/`, which is also why two `--parallel` workers never
contend: each owns its own file. `manifest.csv` is rebuilt from them,
and that folder can be ignored unless you are debugging.

### Bridging a gap the animal never left

`--crop-bridge` keeps a clip running across a gap when the tag
reappears **well inside** the window it was last seen in. If an ant
vanishes for four seconds and comes back ten pixels from where it was,
it almost certainly stayed in the crop the whole time: the missing
positions are filled by a straight line between the two known ones and
the clip runs on, rather than being cut into two shorter clips that an
annotator has to label twice.

Those bridged frames are still real video of the animal — it was there,
just not detected — so the clip stays continuous in time and every frame
still deserves a label. Only the centre is a guess, which is why the
option is **off by default** and why `manifest.csv` counts the bridged
frames of each clip in `n_bridged`.

`--crop-bridge-fraction` (default 0.75) sets how far inside the window
counts as "well inside": the tag must come back within the middle three
quarters, leaving an eighth of the window as a border on each side. A
tag that reappears out at the border may well have left the crop and
wandered back, so that gap still cuts. Pass `1.0` to accept a return
anywhere still inside the window.

There is deliberately no limit on how long a bridged gap may be. `clean`
has already interpolated every gap short enough to trust, so any gap
left at this stage is a long one, and the only question worth asking is
the spatial one: did the animal stay in frame?

```bash
yoto render /path/to/recording --dataname New_v0.11 --crops --crop-bridge
```

### Only the tracked videos are rendered

Pointed at a recording directory, `render` skips videos with no pickle
for the `--dataname` you asked for and says how many it skipped, so a
partly-tracked recording renders what it can:

```
Skipping 283 video(s) with no '_New_v1.0.1' pickle
Rendering 32 video(s) sequentially
```

### Window size

The crop window is measured from the recording, not assumed. `yoto
clean --tag-size 0.4` stores a `yoto_mm_per_px` scale on the clean
pickle, and `--ant-size` (default 3 mm, a clonal raider ant) is
converted straight to pixels through it. Without that scale, the window
falls back to the measured median tag side scaled by `--ant-size` over
`--tag-size` — a 0.4 mm tag measuring 18 px makes a 3 mm window 135 px.
`--crop-size` overrides both with an explicit pixel value.

The side is rounded up to an even number, which H.264 requires, and is
the same for every clip in a run.

Note what this does *not* do: it cannot add detail the camera never
recorded. If a tag is 18 px across in the source, the ant is ~135 px,
and a classifier that trains on 256 px squares will upscale them. A
larger `--ant-size` gives more context around the animal, not more
resolution on it.

### Encoding

Crops always encode with `libx264`, ignoring `--codec`. One encoder
runs per tag alive at the same time, and NVENC allows only a handful of
concurrent sessions on consumer cards, which would cap how many animals
could be exported in one pass. At crop sizes this small x264 costs
almost nothing and the source is decoded only once for all tags.

## Requirements

ffmpeg must be installed with NVENC encoders and `-hwaccel cuda` for
the GPU fast path. Without them the renderer transparently falls back
to `libx264` for encode and OpenCV for decode.
