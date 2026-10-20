# Live Tracking

`yoto live` runs the same YOLO + AprilTag detection as `yoto detect`, but
on a camera stream instead of a video file, while the experiment is
running. It writes a standard raw pickle, so `yoto clean` and
`yoto render` work on a live session with no extra steps.

## Usage

```bash
# Attach to whatever camera 40284280 is already recording.
yoto live motif://os-motif05/40284280

# Start the recording too, naming it on the Motif side.
# It keeps running when the session ends; only Stop Recording stops it.
yoto live motif://os-motif05/40284280 --start-recording True \
  --recording-name df_2choice

# Watch without saving anything.
yoto live motif://os-motif05/40284280 --save-tracking False

# A webcam or an IP camera, saving to an explicit folder.
yoto live 0 --output-dir /data/bench-test
yoto live rtsp://camera.local/stream --output-dir /data/bench-test
```

Stop a session with Ctrl-C. It flushes what it has and writes the
pickle, but never stops a recording on its own — see
[Recording](#recording) below.

## The browser view

`yoto live` serves a local web view by default and opens it for you:

```bash
# Pick a camera in the browser, then start tracking from there.
yoto live

# Start immediately and watch it.
yoto live motif://os-motif05/40284280

# No browser at all.
yoto live motif://os-motif05/40284280 --serve False
```

The page lists the cameras it can find — Motif cameras from your key file
and any local webcams — and lets you start and stop sessions without
returning to the terminal. Closing the tab does not stop tracking; the
session keeps running and you can reopen the page at any time.

The server outlives a session, so when one ends the page is ready to
start the next. The one exception is a bounded run — `yoto live <source>
--max-frames N` or `--max-duration SEC` — which exits and gives the port
back when its session ends, since you asked for a run of that length.

**It costs nothing when you are not watching.** An idle server uses no
measurable CPU. Frames are only copied and JPEG-encoded while a tab is
actually pulling the video, so turning the video off — or closing the
tab — stops that work entirely. A tab that vanishes without closing
cleanly (a crash, a dropped link) stops pulling, and the copying stops a
few seconds later on its own. Detection always runs on the
full-resolution frame regardless of what the view shows.

The stream shows the tracking overlay — tag IDs, corner quads and YOLO
boxes — the same annotations `yoto detect`'s debug overlays draw. Scale
and quality are adjustable live (default 1/4 at quality 85). For judging
whether a tag is blurry or badly lit, use the **full-resolution
snapshot** button instead of the stream: it saves one unannotated
lossless PNG at native resolution and costs a single frame.

The view binds to localhost. To watch a session running on the tracking
box, forward the port:

```bash
ssh -L 8000:localhost:8000 <tracking-box>
```

Passing `--host` something other than localhost works but is
unauthenticated and streams camera video; a warning says so. If port
8000 is already taken, pass `--port N`.

## Tuning while it runs

The Parameters panel on the browser page edits a running session. Changes
are grouped by what they cost:

- **Instant** — the enhancement stages and the YOLO thresholds (`conf`,
  `iou`, `pad_ratio`, and friends). Read per frame, so a change lands on
  the next one.
- **Rebuilds the decoder** — `decimate`, `blur`, `refine_edges`,
  `decode_sharpening`, `max_hamming`. These are fixed inside the AprilTag
  decoder when it is created, so changing one builds a new decoder in the
  background (about 0.4 s on `tag36ARTag`) while tracking keeps running on
  the old one — no frames lost. If the new combination is one AprilTag
  rejects, the rebuild fails instead and the panel shows the error;
  tracking keeps using the previous decoder, so the values shown on
  screen are then not the values actually in effect.
- **Restart required** — the YOLO weights and the tag family. Shown
  read-only.

Buttons at the top of the panel switch the whole enhancement chain at
once. **IR MODE** applies the infrared preset — the same values
`--apriltag-preset ir` uses offline — and **DEFAULT MODE** puts the
chain back as yoto ships it. Either is applied whole or not at all, so
leaving IR mode cannot leave part of the chain in IR. Both stop at the
chain: the YOLO thresholds, the tag ceiling and the silenced IDs are
your experiment's settings and neither button touches them.

Clearing a numeric field, or typing something it will not accept, sends
nothing and puts the previous value back.

While a session is **saving**, the panel is locked: changing a knob
mid-run would leave the output file describing more than one
configuration. You can unlock anyway; doing so is recorded in the
pickle as `yoto_params_changed_midrun`, with a log of what changed and
when.

## Recording

**Start** opens the camera and runs detection, so the overlay, the tag
counts and the parameter panel are all live — but nothing is written.
Tune it there, then record.

The Recording buttons control the camera, not just tracking:

- **Start Recording** starts one and restarts tracking onto it, so the
  pickle always matches the video it describes. There is a brief gap at
  the switch.
- **Name** is optional and is what Motif calls the recording. It only
  applies when yoto starts the recording; one already running has its
  own name, and the field is disabled.
- **Save tracking data with this recording** decides whether a pickle is
  written. Unchecked, you get the video and a live overlay and nothing on
  disk. It is read when you press Start Recording and fixed for that
  recording.
- **Tracking data folder** is where that pickle goes. Left blank, the
  data lands beside the recording. **Choose folder…** opens your
  desktop's own folder dialog when you are sitting at the machine
  running `yoto live`; browsing from another computer, or from a
  terminal with no desktop, it falls back to listing that machine's
  folders in the page. Either way you are choosing a folder on the
  machine that writes the file, and it says so if that folder cannot be
  written to.
- If the camera is **already recording** — including a recording started
  from the Motif interface that yoto only attached to — tracking moves
  onto that recording rather than a second one being started.
- Changing the codec of a running recording is refused. Press Stop
  Recording first, then start a new one.
- **Duration** is optional, as `hh:mm:ss` (or `mm:ss`). Motif enforces
  it, so the recording ends at the limit even if yoto has stopped —
  yoto itself never stops a recording.
- **Stop Recording** stops the video and hands the camera back to the
  live view: the session writing that recording's pickle finalises with
  it, then tracking comes back in monitor mode so the overlay and the
  parameter panel stay live. A long run's pickle takes a moment to
  finish, so the view returns a few seconds after the recording stops.

Whenever a recording this process started is still running, the page
names the file and how long it has been going, as `hh:mm:ss`, so you can
tell the camera is still rolling even with nothing tracking it.

**yoto never stops a recording on its own** — not on Ctrl-C, not when a
bounded run finishes, not on a crash. The video is the thing you cannot
regenerate, so it is left running and the exit message tells you it is
still going. Stop it with the Stop button or from the Motif interface.

## Where the data goes

Given an output folder **and** a recording, the folder wins and the
recording's name becomes a folder inside it —
`<your folder>/<recording name>/tracking/raw_data/...`. That is the case
when yoto runs on a different machine from the camera: it asks Motif what
the recording is called and keeps each one separate.

With a Motif source and no output folder, the recording decides: the
camera reports the file it is writing and yoto writes alongside it, in
the standard layout —

```
<recording>/tracking/raw_data/<video_stem>_apriltagDetect14.pkl.zst
<recording>/tracking/raw_data/<video_stem>_apriltagDetect14_yolo.pkl.zst
<recording>/tracking/logs/yoto-live-<timestamp>/     # part files
```

That is the same path and the same filename offline `detect` would have
produced for that video, so `yoto clean <recording>` finds it without
being told anything.

Rows are written incrementally to numbered part files every
`--flush-interval` seconds and concatenated at the end, so a session
killed mid-run loses at most one interval and leaves its parts behind.

For any other source, pass `--output-dir`.

## Three ways to run it

| Goal | Command shape |
| --- | --- |
| Headless on the tracking box, alongside a recording | `yoto live motif://<host>/<serial>` |
| Launched from another machine, explicit destination | `yoto live motif://<host>/<serial> --output-dir /shared/path` |
| Monitor only, nothing written | `yoto live motif://<host>/<serial> --save-tracking False` |

## Dropped frames

Live mode always detects the newest frame available and drops anything
that piled up behind it, so latency stays low when detection is slower
than the camera. Dropped frames appear as gaps, which `clean` interpolates
like any other gap, and `render` stays in sync with the video. The status
line reports the running drop count.

The pickle's frame axis is session-relative, starting at 0, not the
camera's own (possibly attach-time-large) frame count: `yoto_frame_offset`
records the first camera frame the session saw, so
`index + yoto_frame_offset` recovers it.

A source that stops delivering frames (a camera power-cycle, a dropped
network link) does not end the session: by default it is retried
indefinitely, so a multi-day run survives a brief outage on its own.
The end-of-session summary line reports whether the session ended
stalled.

The status line and end-of-session summary report two rates:
**captured** fps, how fast frames are arriving, and **processed** fps,
how fast detection is consuming them. If captured is at your network's
ceiling (~5 fps over the lab network) the stream is the bottleneck and
running on the tracking box will be faster; if processed is well below
captured, detection is the bottleneck.

## Authentication

Motif needs an API key. `yoto live` looks for it in `$MOTIF_API_KEY`,
then `--api-key-file`, then `./config.txt`, then
`~/.config/yoto/motif.txt`. Key files hold one `host key` pair per line:

```
os-motif05 <key>
```

Keep that file out of version control — the key is never printed, logged
or stored in the output pickle.

## Key flags

| Flag | Default | What it does |
| --- | --- | --- |
| `--save-tracking BOOL` | `True` | `False` writes nothing and needs no output folder |
| `--output-dir DIR` | from the recording | required for non-Motif sources; with a recording, tracking goes in `DIR/<recording name>/` |
| `--start-recording BOOL` | `False` | start a camera recording with the session; it is never stopped for you |
| `--recording-codec NAME` | `highres-hq-fast` | codec when starting a recording |
| `--recording-name NAME` | Motif's own | what Motif calls the recording yoto starts |
| `--recording-duration HH:MM:SS` | unlimited | how long that recording runs; Motif enforces it |
| `--bayer CODE` | `BayerBG2BGR` | Bayer conversion for the raw stream; `none` to skip |
| `--flush-interval SEC` | `30` | how much a crash can cost you |
| `--status-every N` | `30` | status-line cadence, in frames |
| `--max-frames N` | unlimited | stop after N frames |
| `--max-duration SEC` | unlimited | stop after SEC seconds |
| `--api-key-file PATH` | see above | `host key` file |
| `--serve BOOL` | `True` | serve the browser view; `False` is purely headless |
| `--host` / `--port` | `127.0.0.1` / `8000` | where the view binds |
| `--open BOOL` | `True` | open a browser on start; ignored with no display |
| `--view-scale N` | `4` | stream the view at 1/N; detection is unaffected |
| `--view-quality N` | `85` | JPEG quality for the stream |
| `--probe-webcams BOOL` | `True` | probe local webcam indices when discovering |

Every detection flag from [Detection](detection.md) also applies:
`--yoloweights`, `--conf`, `--iou`, `--pad-ratio`, `--apriltag-preset`,
`--tag-family`, `--max-tag-id`, `--silence-ids`, `--no-yolo`,
`--no-enhance`, `--save-yolo` and the rest. The video-file-only flags
(`--use-nvdec`, `--parallel`, `--video-nb`, `--batch-size`,
`--save-quads`) do not apply, since there is no file to decode or split
and live mode never writes a `_quads` sidecar.

## Throughput

Live mode uses the portable Ultralytics path, not the NVDEC pipeline:
NVDEC decodes a video file, and there is no file to decode here. Expect
the same per-frame cost as `yoto detect --use-nvdec False`.

## Python API

```python
from yoto import run_live_session
from yoto.live import PickleSink, parse_source

source = parse_source("motif://os-motif05/40284280", api_key=key)
sink = PickleSink(
    parts_dir="/data/rec01/tracking/logs/live-parts",
    raw_dir="/data/rec01/tracking/raw_data",
    stem="000000",
    source_desc=source.describe,
)
stats = run_live_session(source, detect_fn, [sink], max_duration=60)
print(stats.processed, stats.dropped)
```

`detect_fn` takes a `LiveFrame` and returns a `FrameResult`; the CLI
builds one that wraps YOLO and AprilTag, and any callable with that
shape works.

## Positions through a decode gap

A tag that flickers would otherwise switch a closed loop on and off at
frame rate, so `yoto live` keeps a position estimate per tag. When a tag
fails to decode it is first matched to a nearby undecoded YOLO box — the
ant was seen, its barcode was not read — and only extrapolated from its
recent velocity when no box is there. The view draws the three cases
differently: a filled position takes the YOLO box colour, a predicted one
is a hollow marker, and neither gets a quad.

The knobs are in the parameter panel beside the detection settings and
can be changed while a session runs. They can also be set at launch with
a matching `--track-*` flag (`--track-horizon-s`, `--track-window`,
`--track-max-speed`, `--track-fill`, `--track-fill-multiplier`,
`--track-fill-max-chain`, `--track-fill-max-drift`), so values picked
with `yoto replay` can be handed straight to `yoto live` instead of
retyped into the panel by hand:

| Knob | What it does |
| --- | --- |
| `track_horizon_s` | How long a tag may be extrapolated before it counts as gone. |
| `track_window` | How many recent decodes the velocity is fitted over. |
| `track_max_speed` | A ceiling on predicted speed, px/s, so one bad decode cannot throw a tag across the arena. |
| `track_fill` | Whether to fill from undecoded boxes at all. |
| `track_fill_multiplier` | Search radius as a multiple of the measured tag size. |
| `track_fill_max_chain` | How many frames in a row may be filled. |
| `track_fill_max_drift` | How far a run of fills may travel from the last real decode, in tag widths. |

Pick the values from your own recordings rather than from the defaults:

```bash
yoto replay /path/to/run_apriltagDetect14.pkl.zst --mm-per-px 0.12
yoto replay /path/to/run_apriltagDetect14.pkl.zst --track-fill False
```

It reports how far off each inferred position was from the decode that
reopened the gap — including how often a filled box turned out to be a
different ant, which is the risk that grows with a wider radius or a
longer chain. Running it with `--track-fill False` gives the comparison:
does filling from boxes beat extrapolating, on your colony.

Each recorded session already carries the estimator's own settings, so a
plain `yoto replay` with no `--track-*` flags scores it at the settings
it actually ran with, not the defaults; passing a flag overrides that
recording's value, for exactly the value being tuned. The line printed
at the top of every replay says which of the two — flag or recording —
each knob came from.
