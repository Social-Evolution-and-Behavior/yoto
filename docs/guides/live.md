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
- **Tag family** — a menu of every family the decoder knows. Picking
  one builds a new decoder the same way. If `max_tag_id` was still the
  old family's default (239 for `tag36ARTag`, 999 for the others), it
  moves to the new family's default too; a value you set yourself is
  kept. A change during a saved run is logged like any other mid-run
  edit, and the pickle records the family in use when the session
  started.
- **Restart required** — the YOLO weights. Shown read-only.

Buttons at the top of the panel switch the whole enhancement chain at
once. **IR MODE** applies the infrared preset — the same values
`--apriltag-preset ir` uses offline — and **DEFAULT MODE** puts the
chain back as yoto ships it. Either is applied whole or not at all, so
leaving IR mode cannot leave part of the chain in IR. Both stop at the
chain: the YOLO thresholds, the tag ceiling and the silenced IDs are
your experiment's settings and neither button touches them.

### Parameter files

Both **Save** buttons (parameters and zone) and both **Load** buttons
open the desktop's file dialog on the yoto machine, starting from the
path in the box. From another machine, or one with no desktop, the
typed path is used as it is.

**Save** (under the preset buttons) writes every parameter in the panel to
a JSON file on the yoto machine: the YOLO thresholds, the tag ceiling and
silenced IDs, the whole enhancement chain, the decoder settings, the tag
family, the position-estimate settings and the YOLO weights path.

**Load** applies such a file, or any AprilTag preset file (the same
files `--apriltag-preset` takes, an Optuna `best_params_*.json`
included). It is all or nothing: one unknown or out-of-range value
refuses the whole file and nothing changes. The one exception is the
YOLO weights, which a running process cannot swap. Different weights in
the file are named on the page and left as they are.

To start with a saved file:

```bash
yoto live /path/to/recording --params-file ~/rigs/lat3_params.json
```

The file is applied on top of the other flags, so its values win, and it
can set the YOLO weights too. A bad file stops `yoto live` before a
camera is opened.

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

## Several cameras: `yoto live-hub`

```bash
yoto live-hub --yoloweights /path/best.pt
```

opens one page (port 8090, the YOTO logo at the top) listing every
camera of the Motif host:

- **Connect** starts a separate `yoto live` for that camera — its own
  process, its own model on the GPU, its own port (8100 and up) — so
  cameras never share a detector, and one crashing leaves the others
  running. **Disconnect** stops it; while it records it asks first.
- **Record** starts every connected camera; each recording is named
  `<Filename>_<date_time>_<serial>`, so runs never overwrite. Duration,
  codec and *Track while recording* apply to all.
- **Load for all cameras** loads one parameter file into every camera.
- **Monitor**: GPU, GPU memory (and per camera), CPU, RAM, free disk,
  and per camera the recording and tracking frame rates, dropped frames
  and whether it keeps up.
- One tile per camera: its video, status, tags, alert state and output
  path. Click it to open that camera's own page — the usual yoto live
  page, where it can record on its own and where its tracking area,
  alert zones and parameters are set (per camera).

Every option `yoto live-hub` does not know itself is passed to each
camera's `yoto live` (e.g. `--yoloweights`, `--tag-classifier`,
`--alert-file`); a typo fails at once. A Ctrl-C on the hub stops the
cameras that are not recording and leaves recording ones running (it
lists them); a recording only stops from a Stop button. Each camera's
log is in `~/.cache/yoto/live-hub/<serial>.log`.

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

On the Motif computer itself no file is needed: for `localhost` (or this
computer's own name) `yoto live` asks Motif for its key with
`recnode-apikey`, the way the Motif API does, and the browser lists the
local cameras. A key file entry for the local host still wins.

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
| `--tag-classifier MODEL.PT` | off | read every YOLO box with the tag classifier (see above) |
| `--tag-classifier-tta BOOL` | the checkpoint's | average the classifier over four rotations |
| `--nb-tags N` | not given | number of tags in the experiment (see above) |
| `--status-lines N` | `5` | status lines kept on the terminal, redrawn in place; other messages are never erased. `0`, or output to a file, prints every line |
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
recent velocity when no box is there. The view draws the cases
differently: a filled position takes the YOLO box colour, a classifier
read is magenta, a predicted one is a hollow marker, and none gets a quad.

The fill is `clean`'s own motion fill (the default clean since 1.2.0), run
forward one frame at a time — the same code, so a fix to `clean`'s fill
reaches live too. Each tag is followed with a position and a velocity;
the search is centred on where the tag should be now, grows with frames
unseen and with speed, is longer ahead of the ant than behind once its
body heading is known, and a box sitting on another tag's spot is never
taken. What `clean` does with later frames (the backward pass, closing
gaps) cannot run live. Each ant's tag-to-body angle is learned from its
own decodes as the session runs.

The knobs are in the parameter panel beside the detection settings and
can be changed while a session runs. They can also be set at launch with
a matching flag (`--track-horizon-s`, `--track-max-speed`, `--track-fill`,
`--no-interpolation`), so values picked with `yoto replay` can be handed
straight to `yoto live`:

| Knob | What it does |
| --- | --- |
| `track_horizon_s` | How long a tag with no box may be extrapolated before it counts as gone. |
| `track_max_speed` | A ceiling on predicted speed, px/s, so one bad decode cannot throw a tag across the arena. |
| `track_fill` | Whether to fill from undecoded boxes at all. |
| `no_interpolation` | Report only what was decoded on the frame itself. |

The old fill's knobs (`--track-window`, `--track-fill-multiplier`,
`--track-fill-max-chain`, `--track-fill-max-drift`) are gone: the flags
are still accepted and ignored with a note, and a parameter file that
holds them still loads.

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

## Tag classifier

`--tag-classifier MODEL.PT` runs the tag classifier on every YOLO box, on
each frame's own pixels (no neighbouring frames). It needs the classifier
trained for the session's tag family: live refuses to start when the two
differ, and turns the classifier's reads and checks off if the family is
changed from the page. It runs on the GPU when there is one, otherwise on
the CPU (about 2 ms a frame on a GPU, 30 ms on a CPU, for 24 boxes with
rotation averaging).

```bash
yoto live motif://host/serial --tag-family tag36h11 \
    --tag-classifier /path/to/tag_classifier.pt --nb-tags 40
```

What it does:

- **Reads boxes AprilTag missed.** A box the classifier reads as tag X
  with a confidence at or above the cut-off gives X a position, shown in
  magenta, and counts toward the zone alert's time in zone like a decode.
  Only if X was decoded at least once this session (or admitted, below),
  X was not decoded on that frame, no other box on the frame is read as X,
  no other box is right next to it, and the box is within reach of where
  X was last seen.
- **Checks the fills.** A box the classifier confidently reads as another
  tag is never filled with X.
- **Saves its output.** Every box's answer is added to the `_yolo`
  sidecar and its logits are written as `_clf_logits.npz`, in the format
  `detect --tag-classifier` writes, so `clean` uses them on a live session
  as it does after `detect`.

The cut-off starts at the value the classifier was calibrated with
(`threshold_99`, stored in the checkpoint) and can be changed in the
panel (`clf_min_conf`). Higher means fewer reads and fewer mistakes.
`clf_reads` and `clf_veto` switch the reads and the checks off; the
output is still saved.

The page shows, on the boxes AprilTag did read, how often the classifier
names the same tag and how often a **different** one, above the cut-off.
That second number is the classifier's error rate on these pixels; the
terminal status line shows it too (`clf other-id 0.13%`).

### Number of tags, and tags AprilTag never decodes

`--nb-tags N` (or **number of tags** in the panel) gives the number of
tags in the experiment. The page then shows "Tags seen: 26 / 40" and the
tags not seen for a minute. While fewer than N tags are known, every
30 s live checks whether a tag outside the colony is read consistently by
the classifier — enough legible reads, almost never in two places at
once, never moving too fast (`clean`'s own test). Up to the missing
number pass, even with no AprilTag decode at all. An admitted tag is
announced in the terminal and listed on the page with a **Remove**
button. Without a number of tags nothing is admitted.

`--allowed-ids` does not restrict live's classifier; the colony rule above
does that job.

## Zone alert (Slack)

`yoto live` can send a Slack message when the first tagged ant has stayed
inside a zone of the image for a few seconds — so you hear about it
without watching the page.

### One-time Slack setup

1. In your Slack app, under **OAuth & Permissions**, give the bot the
   `chat:write` scope and copy the **Bot User OAuth Token** (`xoxb-…`).
   Not the client secret, signing secret or verification token.
2. Save it on the machine running yoto, readable by you only:

    ```bash
    mkdir -p ~/.config/yoto
    nano ~/.config/yoto/slack.txt     # paste the token, nothing else
    chmod 600 ~/.config/yoto/slack.txt
    ```

3. Invite the bot to the channel (`/invite @your-app` in the channel).

The token is never printed, logged, saved with the tracking data or shown
on the page. Another file can be named with `--slack-token-file`.

### Drawing the zone and switching it on

Start a session so the page knows the image size, then in the **Zone
alert** panel pick a shape and press **Add zone**:

- **rectangle**: click two opposite corners;
- **ellipse / circle**: click at least four points around its edge, then
  **Finish shape**. An upright ellipse is fitted through them (exactly
  through four; a best fit through more), so for a round chamber click
  points spread all the way round;
- **polygon**: click at least three corners, then **Finish shape**.

Each click is marked on the video as you go, with the outline so far.
The finished zone is outlined in yellow on the video. Press **Add zone**
again for another one: all the zones act as one — a tag in any of them
counts, and one message is sent. Each zone is listed under the buttons
with a **×** that deletes only that zone; pointing at a row draws that
zone thicker on the video. **Clear zones** removes them all. Files from
before several zones (one `"zone"`) still load.

### Tracking area

The **Tracking area** panel (above the alert) draws the region the live
tracking looks at, outlined in grey — typically an ellipse round the
arena, so nothing outside it (the wall, a reflection) is tracked or can
trigger the alert. Detections outside it are ignored by the live
tracking and the alert only: **the saved data keeps every detection**,
so `yoto clean` still sees the whole frame. Every alert zone must lie
inside the tracking area; the page refuses one that does not. The area
has its own **Save** / **Load** file, the same format as Lehnsherr's
`ROI.json`.

### Switching it on

Set the channel (the alert refuses to switch
on without one), tick **Alert enabled**, and the alert is armed. Every new
session starts armed. **Save** writes the zone and every
setting to a JSON file (never the token); **Load** reads one back, and
`--alert-file PATH` loads one at start — which also switches the alert
on, for headless runs. A file drawn on a different image size is
refused, not stretched.

### When a message is sent

Per tag, a timer runs while the tag is inside the zone. A frame where the
tag was **read**, or **filled from a YOLO box confidently** (the box was
the only candidate for that tag and that tag the only candidate for the
box, and the box is at least `fill_min_conf` confident), adds its time. A
frame where the position is only **predicted**, or filled from a weak or
ambiguous box, pauses the timer without resetting it, so a short
occlusion costs nothing — but a prediction alone can never trigger. Leaving
the zone, or the estimator giving the tag up, resets it. The first tag
to stay in the zone for **Time in zone (s)** (`dwell_s`) sends one message, and the alert is then
**fired** until it is re-armed:

- `manual` (default): the **Re-arm** button on the page;
- `auto`: once the zone has been empty for `rearm_empty_s`. "Empty" means
  no tag inside *and* no YOLO box of at least `rearm_box_conf` inside — an
  ant can sit in the zone unread for a long time, and without the box
  rule the alert would re-arm under it and send a second message about
  the same ant.

| Setting | Flag | Default | Meaning |
| --- | --- | --- | --- |
| `enabled` | `--alert` | off (on with `--alert-file`) | The whole feature. |
| `channel` | `--alert-channel` | `#yoto-alerts` | The bot must be invited to it. |
| `dwell_s` | `--alert-time-in-zone` | 2.0 | **Time in zone (s)** on the page: seconds a tag must stay in the zone before the message. `--alert-dwell` still works. |
| `rearm` | `--alert-rearm` | `manual` | `manual` or `auto`. |
| `rearm_empty_s` | `--alert-rearm-empty` | 30.0 | Empty-zone seconds before an auto re-arm. |
| `ids` | `--alert-ids` | any tag | Watch list, e.g. `12, 67, 100-110`; other tags are ignored. |
| `fill_min_conf` | `--alert-fill-min-conf` | 0.5 | Box confidence for a fill to count. |
| `rearm_box_conf` | `--alert-rearm-box-conf` | 0.3 | Box confidence that keeps the zone occupied. |

Alert settings are never locked during a recording: they change what is
reported, not what is tracked.

```bash
# Headless, with a zone saved from the page earlier.
yoto live motif://os-motif05/40264049 --serve False \
    --alert-file ~/zones/lat3_bottom_left.json --alert-channel '#yoto-alerts'
```

The message names the tag, how long it was in the zone, the recording,
the frame and the time, and whether the tag was read or filled. A
replayed recording alerts too, marked `[REPLAY]` and stamped with the
time in the recording, so a test on an old video is never mistaken for a
live event. Every message and re-arm is appended to `<stem>_alerts.csv`
beside the tracking pickle when tracking is saved, and the last ones are
listed on the page.

Slack never slows tracking down: messages are posted from a background
thread, retried on network errors and rate limits, and dropped after
five minutes. A missing or wrong token, a channel the bot is not in, or
no network shows on the page (and once in the terminal at start); the
session keeps running. A channel problem only costs that one message —
invite the bot and the next alert goes through; without network at
start the alert keeps trying rather than giving up.
