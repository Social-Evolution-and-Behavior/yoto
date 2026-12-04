# Data Cleaning

The cleaning module post-processes raw detection data to produce
reliable trajectories.

## Clean modes

`yoto clean --clean-mode MODE` picks one of three cleans that live side by side.
Every clean pickle records the one that made it in the `yoto_clean_mode` attribute,
and the terminal summary names it.

| Mode | Module | What it is |
|---|---|---|
| `default` *(the default)* | `yoto.cleaning_default` | Motion fill, read and speed checks, body heading, and the tag classifier when its sidecar exists. Described below. |
| `prototype` | `yoto.cleaning` | The classic chain matcher (steps 1–9 under *Prototype pipeline*), with the tracklet registry under `--clf-verify True` and the long-gap stage under `--clf-long-gaps True`. |
| `legacy` | `yoto.cleaning_legacy` | The v1.1.0 clean, frozen: its code is a copy of the v1.1.0 module and its tuning values are fixed inside it, so it keeps producing v1.1.0 output. Absolute detection floor of 100 (`--min-detections` overrides it); ignores `--nb-tags` and `--min-detection-frac`. |

A flag the chosen mode does not use is refused rather than silently ignored — for
example `--tag-size-multiplier` in default mode, or `--clf-verify` in legacy mode.

## Default pipeline

Every threshold is in **tag sides** (the median side of the decoded quads), so a
different camera distance needs no new settings.

1. **Load and measure** — wide format, duplicate ids resolved, tag side measured.
2. **Ids** — the decode floor (`--min-detection-frac`, or `--min-detections`). With the
   classifier and the long-gap stage, ids below the floor that the classifier reads as
   one coherent animal are admitted; with `--nb-tags`, at most the missing number.
   Boxes on *look-alike spots* are then set aside for every later step: a fixed spot
   (half a tag side) holding a box in at least 25% of the frames, where nothing is ever
   decoded (on it or next to it), is debris or a printed look-alike, not an ant.
3. **Clean the reads** — each tag's decodes are split where two of them are farther
   apart than the speed bound: 2 tag sides per frame (+1 side), capped over long gaps
   at 1.5x how far this video's ants really move in that many frames (99.9th
   percentile of decode-to-decode moves; an ant does not keep its top speed for 100
   frames). A step is also allowed when it is no faster than 1.5x **the ant's own
   speed** around it: the median of its 5 nearest steps before it, or after it
   (whichever is faster), counting only steps within 15 frames, and only when there
   are at least 3 of them. The step being judged never counts towards it. A running
   ant blurs and is rarely decoded, so speeds measured from decodes are too low for
   it; its own recent steps are not. The own-speed allowance only ever widens the
   bound, so a still or slow ant is judged as before. A run of at most 3 decodes
   that breaks the bound is a misread and is
   deleted — between two neighbouring runs, only when those agree without it (a spike
   out and back; an ant that keeps going ran). This replaces the interpolate /
   fixed-pixel jump check / un-interpolate of the prototype.
4. **Body heading** — the tag's angle comes from its quad; the angle at which it was
   glued is learned per ant from frames where the ant walks between two decodes (ants
   mostly walk forward). Heading = tag angle + glue offset, so it points along the ant's
   body, toward the head, whatever way the tag was glued. An ant never read while
   walking (fewer than 30 walking samples) gets no heading.
5. **Classifier anchors** *(with the sidecar)* — a box the classifier confidently reads
   as a tag (at the checkpoint's calibrated `threshold_99`) becomes a starting point for
   the fill on frames where that tag was not decoded — if another read of the tag lies
   within 5 frames at a reachable distance (the bound of step 3, own speed included),
   and no other box sits within one tag side (YOLO sometimes draws a second, shifted
   box on one ant). An anchor that is dropped gives its box back to the fill like any
   other box.
6. **Motion fill** — each tag is tracked with a position and a velocity; the search for
   its next box is centred on where it should be now, grows with the time unseen and
   with recent speed, and is longer ahead of the ant than beside or behind it. The
   velocity is trusted only as far as it has earned it: trust starts at 10% and grows
   to full over 15 sightings in a row that the velocity predicted (the ant landed
   within half of its move from where the velocity said). A sighting it did not
   predict, or a gap long enough to end the track, starts the count again; a decode
   or an anchor does not. A running ant keeps its full velocity, so the search stays
   on it; an ant wobbling on the spot never earns trust, so its search stays put. A box on
   another live tag's position is off limits (protects still ants), tracks seen in the
   last 15 frames choose first, closest pairs are matched first. Forward and backward
   passes run independently from the decodes; a cell they fill with different boxes is
   dropped, a box given to two tags stays with the one nearer in frames to its own
   decode. With the classifier, a box confidently read as another tag is never given
   to this one. There is no `--tag-size-multiplier` to choose: fast ants (a raid) and
   still ants in a packed nest are handled by the same settings.
7. **Final speed check** — the finished track is split where it moves faster than the
   bound of step 3 (own speed included); a stretch made only of fills, shorter than its
   neighbour, is removed. A stretch holding a decode, or at least 10 classifier anchors, stays —
   unless those anchors continue another tag's ant: that tag sat on the same spot just
   before or after, and is missing for most of the stretch's frames at that end (it
   handed its ant over — the classifier misread that ant). A tag that stays in view
   alongside the stretch is another ant meeting it, and the stretch stays. An impossible step left between
   two kept stretches loses the fill leading into or out of it (back to the previous
   read, or up to the next), whichever is cheaper and leaves a reachable step. A read
   — a decode or an anchor — is never trimmed: between two reads the bound may simply
   be too low for a running ant.
8. **Unreadable tags** *(classifier, long-gap stage and `--nb-tags`)* — the
   unreadable-tag search of the prototype, judged against where tags were *read* (not
   filled); the placeholder track gives way wherever a tracked tag already sits.
9. **Close short gaps** — whole gaps of at most `--interp-limit` frames (**10** in default
   mode, 5 in prototype and legacy), unless crossing the gap needs more than 2 tag sides per
   frame (or 1.5x the ant's own speed on either side of the gap, if faster), or the line
   passes within half a tag side of another tag (one ant never carries two ids). The motion fill already bridges moving ants, so these are mostly ants at rest.
10. **Output** — as the prototype's, plus two columns per tag:
    `heading` (radians, image coordinates, toward the head; on decoded rows and across
    interpolated short gaps between two of them, the short way round) and
    `heading_src` (0 none, 1 read, 2 interpolated). Corners only on decoded rows.

### Classifier in default mode

The classifier is optional. When the `_clf_logits.npz` sidecar written by
`detect --tag-classifier` sits next to the raw pickle, default mode uses it
(`--use-classifier False` turns it off); without it, steps 5, 8 and the classifier part of
step 6 are skipped and everything else runs. The confidence threshold is the
`threshold_99` stored in the checkpoint named by the sidecar (looked up at its recorded
path, then under the recording's `tracking/training/tag_classifier/`, then in the packaged
models; the shipped model's value otherwise). The long-gap stage (id admission and
unreadable tags) is on by default in this mode; `--clf-long-gaps False` turns it off.

### Default-mode attributes

`yoto_clean_mode`, `yoto_clf_used`, `yoto_clf_confident`, `yoto_clf_long_gaps`,
`yoto_clf_admitted_ids`, `yoto_clf_unreadable_tracks`, `yoto_glue_offsets_deg` (per tag),
`yoto_misreads_deleted`, `yoto_motion_filled`, `yoto_anchors`, `yoto_anchors_dropped`,
`yoto_final_check_removed`, plus the shared provenance and scale attributes below.

## Prototype pipeline

The steps below are `--clean-mode prototype`. Legacy mode is the same pipeline as it
was in v1.1.0: without the classifier path and with an absolute detection floor.

1. **Filter sparse IDs** — tags seen in fewer than `min_detection_frac` of the recording's frames are dropped (default `0.005`, i.e. 0.5% — 90 frames of an 18 000-frame video). The threshold is a share of the recording rather than a frame count so the same colony filmed for ten minutes and for two hours loses the same tags; `--min-detections` overrides it with an absolute count.

   `--nb-tags N` states how many tags the recording actually contains. It **changes no filtering** — a number you typed is not evidence about any particular tag — but it turns silent facts into reported ones: the kept-ID count and the per-frame occupancy become fractions of a known total, the shortfall becomes an explicit number, and the IDs that fell just below the floor are named best-first so a tag seen 81 times against a floor of 90 stops being indistinguishable from one seen once.

   Knowing the total is also what tells the pipeline a track may exist with nowhere to put it yet. `PLACEHOLDER_TAG_ID_BASE` reserves an ID range for that case; no slot is materialised until something is written into it, so an empty column never appears downstream as a tag that was never there.
2. **Stamp provenance** — every frame/tag pair is assigned an `ass_type` code (`ORIGINAL`, `NONE`).
3. **Short-gap interpolation** — linear interpolation fills up to `interp_limit` frames from each end of every gap. It exists only for the jump check in step 5, and is removed right after it, so YOLO-fill and every later step see only real positions.
4. **Distance computation** — frame-to-frame Euclidean distances per tag.
5. **Jump deletion** — consecutive detections farther than `max_jump_distance` px are removed as a block.
6. **YOLO-fill** — if a `_yolo` sidecar exists, undecoded YOLO boxes are used to recover missing tag positions via a forward + backward chain matcher; each tag's anchor is snapped to the nearest undecoded box within `median_tag_side_px × tag_size_multiplier` — a search radius derived from the measured tag size in pixels, not from how far an ant moves. A collision-resolution loop then resolves boxes claimed by multiple tags. Sub-steps:
    - **6a** — initial chain fill.
    - **6b** — prune ambiguous tracklets (boxes claimed by 2+ tags).
    - **6c** — re-chain on the post-prune state, with cross-frame collision tracking so tags can't re-claim a box another tag already occupies.

    With `--clf-verify True` and a readable `_clf_logits.npz` sidecar, **6a–6c are replaced by the tracklet registry** — see below. Without the classifier they run unchanged.
    - **6e** — recompute frame-to-frame distances on the re-chained data.
    - **6f** — extra `_delete_jump_blocks` pass to clean up any jumps the re-chain introduced.
7. **Long-gap recovery** *(experimental, gated by `--recover-long-gaps`)* — for each tag with a NaN gap longer than `min_gap_recovery_frames`, run a chained velocity-aware walk from the bounding anchors that snaps each gap frame to the closest unclaimed YOLO box within the same search radius. Targets ants whose AprilTag was temporarily un-decodable but YOLO still saw the tag.
8. **Final jump pass** *(experimental, gated by `--final-jump-pass`)* — one more `_delete_jump_blocks` round on the fully-recovered YOLO-only data, before interpolation. Safety net for A/B comparisons.
9. **Re-interpolation** — gaps of at most `interp_limit` frames are closed by linear interpolation, completely, between two real positions; a longer gap is left empty (no stub at either end). Every interpolated cell in the output comes from this step. Frame-to-frame distances are then recomputed. Corner columns are excluded from interpolation and are then cleared on every non-`ORIGINAL` row. Always runs last so all output distances are fresh. On the registry path, interpolated cells that break the speed or same-animal rule are then removed (see below).

### Classifier path — the tracklet registry

The chain matcher of step 6 scores candidate boxes on **distance alone**. A tag whose anchor passes close to another ant can step onto it and keep walking, and nothing downstream notices: the result is a smooth, plausible track belonging to the wrong animal. The registry is where a fill is checked against what the pixels show.

It needs the `_clf_logits.npz` sidecar that `detect --tag-classifier` writes beside the `_yolo` pickle, and it is **off by default** — turn it on with `--clf-verify True`. If the sidecar, its codebook, or the `_yolo` pickle's `clf_bit_margin` column is missing or does not line up, `clean` says so and runs the legacy fill instead, **with output identical to `--clf-verify False`**.

**The unit is the tracklet.** The legacy fill writes cells straight into the table and repairs collisions afterwards. The registry instead records every chain life — one tag, one pass, the YOLO box it took at every frame — as a numbered tracklet, and writes nothing until each one has been read, cut and placed. A chain life ends wherever the chain could have jumped: too many misses, or any frame where the tag already held a position the chain did not snap itself.

**Four rules hold for every placed tracklet.** Distances are in tag sides (`median_tag_side_px`, measured per recording), so they scale with camera distance:

| Rule | Meaning | Calibration on video 000000 |
|------|---------|-----------------------------|
| One box, one tag | a YOLO box is never written under two ids | — |
| One tag, one position | a tag holds one cell per frame; an interpolated cell is a placeholder the fill may overwrite | — |
| One animal, one tag | no two tags closer than `same_animal_frac` = **1.25** sides | two different decoded tags never came closer than 1.48 sides in 398 538 pairs |
| Speed bound | nothing that is not a decode moves faster than `max_speed_frac` = **1.5** sides per frame — inside a tracklet, across the seam between two, or along an interpolated bridge | decoded movement exceeded 1.5 sides in 0 of 100 147 steps |

A box with **no** id is a legal outcome: an ant on the arena wall carries a tag no model can read. A box with two ids, or an animal with two tags, is never legal. If two *decoded* tags ever fall inside the same-animal radius, `clean` logs a warning: the radius is then too large for that recording.

**Legibility, not presence, is the gate.** A tag only reads when it faces the camera, and an ant walking up the side of the arena carries a perfectly good tag that no model can see. The presence head still says *yes* there, because it recognises a tagged *animal* rather than a readable tag — so gating on it admits frames whose bit logits sit near zero, and the sign of a logit of −0.05 is noise. `clf_bit_margin` separates the two cleanly: measured over the 990 666 boxes of one recording, **98.8% of AprilTag-decodable boxes clear 2.0 against 0.9% of the rest**. Frames below `--clf-min-margin` contribute nothing.

**The read slides.** Each window of `--clf-verify-window` consecutive legible frames votes for the codeword its pooled bits name — the per-bit median, thresholded at zero — and only when that codeword is within `--clf-verify-max-hamming`; a window spanning a switch holds two tags' bits and abstains by falling outside the radius. Each legible frame takes the majority of the windows covering it. A tracklet shorter than `--clf-verify-min-run`, or with fewer than `--clf-verify-min-support` legible frames, gets no verdict.

**Each tracklet is then, in order:**

1. **Cut on trajectory** wherever a step breaks the speed bound.
2. **Cut on identity** wherever the read changes tag, at the frame the track jumped inside the illegible stretch between the two reads (or tight against the last read when no step stands out).
3. **Split at its read core.** A verdict is evidence about the frames that were read and the illegible frames *between* them — nothing more. Past the last read, the chain may have slid onto a neighbour carrying no readable tag, and no reading can see that. Those ends become *unread extensions*: they follow their core to whatever tag it is placed under, after every read tracklet has been placed, and survive only where they still join it under the four rules.
4. **Placed**, best evidence first — tracklets with a verdict by legible frames, then those without. **An AprilTag decode always wins.**
    - A tracklet reading as tag *T* goes to *T*: a stretch of legible frames naming *T* is evidence about *T*, and dropping it would turn "wrong id" into "no id". Frames where *T* is decoded at the same spot are the same animal seen twice and are dropped; a decode of *T* *elsewhere* contradicts the read, which is discarded, not the cells.
    - Frames that would put two tags on one box, two positions on one tag, or two tags on one animal are dropped; the incumbent was placed on stronger evidence.
    - What remains is placed only if both ends are reachable under the speed bound from *T*'s neighbouring evidence.
    - A tracklet with **no verdict** keeps the tag whose chain built it only if one of its natural ends joins that tag's decode or *read* tracklet. An unread neighbour does not vouch — otherwise trust would daisy-chain from one decode through any number of unread pieces.
    - A tracklet reading as a tag that is not tracked at all is noted in `yoto_clf_candidates`, not written: creating a tag is not this step's decision.
   *Two placement details.* A tracklet with too few reads for a verdict is still not placed as its tag when any legible read in it names another tracked tag -- one read is evidence against that tag (video 000000: 210 placed for one frame on 231's ant at f13955). And where a tracklet *with* a verdict cannot join its tag because a neighbouring fill placed *without* one sits too far away, the unread cells give way one at a time from the seam (at most 40); a decode or a verified fill never does. Without this, a 4 813-read stretch of tag 233 was refused over one unread cell.
5. **Re-chained.** Boxes of an unplaced tracklet are forbidden to the tag that built it and stay open to every other; the chain re-runs into the holes, and its new tracklets go through the same steps. On video 000000 the rounds placed 22 328, 89, 7, then 0 tracklets; `--clf-max-rounds` caps it.
Items 6-8 are the **long-gap stage**, off by default and turned on together by `--clf-long-gaps True` (seeding at `N = 3`, admission, then the unreadable-tag search). `--clf-seed-min-reads` and `--clf-admit-ids` override their part, so `--clf-long-gaps True --clf-seed-min-reads 5` raises the seeding bar and keeps the rest.

6. **Seeded from the classifier** *(`--clf-seed-min-reads N`; 3 with `--clf-long-gaps`, else 0 = off)*. Chains start only from decodes, so a tag whose decodes are far apart keeps a long gap even where the classifier reads it plainly. After the rounds, every free box that legibly reads as a tag missing at that frame becomes a seed: it anchors one more forward and backward pass, restricted to the seeded tags and sharing every placed claim. A tracklet holding a seed goes through the same rules but needs only `N` legible reads for a verdict (and no minimum length) -- the seed's read is already evidence. Long gaps are left as separate pieces where the evidence holds; nothing is drawn between them. On video 000000: 25 392 seeds, +59 297 cells at `N=5` up to +64 887 at `N=1` (490 373 -> 550 667 / 556 794), still 0 same-animal pairs, 0 speed violations and 0 teleports.
7. **Ids admitted on reads** *(`--clf-admit-ids`; on with `--clf-long-gaps`, else off; acts at step 1)*. The floor keeps only ids decoded at least 0.5% of the time, and a tag that rarely decodes is dropped before any fill runs. An id below the floor is kept when the classifier reads it as one animal: at least one AprilTag decode, legible reads on at least 0.2% of the frames, two reads in one frame in at most 2% of its read frames, and at most 1% of steps between consecutive reads faster than the speed bound. With `--nb-tags`, at most the missing number are admitted, best supported first; without a measured tag size nothing is. Combine with `--clf-seed-min-reads`, which is what fills an admitted id. On video 000000 it admits 82 (72 decodes, 8 163 reads), 227 (17, 6 071) and 182 (1, 79) -- every other untracked id has 0-9 reads -- for 39 of 40 tags, 592 429 cells, still 0 same-animal pairs, 0 speed violations and 0 teleports; the 36 tags already tracked lose 33 cells.
8. **Unreadable tags** *(with `--clf-long-gaps` and `--nb-tags`, when ids are still missing after the registry)*. Some tags never read: on video 000000 tag 126 had its code partly covered, so YOLO boxed it on most frames and the presence logit called it a tag (median 19.5), but its bit logits sat near zero (mean |logit| 0.34, against 9-12 for a legible tag) and neither AprilTag nor the classifier ever named it. The search looks for that signature. Candidate boxes are free, never legible, have a presence logit of at least 15, and are farther than the same-animal radius from every tracked tag. They are chained into tracklets; a tracklet counts when it has at least 10 boxes and a mean |bit logit| of at most 1. Two kinds are refused: a **fixed spot** (static, and its spot holds boxes on at least 2% of the frames outside the stay it belongs to -- a resting ant fills one long stay, a paint mark keeps coming back), and a tracklet a **tracked tag in a gap could also be** (its end within reach of that tag's last or next position, at most 60 frames away; reach is the 99th-percentile displacement of decoded tags over that many frames on this video, capped by the speed bound). A track starts from the longest tracklet left and repeatedly takes the tracklet behind the shortest reachable gap (at most 120 frames -- a resting ant can drop out of YOLO for over a second; overlapping pieces join when their shared frames sit on the same animal), then walks each end on a presence floor of 5 within one tag side, which follows a tag at rest seen at an angle. Across longer gaps (up to 1000 frames), where position alone cannot pick the animal, the track's own faint code decides: its pooled bits land near one codeword (126, 5 bits off, on video 000000), and a tracklet whose pooled bits are at most 4 bits from that codeword, within reach (the same percentile measured over long gaps) and fitting in the hole is linked, after which ordinary growth resumes. Finally, a piece the track jumps out to (more than 2 tag sides) and straight back from (returning within the same-animal radius of where it left) is dropped: it is another animal the track visited. Up to the missing number of tracks covering at least 2% of the frames are written as YOLO fills under placeholder ids from 10000; each found track joins the tracked tags before the next search, so two placeholders never share an animal. The pooled bits' nearest codeword is recorded as a hint only -- a silent tag's bits are weak evidence. On video 000000 it finds one track, 14 735 cells (82%, f0-17999), covering 93% of the hand-verified tag-126 track with 52 cells elsewhere; the round-trip rule removes two visits to an untagged ant at f17648-17787.

**Interpolation is checked afterwards.** Step 9 interpolates after the last jump check, so on the legacy path nothing ever tests the line it draws — one interpolated frame can bridge two unrelated fills 600 px apart. On the registry path, a bridge with any step faster than the speed bound is removed, and so is an interpolated cell sitting on another tag's evidence. Two colliding interpolated cells both go: neither is evidence, and one of them is wrong.

`--clf-verify-max-hamming` is bounded by the codebook, not freely tunable. tag36ARTag's 240 codewords sit a minimum of **12** bits apart — measured, and every ID's nearest neighbour is at exactly 12 — which would permit 5. But the classifier's bits are canonical by *training*, not by construction: the crop comes from an axis-aligned YOLO box at whatever angle the ant is lying at, and the network learned to undo that rotation. Across the four rotations the minimum separation falls to **10**, and 239 of the 240 IDs have some rotation of another ID only 10 bits away. `floor((10-1)/2) = 4` is the largest radius that cannot reach two codewords at once.

**Measured on video 000000** (`default_classifier_box_tta_rerun`, same detect throughout):

| Output | Cells | Two tags < 1 side apart | Steps faster than 1.5 sides | Steps > 100 px |
|--------|-------|-------------------------|-----------------------------|----------------|
| `--clf-verify False` | 484 661 | 64 | 5 920 | 31 |
| previous classifier verification | 495 221 | 312 | 5 981 | 29 |
| registry | 493 615 | **0** | **0** | **0** |

## Output Format

`clean` writes `<stem><dataname>_clean.pkl.zst` to `tracking/clean_data/` — a
wide frame indexed by frame number, with a `(tag_id, metric)` column
MultiIndex. Metrics are `center_x`, `center_y`, `ass_type`, `distance`, and
the eight corner coordinates `c0x` … `c3y`.

Pickles written by earlier yoto versions still load, and `clean` accepts them
as input.

Read corners with [`load_corners`](../api/io.md), which returns an
`(n, 4, 2)` array:

```python
from yoto import load_data, load_corners

df = load_data("/path/to/recordings/", dataname="myrun", video_nb=0)
quads = load_corners(df, tag_id="42")     # (n_frames, 4, 2)
```

Corners are only present where `ass_type == ORIGINAL`. A quad is a
measurement of where the tag physically was, so it is never interpolated,
never carried over onto a YOLO-filled row, and is cleared along with the
position when a jump block is deleted. Every other row's corners are `NaN`,
which means `load_corners` returns fewer finite quads than there are
positions — filter on `ass_type` (or on `np.isfinite`) before using them.

## Usage

### Command line

```bash
# Pass a video, a raw pickle, or a directory tree of recordings.
yoto clean /path/to/experiment.mp4
yoto clean /path/to/recordings/

# State how many tags are in the colony (reporting; in default mode with the
# classifier, also how many ids the long-gap stage may add)
yoto clean /path/to/experiment.mp4 --nb-tags 40

# Default mode without the classifier, or without its long-gap stage
yoto clean /path/to/experiment.mp4 --use-classifier False
yoto clean /path/to/experiment.mp4 --clf-long-gaps False

# The other modes
yoto clean /path/to/experiment.mp4 --clean-mode prototype
yoto clean /path/to/experiment.mp4 --clean-mode legacy

# Override defaults (prototype / legacy: --max-jump)
yoto clean /path/to/experiment.mp4 \
    --min-detection-frac 0.005 \
    --interp-limit 8

# Prototype / legacy YOLO-fill options (step 6)
yoto clean /path/to/experiment.mp4 --clean-mode prototype \
    --yolo-fill True \
    --tag-size-multiplier 2.0 \
    --max-consecutive-misses 10 \
    --yolo-fill-limit 0 \
    --rechain-affected-only False

# Prototype: fill through the tracklet registry, judged by the tag classifier.
# Needs the _clf_logits.npz sidecar from `detect --tag-classifier`.
yoto clean /path/to/experiment.mp4 --clean-mode prototype \
    --clf-verify True \
    --clf-verify-min-run 10 \
    --clf-verify-max-hamming 4 \
    --clf-verify-min-support 5 \
    --clf-verify-window 15 \
    --clf-min-margin 2.0 \
    --clf-max-rounds 4

# Prototype long-gap stage: classifier-seeded chains, ids admitted on reads, then
# the unreadable-tag search.  --nb-tags says how many ids to look for.
yoto clean /path/to/experiment.mp4 --clean-mode prototype --clf-verify True \
    --nb-tags 40 --clf-long-gaps True

# Disable YOLO-fill entirely
yoto clean /path/to/experiment.mp4 --yolo-fill False

# Prototype, experimental: long-gap recovery (step 7) + extra final jump pass (step 8)
yoto clean /path/to/experiment.mp4 --clean-mode prototype \
    --recover-long-gaps True \
    --min-gap-recovery-frames 10 \
    --final-jump-pass True

# px → mm calibration: measure the tag side length and stamp mm_per_px on the pkl
yoto clean /path/to/experiment.mp4 --tag-size 0.4

# Also write a flattened CSV next to each clean pickle
yoto clean /path/to/experiment.mp4 --csv

# Pickle per-step snapshots into <clean_dir>/<stem>_snapshots/ for notebook debugging.
# With --clf-verify, also registry_tracklets.csv: one row per tracklet --
# frames, verdict, cut reasons, where it was placed, and why if it was not.
yoto clean /path/to/experiment.mp4 --clean-mode prototype --debug-snapshots True

# Batch a tree, 3 videos at a time; or restrict to given 0-based indices
yoto clean /path/to/recordings/ --parallel 3
yoto clean /path/to/recordings/ --video-nb 0,2,5-9
```

When a video file is passed, `yoto clean` finds the matching raw pickle in
`<recording>/tracking/raw_data/` (using `--dataname` for the suffix, default
`_apriltagDetect14`) and auto-discovers the `_yolo` sidecar in the same
directory.

### Python API

`clean_video` mirrors `yoto clean` for one recording: it resolves the raw
pickle (from a pickle path or a video path), discovers the `_yolo` sidecar,
writes to `tracking/clean_data/`, and returns the cleaned frame.

```python
from yoto import clean_video

cleaned = clean_video("/path/to/experiment.mp4")
```

For full control, call `clean_tracking_data` on a DataFrame you loaded
yourself:

```python
from yoto.cleaning import clean_tracking_data
import pandas as pd

df = pd.read_pickle("/path/to/raw_tracking.pkl")
yolo_df = pd.read_pickle("/path/to/raw_tracking_yolo.pkl")
undecoded_df = yolo_df[~yolo_df["decoded"].astype(bool)].copy()

cleaned, ids, metrics = clean_tracking_data(
    df,
    min_detection_frac=0.005,
    interpolation_limit=5,
    max_jump_distance=100.0,
    undecoded_df=undecoded_df,        # enables step 6 (YOLO-fill)
    tag_size_multiplier=2.0,
    max_consecutive_misses=10,
    yolo_fill_limit=0,                # 0 = uncapped; misses control chain death
    rechain_affected_only=False,
    recover_long_gaps=False,          # step 7 (experimental)
    min_gap_recovery_frames=10,
    final_jump_pass=False,            # step 8 (experimental)
    tag_size_mm=0.4,                  # measures px→mm scale on the output
)

print(f"Error rate: {metrics['error_pct']:.2f}%")
print(f"Gaps filled: {metrics['filled_pct_of_gaps']:.1f}%")
print(f"Scale: {cleaned.attrs['yoto_mm_per_px']:.5f} mm/px")
```

The imaging scale is computed for you inside `clean_tracking_data`; the
underlying helper is also importable if you want to measure scale
without running the full cleaning pipeline:

```python
from yoto.cleaning import compute_pixel_scale

median_side_px, mm_per_px, n_samples = compute_pixel_scale(
    df, tag_size_mm=0.4, sample_size=5000
)
```

## Quality Metrics

The `metrics` dict returned alongside the cleaned DataFrame contains:

| Key | Description |
|-----|-------------|
| `total_samples` | `n_frames × n_IDs` |
| `total_detections` | All raw detections (good + jumps) — the "raw" count |
| `final_count` | Cells with any non-`NONE` assignment after all steps — read directly from the final array |
| `original_good_count` | Raw detections that survived the jump filter |
| `original_bad_count` | Raw detections deleted as jumps |
| `original_missing_count` | Frame/tag cells that were already NaN in the input |
| `total_gaps` | `original_bad_count + original_missing_count` |
| `error_pct` | Jump-rate as % of all detections |
| `original_bad_pct` | Jumps as % of total samples |
| `original_missing_pct` | Missing cells as % of total samples |
| `filled_count` | Cells filled by step-9 linear interpolation (step 3's is removed after the jump check) |
| `filled_pct_of_total` | Interpolated cells as % of total samples |
| `filled_pct_of_gaps` | Interpolated cells as % of all gaps |
| `yolo_inferred_count` | Cells recovered by YOLO-fill (`ASS_TYPE_YOLO_INFERRED`) |
| `yolo_inferred_pct_of_gaps` | YOLO-fill recoveries as % of all gaps |
| `yolo_pruned_count` | YOLO_INFERRED cells dropped by collision resolution |
| `yolo_rechained_count` | Cells re-filled by step 6c after pruning |
| `nb_tags` | Tags the recording is known to contain (`0` when `--nb-tags` is not given) |
| `n_missing_ids` | `nb_tags` minus kept IDs, floored at 0 (over-detection means spurious decodes, not negative tags) |
| `occupancy_mean` / `occupancy_median` | Tags located per frame, any provenance |
| `occupancy_min` / `occupancy_max` | Range of tags located per frame |
| `occupancy_frac` | `occupancy_mean / nb_tags` (`0.0` without `--nb-tags`) |
| `clf_runs_checked` | Tracklets long and legible enough to read (0 unless the registry ran) |
| `clf_runs_no_opinion` | Tracklets that ended with no verdict |
| `clf_cells_reassigned` | Cells placed under a tag other than the one whose chain built them |
| `clf_segments_wrong` / `clf_cells_rejected` / `clf_cells_refilled` | Retired with the previous verification; always 0 |
| `clf_candidates` | Notes recorded for stretches naming an untracked tag |
| `fill_tracklets_total` / `_assigned` / `_unassigned` | Tracklets the registry judged, placed, and left out |
| `fill_cells_assigned` | Cells the registry wrote |
| `fill_cells_unverified` | Of those, cells placed with no verdict — how much of the fill rests on continuity alone |
| `fill_cuts_classifier` / `fill_cuts_trajectory` | Cuts on identity and on the speed bound |
| `fill_cells_dropped_decode` | Frames duplicating a decode of the tag they read as |
| `fill_cells_dropped_same_animal` | Frames that would put two tags on one animal |
| `fill_cells_dropped_conflict` | Frames that would put two tags on one box, or two positions on one tag |
| `fill_cells_dropped_continuity` | Cells of pieces that joined nothing, or would break the speed bound at a seam |
| `fill_interp_removed_speed` / `_same_animal` | Interpolated cells removed after step 9 |
| `fill_rounds_used` | Registry rounds run |
| `fill_cells_dropped_misread` | Cells of no-verdict tracklets not placed because a legible read names another tracked tag |
| `fill_cells_trimmed_at_seam` | Unread fills cleared so a read tracklet could join its tag |
| `fill_seeds` | Free boxes that seeded a chain (`--clf-seed-min-reads` > 0) |
| `clf_ids_admitted` | Ids kept below the decode floor on classifier reads (`--clf-admit-ids True`); details in attrs `yoto_clf_admitted_ids` |
| `fill_seeded_tracklets_assigned` / `fill_seeded_cells_assigned` | Seeded tracklets placed, and their cells |
| `n_decoded_ids` | Ids kept on AprilTag decodes alone (stage [1] of the summary) |
| `clf_unreadable_found` / `clf_unreadable_cells` | Placeholder tracks the unreadable-tag search wrote, and their cells; details in attrs `yoto_clf_unreadable_tracks` |

All `fill_*` keys are present, at 0, when the legacy fill ran.
| `long_gap_recovered_count` | Cells filled by step 7 long-gap recovery (0 unless enabled) |
| `final_jump_deleted_count` | Cells removed by step 8 final-jump-pass (0 unless enabled) |
| `tag_size_px` | Median measured tag side length in pixels — the YOLO-fill search radius is this × `tag_size_multiplier` |
| `max_move_px` | 99th-percentile frame-to-frame movement across all `ORIGINAL` detections. Informational only; not used as a threshold. |

## Assignment Types

Each frame/tag pair has an `ass_type` code:

| Code | Constant | Meaning |
|------|----------|---------|
| 0 | `ASS_TYPE_NONE` | No data |
| 1 | `ASS_TYPE_ORIGINAL` | Original AprilTag detection |
| 2 | `ASS_TYPE_INTERPOLATED` | Linear interpolation |
| 3 | `ASS_TYPE_YOLO_INFERRED` | Position inferred from an undecoded YOLO box |

## Pickle Attributes

Every clean pickle carries a small metadata block on `frame_data.attrs`
(a plain `dict` that survives `pd.read_pickle`).  It records the YOTO
version, the knobs the run used, count summaries for each cleaning
pass, and the imaging scale.  This makes a pickle self-describing — you
can reload one months later and recover the exact parameters and a
mm-per-pixel conversion without re-running anything.

```python
import pandas as pd

df = pd.read_pickle("recording_clean.pkl.zst")
print(df.attrs["yoto_mm_per_px"])         # e.g. 0.00803
print(df.attrs["yoto_yolo_filled_count"]) # e.g. 12_437
mm = df[(42, "center_x")].diff().abs() * df.attrs["yoto_mm_per_px"]
```

### Provenance

| Attribute | Type | Meaning |
|-----------|------|---------|
| `yoto_version` | str | YOTO version that wrote this clean pickle |
| `yoto_detect_version` | str | YOTO version that wrote the input detect pickle |
| `yoto_stage` | str | `"clean"` for cleaned pickles; `"detect"` on raw pickles |
| `yoto_cleaned_utc` | str | ISO-8601 UTC timestamp of this clean run |

### Detect-stage attributes (carried over)

The cleaner copies every attribute it found on the input detect pickle
onto its output, then overlays the clean-stage fields on top.  These
are the ones the `yoto detect` run stamps — they survive into the
clean pickle so the full pipeline configuration is recoverable from a
single file.

| Attribute | Type | Meaning |
|-----------|------|---------|
| `yoto_pipeline` | str | `"simple"` (portable Ultralytics) or `"fast"` (NVDEC + GPU-resident) |
| `yoto_video` | str | Absolute path to the source video |
| `yoto_created_utc` | str | ISO-8601 UTC timestamp of the detect run |
| `yoto_yolo_weights` | str | Path to the YOLO weights used for detection |
| `yoto_preset` | str \| None | AprilTag preset (built-in name or JSON path), or `None` for defaults |
| `yoto_pad_ratio` | float | Per-axis padding ratio applied around each YOLO box before AprilTag decoding |
| `yoto_tag_family` | str | AprilTag family passed to the decoder |
| `yoto_max_tag_id` | int | Cutoff above which decodes were discarded |
| `yoto_silence_ids` | list[int] | Tag IDs dropped unconditionally (empty when unused) |
| `yoto_no_enhance` | bool | Whether image enhancement was skipped |
| `yoto_n_frames` | int | Frames processed by the detect run |
| `yoto_apriltag_params` | dict | AprilTag and enhancement parameters as used, after merging the preset -- records the values even if the preset file later changes |
| `yoto_conf_threshold` | float | YOLO confidence threshold (absent with `--no-yolo`) |
| `yoto_iou_threshold` | float | YOLO NMS IoU threshold (video pipelines) |
| `yoto_tag_offset_filter` | bool | Whether decodes far from their YOLO box centre were rejected |
| `yoto_max_tag_offset_ratio` | float | Offset limit as a fraction of the box side; `inf` when the filter is off |
| `yoto_batch_size` | int | Frames per GPU batch (`fast` only).  Changes the results: half-precision YOLO output depends on it, and one moved box changes every crop in its frame, so about 1.6% of decodes differ between batch 2 and batch 8.  Compare detect runs only at the same batch size |
| `yoto_target_size` | int | YOLO input resolution (`fast` only) |
| `yoto_no_apriltag` | bool | AprilTag decoder skipped (`fast` only) |
| `yoto_tag_classifier` | str \| None | Classifier checkpoint run alongside AprilTag (`fast` only) |
| `yoto_tag_classifier_tta` | bool \| None | Whether the classifier averaged four rotations; `None` without a classifier |
| `yoto_allowed_ids` | list[int] \| None | `--allowed-ids` codebook restriction, or `None` |

Pickles written before these keys existed simply lack them; read them with
`df.attrs.get(...)`.

### YOLO-fill knobs and counts

| Attribute | Type | Meaning |
|-----------|------|---------|
| `yoto_nb_tags` | int \| None | Value of `--nb-tags`, or `None` |
| `yoto_below_floor_ids` | list | `(tag_id, decode_count)` for every ID dropped at step 1, best-supported first |
| `yoto_tag_size_px` | float | Median measured tag side length in pixels |
| `yoto_tag_size_multiplier` | float | Multiplier on `tag_size_px` giving the YOLO-fill search radius |
| `yoto_max_move_px` | float | 99th-percentile frame-to-frame movement across `ORIGINAL` detections. Informational only. |
| `yoto_yolo_fill_limit` | int | Hard cap on YOLO-fill gap length (0 = unlimited; chains die via `max_consecutive_misses`) |
| `yoto_max_consecutive_misses` | int | Consecutive miss frames before a chain anchor is cleared |
| `yoto_rechain_affected_only` | bool | Whether the step-6c re-chain restricted candidates to pruned tags |
| `yoto_yolo_filled_count` | int | Cells filled by YOLO-fill (`ASS_TYPE_YOLO_INFERRED`) |
| `yoto_yolo_pruned_count` | int | YOLO_INFERRED cells dropped by collision resolution / cross-track pruning |
| `yoto_yolo_rechained_count` | int | Cells re-filled by step 6c after pruning |

### Classifier path (tracklet registry)

| Attribute | Type | Meaning |
|-----------|------|---------|
| `yoto_clf_verify` | bool | Whether the registry ran (needs `--clf-verify`, a readable sidecar, and a `clf_bit_margin` column) |
| `yoto_clf_max_rounds`, `yoto_same_animal_frac`, `yoto_max_speed_frac` | int, float, float | Registry settings — written only when it ran |
| `yoto_fill_*` | int | Every `fill_*` metric above — written only when it ran |
| `yoto_clf_verify_min_run` | int | Shortest tracklet read, in frames |
| `yoto_clf_verify_max_hamming` | int | Largest bit disagreement counted as agreement |
| `yoto_clf_verify_min_support` | int | Fewest usable boxes needed before a verdict is acted on |
| `yoto_clf_min_margin` | float | Bit-margin floor for a frame to contribute to an identity read |
| `yoto_clf_verify_window` | int | Legible frames pooled per rolling window |
| `yoto_clf_runs_checked` | int | Tracklets long and legible enough to read |
| `yoto_clf_cells_reassigned` | int | Cells placed under a tag other than the one whose chain built them |
| `yoto_clf_runs_no_opinion` | int | Tracklets that ended with no verdict |
| `yoto_clf_candidates` | list | One note per stretch naming an untracked tag: `tag_id`, `source_tag`, `frame_start`, `frame_end`, `n_frames`, `n_legible`, `mean_margin` |
| `yoto_clf_find_unreadable` | bool | Whether the unreadable-tag search was on |
| `yoto_clf_unreadable_tracks` | list | One entry per placeholder track: `tag_id`, `cells`, `cover`, `first_frame`, `last_frame`, and the hint `nearest_id`, `nearest_hamming`, `second_hamming` |
| `yoto_unreadable_*` | int | The search's counts: silent tracklets, fixed spots and ambiguous tracklets refused, tracks and cells written |

### Long-gap recovery (experimental)

| Attribute | Type | Meaning |
|-----------|------|---------|
| `yoto_recover_long_gaps` | bool | Whether step 7 (`--recover-long-gaps`) ran |
| `yoto_min_gap_recovery_frames` | int | Minimum gap length step 7 attempts to fill |
| `yoto_long_gap_recovered_count` | int | Cells filled by the long-gap recovery walk |

### Final jump pass (experimental)

| Attribute | Type | Meaning |
|-----------|------|---------|
| `yoto_final_jump_pass` | bool | Whether the extra step-8 jump-block pass ran |
| `yoto_final_jump_deleted_count` | int | Cells deleted by the step-8 pass |

### Imaging scale

Measured at the *start* of cleaning, from the decoded AprilTag corners in
the input pickle — before any tag filtering, so the sample is as broad as
possible.  See
[`compute_pixel_scale`](../api/cleaning.md#yoto.cleaning.compute_pixel_scale)
for the stratified sampling logic.

| Attribute | Type | Meaning |
|-----------|------|---------|
| `yoto_tag_size_mm` | float | Physical side length of one tag border, supplied via `--tag-size` (default 0.4) |
| `yoto_median_tag_side_px` | float | Median measured side length in pixels (`nan` if no corners) |
| `yoto_mm_per_px` | float | `tag_size_mm / median_tag_side_px` — multiply pixel distances by this to get mm |
| `yoto_scale_sample_count` | int | Number of tag instances sampled to compute the median |
