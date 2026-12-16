"use strict";

const el = (id) => document.getElementById(id);
let selectedSource = null;

async function jsonFetch(url, opts) {
  const res = await fetch(url, opts);
  const body = res.status === 204 ? null : await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
  }
  return body;
}

// Whether the one error line currently shows a message that came from
// the status poll, and the last status error it rendered. Together they
// keep the poll from re-asserting one stale failure once a second for
// the rest of the process's life, and from overwriting a codec-refusal
// or busy message the operator has to read.
let errorFromStatus = false;
let lastStatusError = null;

// Seconds as hh:mm:ss. Hours are not wrapped at 24: a multi-day run
// reads 52:10:04, not 04:10:04.
function hms(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  return [h, m, s].map((v) => String(v).padStart(2, "0")).join(":");
}

function showError(message, fromStatus) {
  el("error").textContent = message || "";
  errorFromStatus = !!message && !!fromStatus;
}

async function loadSources(rescan) {
  const body = await jsonFetch(
    rescan ? "/api/sources/rescan" : "/api/sources",
    rescan ? { method: "POST" } : undefined
  );
  const list = el("source-list");
  list.innerHTML = "";
  for (const src of body.sources) {
    const li = document.createElement("li");
    li.textContent = src.label + (src.detail ? ` — ${src.detail}` : "");
    li.className = src.reachable ? "" : "unreachable";
    if (src.reachable) {
      li.addEventListener("click", () => {
        selectedSource = src.spec;
        for (const other of list.children) other.classList.remove("selected");
        li.classList.add("selected");
      });
    }
    list.appendChild(li);
  }
}

// Toggling video off must CLOSE the MJPEG response, not merely hide the
// image — the open response is what keeps the server copying and encoding.
let videoStarted = false;

function setVideo(on) {
  const img = el("video");
  videoStarted = on;
  if (on) {
    img.src = `/video.mjpg?t=${Date.now()}`;
  } else {
    img.removeAttribute("src");
  }
}

const pct = (v, digits) =>
  v === null || v === undefined ? "–" : `${(100 * v).toFixed(digits)}%`;

// The classifier's agreement with AprilTag on the boxes AprilTag read:
// the only ground truth on live pixels. "other" is the error that matters.
function renderClassifier(clf) {
  const line = el("clf-line");
  if (!clf) {
    line.hidden = true;
    return;
  }
  line.hidden = false;
  line.className = clf.family_ok ? "muted" : "warn";
  line.textContent = clf.family_ok
    ? `Classifier: ${pct(clf.same, 1)} same, ${pct(clf.other, 2)} other ` +
      `(n ${clf.n}), cut-off ${Number(clf.cutoff).toFixed(3)}, ${clf.device}`
    : `Classifier off: it reads ${clf.family} tags, the session decodes ` +
      "another family.";
}

function renderTags(tags) {
  const box = el("tags-box");
  if (!tags) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  el("tags-seen").textContent = tags.nb_tags
    ? `Tags seen: ${tags.seen} / ${tags.nb_tags}`
    : `Tags seen: ${tags.seen}`;
  el("tags-missing").textContent = tags.missing.length
    ? `Not seen for a while: ${tags.missing.join(", ")}`
    : "";
  const list = el("tags-admitted");
  list.innerHTML = "";
  for (const a of tags.admitted) {
    const item = document.createElement("li");
    item.appendChild(
      document.createTextNode(
        `Tag ${a.tag_id} admitted from ${a.reads} classifier reads `
      )
    );
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.dataset.tag = String(a.tag_id);
    remove.addEventListener("click", async () => {
      try {
        await jsonFetch("/api/track/admitted/remove", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tag_id: a.tag_id }),
        });
        refreshStatus();
      } catch (err) {
        showError(err.message);
      }
    });
    item.appendChild(remove);
    list.appendChild(item);
  }
}

async function refreshStatus() {
  try {
    const st = await jsonFetch("/api/status");
    // Started by yoto live-hub: the camera is fixed, so no source picker.
    el("camera-panel").hidden = !!st.hub_child;
    if (st.camera) document.title = `yoto live — camera ${st.camera}`;
    el("session-state").textContent = st.running
      ? "running"
      : st.last_error
      ? "error"
      : "idle";
    const rows = [
      ["captured fps", st.capture_fps.toFixed(1)],
      ["processed fps", st.processed_fps.toFixed(1)],
      ["processed", st.processed],
      ["dropped", st.dropped],
      ["failed", st.failed],
      ["read errors", st.read_errors],
      ["sink errors", st.sink_errors],
      ["unique tags", st.tag_count],
      ["stalled", st.stalled],
    ];
    el("counters").innerHTML = rows
      .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`)
      .join("");
    // A session that ended by itself (max-frames, or the recording it
    // tracked finishing) keeps its path until it is stopped, and that
    // file is already final — so the verb follows `running`.
    el("output-path").textContent = st.output_pkl
      ? `${st.running ? "Writing" : "Wrote"} ${st.output_pkl}`
      : st.running
      ? "Monitor only — nothing is being written"
      : "";
    // A recording this process started keeps running past a session
    // stop or crash — only the explicit Stop control ends it — so this
    // stays visible whenever ``still_recording`` is set, not only while
    // tracking is unhappy about it.
    const stillRecording = el("still-recording");
    if (st.still_recording) {
      stillRecording.hidden = false;
      const forSpan =
        st.recording_elapsed === null || st.recording_elapsed === undefined
          ? ""
          : ` — ${hms(st.recording_elapsed)}`;
      stillRecording.textContent =
        `Recording in progress: ${st.still_recording}${forSpan}`;
    } else {
      stillRecording.hidden = true;
    }
    // A running recording's codec cannot be changed, so a reloaded page
    // must show the one that is rolling rather than the default it would
    // otherwise offer. The field under the cursor is left alone.
    const codecInput = el("codec-input");
    if (st.recording_codec && codecInput !== document.activeElement) {
      codecInput.value = st.recording_codec;
    }
    // A name only reaches Motif when yoto is the one starting the
    // recording. With one already rolling, Start Recording adopts it —
    // it is already named — so an editable field would look like it did
    // something it cannot do.
    for (const [id, note] of [
      ["recording-name", "This recording is already named; stop it to start a named one."],
      ["recording-duration", "This recording's length was set when it started."],
    ]) {
      const field = el(id);
      field.disabled = !!st.still_recording;
      field.title = st.still_recording ? note : "";
    }
    const warn = el("recording-warning");
    if (st.recording_without_tracking) {
      warn.hidden = false;
      warn.textContent =
        "Recording is running with NO tracking. Tracking failed; the video " +
        "is still being recorded.";
    } else {
      warn.hidden = true;
    }
    el("rebuild-indicator").hidden = !st.detector_rebuilding;
    renderClassifier(st.classifier);
    renderTags(st.tags);
    // The Start button is not the only way a session begins: a page
    // loaded (or reloaded) against a session already running must show
    // the video its checked toggle promises, not an empty <img>.
    if (st.running && !videoStarted && el("video-toggle").checked) {
      setVideo(true);
    }
    // MJPEG leaves the last frame it received on screen, so a session
    // that ends — including one ended by stopping its recording — would
    // otherwise keep showing a still image that looks live. Close the
    // stream and say so instead.
    if (!st.running && videoStarted) setVideo(false);
    el("video-idle").hidden = st.running || !el("video-toggle").checked;
    if (st.last_error) {
      // Asserted once per distinct error. `last_error` is only cleared by
      // the next session start, so re-showing it every second would bury
      // every other message the page has to deliver.
      if (st.last_error !== lastStatusError) showError(st.last_error, true);
    } else if (errorFromStatus) {
      // The error the line is showing is this poll's to clear.
      showError("");
    }
    lastStatusError = st.last_error || null;
  } catch (err) {
    // The page cannot reach the server: that outranks anything else the
    // line might be showing, and it is a live condition, not a stale one.
    showError(err.message, true);
  }
}

el("rescan-btn").addEventListener("click", () =>
  loadSources(true).catch((e) => showError(e.message))
);

el("start-btn").addEventListener("click", async () => {
  showError("");
  if (!selectedSource) {
    showError("Pick a camera first.");
    return;
  }
  try {
    await jsonFetch("/api/session/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source: selectedSource,
        save_tracking: false,
      }),
    });
    if (el("video-toggle").checked) setVideo(true);
  } catch (err) {
    showError(err.message);
  }
  refreshStatus();
});

el("stop-btn").addEventListener("click", async () => {
  try {
    await jsonFetch("/api/session/stop", { method: "POST" });
    setVideo(false);
  } catch (err) {
    showError(err.message);
  }
  refreshStatus();
});

el("video-toggle").addEventListener("change", (e) => setVideo(e.target.checked));

async function pushView() {
  await jsonFetch("/api/view", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      scale: Number(el("scale-select").value),
      quality: Number(el("quality-range").value),
      show_yolo: el("overlay-yolo").checked,
      show_quads: el("overlay-quads").checked,
      show_ids: el("overlay-ids").checked,
    }),
  });
}

el("scale-select").addEventListener("change", () =>
  pushView().catch((e) => showError(e.message))
);
el("quality-range").addEventListener("change", () =>
  pushView().catch((e) => showError(e.message))
);
for (const id of ["overlay-yolo", "overlay-quads", "overlay-ids"]) {
  el(id).addEventListener("change", () =>
    pushView().catch((e) => showError(e.message))
  );
}

el("snapshot-btn").addEventListener("click", () => {
  window.open(`/api/snapshot.png?t=${Date.now()}`, "_blank");
});

// Fullscreen the video and its overlay, not the whole page: the wrapper
// is what holds the stream, so the browser scales that alone and the
// controls get out of the way. The stream keeps pulling throughout —
// this changes nothing server-side, so detection never notices.
el("fullscreen-btn").addEventListener("click", () => {
  const wrap = el("video-wrap");
  // Prefixed names are still what Safari and older WebKit expose, and a
  // missing one must not throw and kill every handler after this.
  const exit =
    document.exitFullscreen ||
    document.webkitExitFullscreen ||
    document.msExitFullscreen;
  const already =
    document.fullscreenElement || document.webkitFullscreenElement;
  if (already) {
    if (exit) exit.call(document);
    return;
  }
  const request =
    wrap.requestFullscreen ||
    wrap.webkitRequestFullscreen ||
    wrap.msRequestFullscreen;
  if (!request) {
    showError("This browser will not let the page go fullscreen.");
    return;
  }
  // Returns a promise in every modern browser; a rejection means the
  // user dismissed the prompt, which is not an error worth shouting
  // about, but a silent rejection would log an unhandled promise.
  Promise.resolve(request.call(wrap)).catch(() => {});
});

const TIER_LABEL = { 1: "instant", 2: "rebuilds decoder", 3: "restart required" };
const TIER_ORDER = [1, 2, 3];
// A tier the server reports but this panel does not know gets its own
// group: the previous `groups[def.tier].push(...)` threw a TypeError that
// escaped loadParams and left the entire panel permanently blank.
const TIER_OTHER = "other";

// name -> the single input rendered for that parameter. The rows are built
// once and patched in place on every poll; rebuilding them would discard
// an in-progress edit, wipe any text selection, and churn one input and
// one closure per parameter per second.
const paramInputs = new Map();
// name -> the value the server last reported, so a field left empty or
// half-typed can be restored instead of submitted.
const paramValues = new Map();

function paramText(value) {
  if (value === null || value === undefined) return "";
  if (Array.isArray(value)) return value.join(", ");
  return String(value);
}

// One arrow click should nudge a knob, not jump across its whole range.
// `step="any"` makes the browser step by 1, which for a 0–1 knob like
// `conf` is the entire scale — the arrows and the wheel both moved it
// from 0.25 to 1.0 in a single click.
function numberStep(def) {
  if (def.kind === "int") return def.odd ? 2 : 1;
  const [lo, hi] = def.range;
  if (lo === null || hi === null) return "any";
  const span = hi - lo;
  if (span <= 2) return 0.01;
  if (span <= 20) return 0.1;
  return 1;
}

// A menu for a knob with a fixed set of values (the tag family, the
// enhancement stages). An option missing from the list — a family given on
// the command line that the menu does not know — is added so the menu
// still shows what is actually running.
function ensureOption(select, value) {
  const text = paramText(value);
  // `children` is an HTMLCollection in a browser: no array methods.
  if (Array.from(select.children).some((o) => o.value === text)) return;
  const opt = document.createElement("option");
  opt.value = text;
  opt.textContent = text;
  select.appendChild(opt);
}

function paramRow(name, def) {
  const row = document.createElement("label");
  row.className = "param-row";
  const input = document.createElement(def.choices ? "select" : "input");
  if (def.choices) {
    for (const choice of def.choices) ensureOption(input, choice);
    // Firefox steps a focused menu on the wheel too, and a stray scroll
    // over the tag family would switch the decoder mid-run.
    input.addEventListener("wheel", () => input.blur(), { passive: true });
  } else if (def.kind === "bool") {
    input.type = "checkbox";
  } else if (def.kind === "str") {
    // A number input holding a string shows empty, and `disabled` would
    // make a long weights path unfocusable, unselectable and unscrollable
    // — so the read-only tier-3 values are text inputs the operator can
    // click into and copy from, with the full value also on hover.
    input.type = "text";
    input.readOnly = true;
    row.classList.add("param-row-str");
  } else if (def.kind === "list") {
    // A list of whole tag IDs, typed as a comma-separated list: the knob
    // for silencing a tag that has fallen off an ant and is producing
    // junk detections mid-run.
    input.type = "text";
    input.placeholder = "e.g. 12, 45";
    row.classList.add("param-row-str");
  } else {
    input.type = "number";
    if (def.optional) input.placeholder = "optional";
    input.dataset.param = name;
    if (def.range[0] !== null) input.min = def.range[0];
    if (def.range[1] !== null) input.max = def.range[1];
    input.step = numberStep(def);
    // A wheel event over a *focused* number input changes its value in
    // every major browser. Scrolling the panel to reach a field lower
    // down therefore retunes whatever the cursor passed over, and the
    // new value is submitted the moment focus leaves — which is how a
    // click on `tag_family` silently killed decoding. Dropping focus on
    // wheel leaves the page scrolling and the value alone.
    input.addEventListener("wheel", () => input.blur(), { passive: true });
  }
  // "change", never "input": a tier-2 edit costs a 425 ms rebuild.
  input.addEventListener("change", () => submitParam(name, def, input));
  // The label is the key unless the key would mislead — `track_fill`
  // governs only the YOLO gap-fill, not the extrapolation beside it, so
  // it says so.  The key stays on hover, since that is what the CLI
  // flag and the change log call it.
  const shown = def.label && def.label !== name ? def.label : name;
  row.title = name;
  row.append(document.createTextNode(shown + " "), input);
  paramInputs.set(name, input);
  return row;
}

// Grouped by what a knob is FOR, not by what it costs to change — tier
// is a cost model, and it put the YOLO thresholds next to the sharpening
// stages in one undifferentiated list.  The cost still matters, so each
// heading carries the tier note for the knobs beneath it.
function buildParamRows(host, params, order) {
  const groups = new Map();
  for (const [name, def] of Object.entries(params)) {
    const key = def.group || "Other";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push([name, def]);
  }
  // Server-declared order first, then anything it did not mention, so a
  // group added in Python needs no change here.
  const seen = new Set(order || []);
  const ordered = (order || []).concat(
    [...groups.keys()].filter((g) => !seen.has(g))
  );
  for (const key of ordered) {
    const group = groups.get(key);
    if (!group || !group.length) continue;
    const heading = document.createElement("h3");
    // Every knob in a group usually shares a tier; say so once rather
    // than per row.
    const tiers = new Set(group.map(([, d]) => d.tier));
    const note =
      tiers.size === 1 ? TIER_LABEL[[...tiers][0]] : "mixed cost to change";
    heading.textContent = note ? `${key} — ${note}` : key;
    host.appendChild(heading);
    for (const [name, def] of group) host.appendChild(paramRow(name, def));
  }
}

function patchParam(name, def, force) {
  const input = paramInputs.get(name);
  if (!input) return;
  paramValues.set(name, def.value);
  // The field under the cursor is left alone, so a poll cannot retype an
  // edit in progress — except when the server has just refused what is in
  // it, in which case it is the one field that is certainly wrong.
  if (!force && input === document.activeElement) return;
  if (input.type === "checkbox") {
    input.checked = !!def.value;
    input.disabled = !def.editable;
  } else if (input.readOnly) {
    input.value = paramText(def.value);
    input.title = paramText(def.value);
  } else if (def.choices) {
    ensureOption(input, def.value);
    input.value = paramText(def.value);
    input.disabled = !def.editable;
  } else {
    input.value = paramText(def.value);
    input.disabled = !def.editable;
  }
}

// `step` sizes the arrows; it is not a constraint. A preset can hold a
// legitimate 0.125 under a 0.01 step, and refusing to submit that would
// strand the operator — so a step mismatch is not "unusable". The server
// validates ranges and odd-only values regardless.
function usableNumber(input) {
  const v = input.validity;
  return (
    input.value !== "" && !v.badInput && !v.rangeOverflow && !v.rangeUnderflow
  );
}

function parseIdList(text) {
  if (text.trim() === "") return [];
  const ids = [];
  for (const part of text.split(",")) {
    const token = part.trim();
    if (!/^\d+$/.test(token)) return null;
    ids.push(Number(token));
  }
  return ids;
}

function submitParam(name, def, input) {
  let value;
  if (def.kind === "bool") {
    value = input.checked;
  } else if (def.choices) {
    value = input.value;
  } else if (def.kind === "list") {
    value = parseIdList(input.value);
    if (value === null) {
      showError(
        `${name}: expected whole tag IDs like "12, 45" — ` +
          "restored the value in effect."
      );
      input.value = paramText(paramValues.get(name));
      return;
    }
  } else if (def.optional && input.value.trim() === "") {
    value = null; // an optional knob cleared: "not given"
  } else if (!usableNumber(input)) {
    // `Number("")` is 0, and 0 is in range for most of these knobs, so
    // clearing `conf` and tabbing away would silently accept every YOLO
    // box. Nothing is sent; the value in effect goes back on screen.
    const shown = input.value === "" ? "an empty field" : `"${input.value}"`;
    showError(
      `${name}: ${shown} cannot be applied — restored the value in effect.`
    );
    input.value = paramText(paramValues.get(name));
    return;
  } else {
    value = Number(input.value);
  }
  jsonFetch("/api/params", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ [name]: value }),
  })
    .then((body) => {
      showError("");
      // PUT answers with the same describe() body, so the panel resyncs
      // from the response rather than issuing another GET.
      applyParams(body);
    })
    .catch((err) => {
      showError(err.message);
      // A value the server refused must never stay on screen just because
      // the cursor is still in the box, so the offending field is patched
      // past the focus guard.
      loadParams(name).catch((e) => showError(e.message));
    });
}

function applyParams(body, forceName) {
  el("params-lock-banner").hidden = !body.locked;
  // PUT /api/params answers with the same body minus `rebuild`, so an
  // absent key means "no news", not "no error" — only the status of a
  // body that carries one may move the banner.
  if (body.rebuild) {
    const rebuildError = el("rebuild-error");
    if (body.rebuild.last_error) {
      rebuildError.hidden = false;
      rebuildError.textContent =
        "Decoder rebuild FAILED — the displayed tier-2 parameters are NOT " +
        "in effect; the previous decoder is still running. " +
        `(${body.rebuild.last_error})`;
    } else {
      rebuildError.hidden = true;
    }
  }
  if (!paramInputs.size)
    buildParamRows(el("params-panel"), body.params, body.groups);
  for (const [name, def] of Object.entries(body.params)) {
    patchParam(name, def, name === forceName);
  }
}

async function loadParams(forceName) {
  applyParams(await jsonFetch("/api/params"), forceName);
}

el("unlock-btn").addEventListener("click", async () => {
  if (!window.confirm(
    "Unlocking lets you change parameters while data is being written. " +
    "The run will no longer be uniform. The change will be recorded in " +
    "the output file. Continue?")) return;
  try {
    await jsonFetch("/api/params/unlock", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ acknowledged: true }),
    });
    loadParams().catch((e) => showError(e.message));
  } catch (err) { showError(err.message); }
});

// Both recording handlers refresh the status BEFORE showing their own
// error: a codec refusal or a busy control is the message the operator
// needs, and a refresh afterwards could replace it with a session error.
el("record-start-btn").addEventListener("click", async () => {
  try {
    await jsonFetch("/api/recording/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        codec: el("codec-input").value,
        name: el("recording-name").value.trim() || null,
        save_tracking: el("save-toggle").checked,
        output_dir: el("output-dir").value.trim() || null,
        duration: el("recording-duration").value.trim() || null,
      }),
    });
    showError("");
    loadParams().catch((e) => showError(e.message));
    refreshStatus();
  } catch (err) {
    await refreshStatus();
    showError(err.message);
  }
});

el("record-stop-btn").addEventListener("click", async () => {
  try {
    await jsonFetch("/api/recording/stop", { method: "POST" });
    showError("");
    refreshStatus();
  } catch (err) {
    await refreshStatus();
    showError(err.message);
  }
});

// One button per saved preset, so a preset tuned offline is one click
// away and a new one appears here without touching this page.
async function loadPresets() {
  const body = await jsonFetch("/api/params/presets");
  const row = el("preset-buttons");
  row.innerHTML = "";
  for (const name of body.presets) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${name.toUpperCase()} mode`;
    button.title = `Apply the ${name} preset to the running session`;
    button.addEventListener("click", async () => {
      try {
        applyParams(await jsonFetch("/api/params/preset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name }),
        }));
        showError("");
      } catch (err) {
        showError(err.message);
      }
    });
    row.appendChild(button);
  }
}

// Save writes every parameter; Load takes that file or any AprilTag
// preset file. Load is all or nothing, except YOLO weights a running
// process cannot swap — the server names those instead.
for (const [id, verb] of [["params-save-btn", "save"], ["params-load-btn", "load"]]) {
  el(id).addEventListener("click", async () => {
    const path = await pickFile(
      "params-file",
      verb === "save" ? "save" : "open",
      verb === "save" ? "Save yoto parameters" : "Load parameters or a preset"
    );
    if (!path) return;
    try {
      const body = await jsonFetch(`/api/params/${verb}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      applyParams(body);
      showError((body.notes || []).join(" "));
    } catch (err) {
      showError(err.message);
    }
  });
}

loadPresets().catch((e) => showError(e.message));
loadSources(false).catch((e) => showError(e.message));
refreshStatus();
loadParams().catch((e) => showError(e.message));
setInterval(() => {
  refreshStatus();
  loadParams().catch((e) => showError(e.message));
  refreshAlert().catch(() => {});
}, 1000);


// -- the tracking-folder picker ----------------------------------------
// The server walks its own filesystem: a browser will not disclose a real
// path for a directory the user picks, and the path has to mean something
// to the machine that writes the pickle, which is the server.
let folderPath = null;

async function showFolders(path) {
  const query = path ? `?path=${encodeURIComponent(path)}` : "";
  // Open the panel first, so a failure is reported where the operator
  // just clicked rather than only in the page-wide error line, which
  // sits far enough up the page to read as "the button did nothing".
  el("folder-picker").hidden = false;
  const body = await jsonFetch(`/api/folders${query}`);
  folderPath = body.path;
  el("folder-path").textContent = body.path;
  el("folder-up").disabled = !body.parent;
  el("folder-up").dataset.parent = body.parent || "";
  const warn = el("folder-warn");
  warn.hidden = body.writable;
  warn.textContent = body.writable
    ? ""
    : "This folder is not writable — tracking data could not be saved here.";
  const list = el("folder-list");
  list.innerHTML = "";
  if (!body.dirs.length) {
    const empty = document.createElement("li");
    empty.className = "muted";
    empty.textContent = "no subfolders";
    list.appendChild(empty);
    return;
  }
  for (const name of body.dirs) {
    const item = document.createElement("li");
    const link = document.createElement("button");
    link.type = "button";
    link.className = "folder-entry";
    link.textContent = name;
    link.addEventListener("click", () =>
      browseTo(`${body.path.replace(/\/$/, "")}/${name}`)
    );
    item.appendChild(link);
    list.appendChild(item);
  }
}

function browseTo(path) {
  showFolders(path).catch((err) => {
    const warn = el("folder-warn");
    warn.hidden = false;
    warn.textContent = `Could not list folders: ${err.message}`;
    el("folder-list").innerHTML = "";
    el("folder-path").textContent = path || "";
    showError(err.message);
  });
}

// Ask the machine running yoto for its own folder dialog first: that is
// the desktop the operator is sitting at in the common case, and it is
// the only way to get the file chooser they already know. Anything that
// makes it unavailable — no display, a dialog already open, or a browser
// on a different machine, where the window would appear somewhere they
// cannot see it — falls back to listing folders in the page.
// Save and Load ask the desktop of the yoto machine for a file, starting
// from what is typed in the box. Without a desktop (or from another
// machine) the typed path is used as it is. Returns the path, or null
// when there is nothing to do.
async function pickFile(inputId, mode, title) {
  const typed = el(inputId).value.trim();
  let body;
  try {
    body = await jsonFetch("/api/files/dialog", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: typed || null, mode, title }),
    });
  } catch (err) {
    if (typed) return typed;
    showError(`${err.message} Type the file path in the box.`);
    return null;
  }
  if (body.cancelled) return null;
  el(inputId).value = body.path;
  return body.path;
}

async function chooseFolder() {
  const current = el("output-dir").value.trim() || null;
  try {
    const body = await jsonFetch("/api/folders/dialog", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: current }),
    });
    if (body.cancelled) return;
    el("output-dir").value = body.path;
    el("folder-picker").hidden = true;
    showError("");
  } catch (err) {
    browseTo(current);
  }
}

el("browse-btn").addEventListener("click", () =>
  chooseFolder().catch((e) => showError(e.message))
);
el("folder-up").addEventListener("click", () =>
  browseTo(el("folder-up").dataset.parent || null)
);
el("folder-use").addEventListener("click", () => {
  if (folderPath) el("output-dir").value = folderPath;
  el("folder-picker").hidden = true;
});
el("folder-cancel").addEventListener("click", () => {
  el("folder-picker").hidden = true;
});


// -- the zone alert ----------------------------------------------------
// The server owns the zone and the settings; this panel shows them and
// sends changes.  Clicks are mapped to FULL-resolution pixels (the
// detector's), whatever scale the stream is shown at.
const ALERT_FIELDS = {
  "alert-channel": ["channel", "text"],
  "alert-dwell": ["dwell_s", "number"],
  "alert-rearm": ["rearm", "text"],
  "alert-rearm-empty": ["rearm_empty_s", "number"],
  "alert-ids": ["ids", "text"],
  "alert-fill-min-conf": ["fill_min_conf", "number"],
  "alert-rearm-box-conf": ["rearm_box_conf", "number"],
};
let alertImageSize = null;
// null when not drawing, else {target, shape, points} in full-resolution
// pixels; target is "alert" (adds an alert zone) or "area" (the tracking
// area).
let alertDrawing = null;
// The alert zones the server has, so a new one is added to them.
let alertZones = [];
const DRAW_LABEL = { alert: "Add zone", area: "Draw area" };

function alertJson(url, method, body) {
  return jsonFetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

function applyAlert(body) {
  alertImageSize = body.image_size || null;
  const s = body.settings;
  const focused = document.activeElement;
  if (el("alert-enabled") !== focused) el("alert-enabled").checked = !!s.enabled;
  for (const [id, [key]] of Object.entries(ALERT_FIELDS)) {
    // The field under the cursor is left alone: a poll must not retype
    // an edit in progress.
    if (el(id) !== focused) el(id).value = s[key] === null ? "" : String(s[key]);
  }
  alertZones = body.zones || [];
  renderZoneList();
  const area = body.track_zone;
  el("area-state").textContent = area ? area.shape : "whole frame";
  const badge = el("alert-state");
  badge.textContent = body.state + (body.replay ? " (replay)" : "");
  badge.className = body.state === "fired" ? "badge fired" : "badge";
  const sl = body.slack;
  el("alert-slack").textContent =
    `Slack: ${sl.state}` +
    (sl.problem ? ` — ${sl.problem}` : "") +
    ` — sent ${sl.sent}, failed ${sl.failed}, pending ${sl.pending}` +
    (sl.last_error ? ` — last error: ${sl.last_error}` : "");
  const list = el("alert-events");
  list.innerHTML = "";
  for (const t of body.timers) {
    const li = document.createElement("li");
    li.textContent = `tag ${t.tag}: ${t.seconds.toFixed(1)} s in zone`;
    list.appendChild(li);
  }
  for (const ev of body.events.slice(-20).reverse()) {
    const li = document.createElement("li");
    if (ev.event === "fire") {
      li.textContent =
        `${ev.utc} — tag ${ev.tag}, ${ev.seconds} s in zone ` +
        `(${ev.source}), frame ${ev.frame} — Slack: ${ev.slack}`;
    } else if (ev.event === "rearm") {
      li.textContent = `${ev.utc} — re-armed` +
        (ev.frame === null || ev.frame === undefined ? "" : `, frame ${ev.frame}`);
    } else {
      li.textContent = `${ev.utc} — ${ev.message || ev.event}`;
    }
    list.appendChild(li);
  }
}

// One row per alert zone, with a × that deletes only that zone.  The
// mouse on a row draws that zone thicker on the view.
function renderZoneList() {
  const list = el("alert-zones");
  list.innerHTML = "";
  alertZones.forEach((z, i) => {
    const li = document.createElement("li");
    li.dataset.index = String(i);
    li.appendChild(document.createTextNode(`Zone ${i + 1} — ${z.shape} `));
    const del = document.createElement("button");
    del.type = "button";
    del.className = "zone-del";
    del.dataset.index = String(i);
    del.title = `Delete zone ${i + 1}`;
    del.textContent = "×";
    del.addEventListener("click", () =>
      alertAct(alertJson(`/api/alert/zones/${i}`, "DELETE"))
    );
    li.addEventListener("mouseenter", () => highlightZone(i));
    li.addEventListener("mouseleave", () => highlightZone(null));
    li.appendChild(del);
    list.appendChild(li);
  });
}

function highlightZone(index) {
  return alertJson("/api/view", "PUT", { highlight_zone: index }).catch(() => {});
}

async function refreshAlert() {
  applyAlert(await jsonFetch("/api/alert"));
}

function alertAct(promise) {
  return promise
    .then((body) => {
      showError("");
      applyAlert(body);
    })
    .catch((e) => showError(e.message));
}

el("alert-enabled").addEventListener("change", () =>
  alertAct(alertJson("/api/alert", "PUT", { enabled: el("alert-enabled").checked }))
);
for (const [id, [key, kind]] of Object.entries(ALERT_FIELDS)) {
  el(id).addEventListener("change", () => {
    const raw = el(id).value;
    if (kind === "number" && (raw.trim() === "" || Number.isNaN(Number(raw)))) {
      showError(`${key}: "${raw}" is not a number.`);
      refreshAlert().catch(() => {});
      return;
    }
    const value = kind === "number" ? Number(raw) : raw;
    alertAct(alertJson("/api/alert", "PUT", { [key]: value })).then(() =>
      refreshAlert().catch(() => {})
    );
  });
}

// Fewest points each shape needs; an ellipse is fitted through points
// clicked around its edge, so four fix an upright one exactly.
const SHAPE_MIN = { rect: 2, ellipse: 4, polygon: 3 };

function drawingHint(state) {
  if (!state) return "";
  const n = state.points.length;
  if (state.shape === "rect") return n ? "click the opposite corner" : "click a corner";
  const need = SHAPE_MIN[state.shape];
  const what = state.shape === "ellipse" ? "points around the edge" : "corners";
  return n >= need
    ? `${n} ${what} — click more or press Finish shape`
    : `click ${what} (${n} of at least ${need})`;
}

function setDrawing(state) {
  alertDrawing = state;
  el("video").classList.remove("drawing");
  if (state) el("video").classList.add("drawing");
  for (const t of ["alert", "area"]) {
    const mine = state && state.target === t;
    el(`${t}-draw-btn`).textContent = mine ? "Cancel drawing" : DRAW_LABEL[t];
    el(`${t}-drawing`).textContent = mine ? drawingHint(state) : "";
  }
  renderOverlay();
}

for (const target of ["alert", "area"]) {
  el(`${target}-draw-btn`).addEventListener("click", () => {
    if (alertDrawing) {
      const same = alertDrawing.target === target;
      setDrawing(null);
      if (same) return;
    }
    if (!alertImageSize) {
      showError("Start a session first to draw a zone");
      return;
    }
    showError("");
    setDrawing({ target, shape: el(`${target}-shape`).value, points: [], hover: null });
  });
}

function finishZone() {
  const zone = { shape: alertDrawing.shape, points: alertDrawing.points };
  const target = alertDrawing.target;
  setDrawing(null);
  if (target === "area") {
    return alertAct(alertJson("/api/area/zone", "PUT", { zone }));
  }
  return alertAct(
    alertJson("/api/alert/zones", "PUT", { zones: alertZones.concat([zone]) })
  );
}

// The picture inside the <img> box. Normally they coincide, but in
// fullscreen the stream is shown with object-fit: contain, so a picture
// of another shape than the screen has bars on two sides.
function pictureRect(img) {
  const boxW = img.clientWidth;
  const boxH = img.clientHeight;
  const ratio = alertImageSize[0] / alertImageSize[1];
  if (boxW / boxH > ratio) {
    const w = boxH * ratio;
    return { x: (boxW - w) / 2, y: 0, w, h: boxH };
  }
  const h = boxW / ratio;
  return { x: 0, y: (boxH - h) / 2, w: boxW, h };
}

// A mouse event as full-resolution image pixels, or null off the picture.
function imagePoint(e) {
  const img = el("video");
  if (!img.clientWidth || !img.clientHeight) return null;
  const pic = pictureRect(img);
  const fx = (e.offsetX - pic.x) / pic.w;
  const fy = (e.offsetY - pic.y) / pic.h;
  if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return null; // a click on a bar
  return [fx * alertImageSize[0], fy * alertImageSize[1]];
}

// Draws the clicks over the picture while a zone is being drawn: a dot
// per click, the outline so far, and a line to the cursor. The server
// draws the finished zone into the stream itself.
function renderOverlay() {
  const svg = el("zone-overlay");
  if (!alertDrawing || !alertImageSize) {
    svg.innerHTML = "";
    return;
  }
  const [w, h] = alertImageSize;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  const r = Math.max(w, h) / 160;
  const stroke = 'vector-effect="non-scaling-stroke" stroke-width="2"';
  const pts = alertDrawing.points.slice();
  const hover = alertDrawing.hover;
  let shapes = "";
  if (alertDrawing.shape === "rect" && pts.length === 1 && hover) {
    const [x0, y0] = pts[0];
    shapes =
      `<rect class="edge" ${stroke} x="${Math.min(x0, hover[0])}" ` +
      `y="${Math.min(y0, hover[1])}" width="${Math.abs(hover[0] - x0)}" ` +
      `height="${Math.abs(hover[1] - y0)}"/>`;
  } else if (pts.length) {
    // An ellipse is fitted through its points, so a line to the cursor
    // would only add a spike; the other shapes show where the next
    // corner would go.
    const line = hover && alertDrawing.shape !== "ellipse" ? pts.concat([hover]) : pts;
    // An ellipse's points are on its edge, not corners: join them in
    // angle order around their centre so the sketch reads as a loop.
    if (alertDrawing.shape === "ellipse" && line.length > 2) {
      const cx = line.reduce((a, p) => a + p[0], 0) / line.length;
      const cy = line.reduce((a, p) => a + p[1], 0) / line.length;
      line.sort(
        (a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx)
      );
    }
    const tag = alertDrawing.shape === "rect" ? "polyline" : "polygon";
    shapes =
      `<${tag} class="edge" ${stroke} points="` +
      line.map((p) => `${p[0]},${p[1]}`).join(" ") + '"/>';
  }
  const dots = pts
    .map((p) => `<circle class="pt" ${stroke} cx="${p[0]}" cy="${p[1]}" r="${r}"/>`)
    .join("");
  svg.innerHTML = shapes + dots;
}

el("video").addEventListener("click", (e) => {
  if (!alertDrawing || !alertImageSize) return;
  const point = imagePoint(e);
  if (!point) return;
  alertDrawing.points.push(point);
  if (alertDrawing.shape === "rect" && alertDrawing.points.length === 2) {
    finishZone();
    return;
  }
  el(`${alertDrawing.target}-drawing`).textContent = drawingHint(alertDrawing);
  renderOverlay();
});

el("video").addEventListener("mousemove", (e) => {
  if (!alertDrawing || !alertImageSize) return;
  alertDrawing.hover = imagePoint(e);
  renderOverlay();
});

el("video").addEventListener("mouseleave", () => {
  if (!alertDrawing) return;
  alertDrawing.hover = null;
  renderOverlay();
});

for (const target of ["alert", "area"]) {
  el(`${target}-close-btn`).addEventListener("click", () => {
    if (!alertDrawing || alertDrawing.shape === "rect") {
      showError(
        `Choose an ellipse or a polygon and press ${DRAW_LABEL[target]} first.`
      );
      return;
    }
    const need = SHAPE_MIN[alertDrawing.shape];
    if (alertDrawing.points.length < need) {
      const article = alertDrawing.shape === "ellipse" ? "An" : "A";
      showError(`${article} ${alertDrawing.shape} needs at least ${need} points.`);
      return;
    }
    finishZone();
  });
}

el("alert-clear-btn").addEventListener("click", () => {
  setDrawing(null);
  return alertAct(alertJson("/api/alert/zones", "PUT", { zones: [] }));
});
el("area-clear-btn").addEventListener("click", () => {
  setDrawing(null);
  return alertAct(alertJson("/api/area/zone", "PUT", { zone: null }));
});
el("alert-rearm-btn").addEventListener("click", () =>
  alertAct(alertJson("/api/alert/rearm", "POST"))
);
for (const [id, verb] of [["alert-save-btn", "save"], ["alert-load-btn", "load"]]) {
  el(id).addEventListener("click", async () => {
    const path = await pickFile(
      "alert-file",
      verb === "save" ? "save" : "open",
      verb === "save" ? "Save the zone" : "Load a zone"
    );
    if (!path) return;
    return alertAct(alertJson(`/api/alert/${verb}`, "POST", { path }));
  });
}
for (const [id, verb] of [["area-save-btn", "save"], ["area-load-btn", "load"]]) {
  el(id).addEventListener("click", async () => {
    const path = await pickFile(
      "area-file",
      verb === "save" ? "save" : "open",
      verb === "save" ? "Save the tracking area" : "Load a tracking area"
    );
    if (!path) return;
    return alertAct(alertJson(`/api/area/${verb}`, "POST", { path }));
  });
}

refreshAlert().catch(() => {});
