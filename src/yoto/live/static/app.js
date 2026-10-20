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

async function refreshStatus() {
  try {
    const st = await jsonFetch("/api/status");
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

function paramRow(name, def) {
  const row = document.createElement("label");
  row.className = "param-row";
  const input = document.createElement("input");
  if (def.kind === "bool") {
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

loadPresets().catch((e) => showError(e.message));
loadSources(false).catch((e) => showError(e.message));
refreshStatus();
loadParams().catch((e) => showError(e.message));
setInterval(() => {
  refreshStatus();
  loadParams().catch((e) => showError(e.message));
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
