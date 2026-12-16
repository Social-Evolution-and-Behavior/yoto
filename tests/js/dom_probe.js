// Minimal DOM shim: enough to execute app.js and click a control.
const fs = require("fs");
const path = require("path");
const STATIC = process.argv[2];
const CLICK = process.argv[3];
// "fail" makes the native folder dialog unavailable, the way a
// headless server or a remote browser does, so the page's fallback
// to its own folder listing is exercised.
const DIALOG = process.argv[4] || "ok";
// "recording" reports a rolling recording with a known elapsed time,
// so the page's clock can be checked rather than assumed.
const STATUS = process.argv[5] || "idle";
// "zone" makes the probe click the video twice after the control, at
// offsets that must map to full-resolution pixels (client 400x200 shown,
// 1600x800 real).  "zonefs" is the same picture letterboxed in a 400x400
// fullscreen box (object-fit: contain): 100 px bars above and below.
// "family" picks tag25h9 in the tag-family menu instead of clicking.
// "ellipse" clicks the video four times after the control (Draw zone),
// records the overlay, then presses Finish shape.
const SCRIPT = process.argv[6] || "";

const html = fs.readFileSync(path.join(STATIC, "index.html"), "utf8");
const htmlIds = new Set([...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]));

const missing = [];
const created = [];
// Every created element with its tag, so a menu can be found and used.
const createdEls = [];
const fetches = [];
// Which element the page put fullscreen, so the button can be checked
// rather than assumed.
let fullscreenEl = null;

function makeEl(id) {
  const listeners = {};
  const el = {
    id,
    _listeners: listeners,
    style: {},
    dataset: {},
    classList: { add() {}, remove() {}, contains: () => false },
    children: [],
    value: (id === "alert-file" || id === "params-file") && SCRIPT !== "nopath"
      ? "/tmp/zone.json"
      : id.endsWith("-shape") ? (SCRIPT === "ellipse" ? "ellipse" : "rect") : "",
    clientWidth: id === "video" ? 400 : 0,
    clientHeight: id === "video" ? (SCRIPT === "zonefs" ? 400 : 200) : 0,
    checked: true,
    hidden: true,
    disabled: false,
    textContent: "",
    innerHTML: "",
    title: "",
    validity: { valid: true, badInput: false, rangeOverflow: false, rangeUnderflow: false },
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    requestFullscreen() { fullscreenEl = el.id; return Promise.resolve(); },
    removeAttribute() {},
    setAttribute() {},
    append() {}, appendChild(c) { el.children.push(c); },
    dispatch(type, ev = {}) {
      const fns = listeners[type] || [];
      if (!fns.length) throw new Error(`no ${type} listener on #${id}`);
      return Promise.all(fns.map((fn) => fn({ target: el, ...ev })));
    },
  };
  return el;
}

const cache = new Map();
global.document = {
  activeElement: null,
  getElementById(id) {
    if (!htmlIds.has(id)) { missing.push(id); return null; }
    if (!cache.has(id)) cache.set(id, makeEl(id));
    return cache.get(id);
  },
  createElement: (tag) => {
    created.push(tag);
    const el = makeEl("created");
    // A <select>'s children is an HTMLCollection in a browser: indexable,
    // iterable, but with no .some/.map. Mirror that so array calls on it
    // fail here and not only in the browser.
    if (tag === "select") {
      const kids = [];
      el.appendChild = (c) => { kids.push(c); };
      Object.defineProperty(el, "children", {
        get: () => {
          const coll = { length: kids.length, [Symbol.iterator]: () => kids[Symbol.iterator]() };
          kids.forEach((k, i) => { coll[i] = k; });
          return coll;
        },
      });
    }
    createdEls.push({ tag, el });
    return el;
  },
  // Without this the row builder threw on its first row and every
  // "the script is clean" result below it was worthless.
  createTextNode: (text) => ({ nodeType: 3, textContent: text }),
};
global.window = { open() {}, confirm: () => true };
document.exitFullscreen = () => { fullscreenEl = null; return Promise.resolve(); };
Object.defineProperty(document, "fullscreenElement", {
  get: () => (fullscreenEl ? cache.get(fullscreenEl) : null),
});
global.fetch = async (url, opts) => {
  fetches.push({
    url,
    method: (opts && opts.method) || "GET",
    body: opts && opts.body ? JSON.parse(opts.body) : null,
  });
  if (url.startsWith("/api/alert")) {
    return { ok: true, status: 200, statusText: "OK", json: async () => ({
      settings: { enabled: false, dwell_s: 2, rearm: "manual", rearm_empty_s: 30,
                  fill_min_conf: 0.5, rearm_box_conf: 0.3, ids: "12, 67", channel: "#x" },
      zone: { shape: "rect", points: [[10, 10], [20, 20]] },
      zones: [{ shape: "rect", points: [[10, 10], [20, 20]] }],
      track_zone: null, image_size: [1600, 800], state: "off", timers: [],
      slack: { state: "ok", problem: null, sent: 0, failed: 0, last_error: null, pending: 0 },
      events: [{ utc: "2026-12-07T10:00:00Z", frame: 5, event: "fire", tag: "12",
                 seconds: 2.0, source: "decoded", slack: "sent" }],
      replay: false,
    }) };
  }
  if (url.startsWith("/api/params/presets")) {
    return { ok: true, status: 200, statusText: "OK",
             json: async () => ({ presets: ["default", "ir"] }) };
  }
  if (url.startsWith("/api/files/dialog")) {
    if (DIALOG === "fail") {
      return { ok: false, status: 409, statusText: "Conflict",
               json: async () => ({ detail: "No desktop here." }) };
    }
    return { ok: true, status: 200, statusText: "OK",
             json: async () => ({ path: "/chosen/file.json", cancelled: false }) };
  }
  if (url.startsWith("/api/folders/dialog")) {
    if (DIALOG === "fail") {
      return {
        ok: false,
        status: 409,
        statusText: "Conflict",
        json: async () => ({ detail: "no desktop here" }),
      };
    }
    return {
      ok: true,
      status: 200,
      statusText: "OK",
      json: async () => ({ path: "/chosen/by/dialog", cancelled: false }),
    };
  }
  const body =
    url.startsWith("/api/folders")
      ? { path: "/home/yohann", parent: "/home", dirs: ["yoto"], writable: true }
      : url.startsWith("/api/params")
      ? {
          locked: false,
          changed_midrun: false,
          groups: ["Finding tags (YOLO)", "Image enhancement", "Reading tags (AprilTag)", "Position estimate", "Needs a restart"],
          params: {
            conf: { value: 0.25, tier: 1, range: [0, 1], kind: "float", odd: false, editable: true, group: "Finding tags (YOLO)", label: "conf" },
            adapt_block: { value: 11, tier: 1, range: [3, 255], kind: "int", odd: true, editable: true, group: "Image enhancement", label: "adapt_block" },
            no_enhance: { value: false, tier: 1, range: [null, null], kind: "bool", odd: false, editable: true, group: "Image enhancement", label: "no_enhance" },
            silence_ids: { value: [12, 45], tier: 1, range: [null, null], kind: "list", odd: false, editable: true, group: "Finding tags (YOLO)", label: "silence_ids" },
            decimate: { value: 1.5, tier: 2, range: [1, 8], kind: "float", odd: false, editable: true, group: "Reading tags (AprilTag)", label: "decimate" },
            track_fill: { value: true, tier: 1, range: [null, null], kind: "bool", odd: false, editable: true, group: "Position estimate", label: "fill gaps from YOLO boxes" },
            tag_family: { value: "tag36ARTag", tier: 2, range: [null, null], kind: "str", odd: false, editable: true, group: "Reading tags (AprilTag)", label: "tag_family", choices: ["tag36ARTag", "tag25h9"] },
            yolo_weights: { value: "/w/best.pt", tier: 3, range: [null, null], kind: "str", odd: false, editable: false, group: "Needs a restart", label: "yolo_weights" },
            nb_tags: { value: 40, tier: 1, range: [1, 10000], kind: "int", odd: false, editable: true, group: "Position estimate", label: "number of tags (optional)", optional: true },
            mystery: { value: 1, tier: 9, range: [null, null], kind: "int", odd: false, editable: true, group: "Nowhere the server declared", label: "mystery" },
          },
          rebuild: { rebuilding: false, errors: 0, last_error: null },
        }
      : url.startsWith("/api/status")
      ? { hub_child: STATUS === "hub", camera: STATUS === "hub" ? "CAM7" : null,
          running: false, capture_fps: 0, processed_fps: 0, processed: 0, dropped: 0, failed: 0,
          read_errors: 0, sink_errors: 0, tag_count: 0, stalled: false, output_pkl: null,
          still_recording: STATUS === "recording" ? "/rec/000000.mp4" : null,
          recording_codec: STATUS === "recording" ? "highres-hq-fast" : null,
          recording_elapsed: STATUS === "recording" ? 3661 : null,
          recording_without_tracking: false,
          detector_rebuilding: false, last_error: null,
          classifier: STATUS === "tags"
            ? { n: 2000, same: 0.998, other: 0.0013, cutoff: 0.509, family: "tag36h11",
                family_ok: true, device: "GPU" }
            : null,
          tags: STATUS === "tags"
            ? { seen: 26, nb_tags: 40, missing: [12, 30],
                admitted: [{ tag_id: 126, reads: 52 }] }
            : null }
      : { sources: [] };
  return { ok: true, status: 200, statusText: "OK", json: async () => body };
};
global.setInterval = () => 0;

let loadError = null;
try {
  new Function(fs.readFileSync(path.join(STATIC, "app.js"), "utf8"))();
} catch (err) {
  loadError = err;
}

(async () => {
  const result = {
    loadError: loadError ? `${loadError.name}: ${loadError.message}` : null,
    missingIds: missing,
    control: CLICK,
    found: false,
    listeners: 0,
    clickError: null,
    requests: [],
    created: created.length,
    createdTags: created,
    errorLine: null,
    outputDir: null,
    presetButtons: 0,
    paramHeadings: [],
    paramTitles: [],
    fullscreenId: null,
    stillRecording: null,
    videoIdleHidden: null,
  };
  await new Promise((r) => setTimeout(r, 50));
  result.created = created.length;
  result.createdTags = created;
  const line = document.getElementById("error");
  result.errorLine = line ? line.textContent : null;
  const out = document.getElementById("output-dir");
  result.outputDir = out ? out.value : null;
  const rec = document.getElementById("still-recording");
  result.stillRecording = rec ? rec.textContent : null;
  const presets = document.getElementById("preset-buttons");
  result.presetButtons = presets ? presets.children.length : 0;
  const panel = document.getElementById("params-panel");
  result.paramHeadings = panel
    ? panel.children.filter((c) => c.textContent).map((c) => c.textContent)
    : [];
  result.paramTitles = panel ? panel.children.map((c) => c.title) : [];
  const idle = document.getElementById("video-idle");
  result.videoIdleHidden = idle ? idle.hidden : null;
  const clfLine = document.getElementById("clf-line");
  result.clfLine = clfLine ? clfLine.textContent : null;
  result.clfHidden = clfLine ? clfLine.hidden : null;
  const seen = document.getElementById("tags-seen");
  result.tagsSeen = seen ? seen.textContent : null;
  const missingEl = document.getElementById("tags-missing");
  result.tagsMissing = missingEl ? missingEl.textContent : null;
  const camPanel = document.getElementById("camera-panel");
  result.cameraPanelHidden = camPanel ? camPanel.hidden : null;
  result.title = document.title || "";
  if (SCRIPT === "zonedel" || SCRIPT === "zonehover") {
    const del = createdEls.find(
      ({ tag, el }) => tag === "button" && el.dataset.index === "0"
    );
    const row = createdEls.find(
      ({ tag, el }) => tag === "li" && el.dataset.index === "0"
    );
    result.delFound = !!del;
    fetches.length = 0;
    if (SCRIPT === "zonedel" && del) await del.el.dispatch("click");
    if (SCRIPT === "zonehover" && row) {
      await row.el.dispatch("mouseenter");
      await row.el.dispatch("mouseleave");
    }
    await new Promise((r) => setTimeout(r, 50));
    result.requests = fetches;
    process.stdout.write(JSON.stringify(result));
    return;
  }
  if (SCRIPT === "clearnb") {
    const nb = createdEls.find(({ el }) => el.dataset.param === "nb_tags");
    result.nbFound = !!nb;
    fetches.length = 0;
    if (nb) {
      nb.el.value = "";
      await nb.el.dispatch("change");
      await new Promise((r) => setTimeout(r, 50));
    }
    result.requests = fetches;
    result.errorLine = document.getElementById("error").textContent;
    process.stdout.write(JSON.stringify(result));
    return;
  }
  if (SCRIPT === "admitted") {
    const remove = createdEls.find(
      ({ tag, el }) => tag === "button" && el.dataset.tag === "126"
    );
    result.removeFound = !!remove;
    fetches.length = 0;
    if (remove) {
      await remove.el.dispatch("click");
      await new Promise((r) => setTimeout(r, 50));
    }
    result.requests = fetches;
    process.stdout.write(JSON.stringify(result));
    return;
  }
  if (SCRIPT === "family") {
    const menu = createdEls.find(
      ({ tag, el }) =>
        tag === "select" && Array.from(el.children).some((o) => o.value === "tag25h9")
    );
    result.menuValue = menu ? menu.el.value : null;
    result.menuOptions = menu ? Array.from(menu.el.children).map((o) => o.value) : [];
    fetches.length = 0;
    if (menu) {
      menu.el.value = "tag25h9";
      await menu.el.dispatch("change");
      await new Promise((r) => setTimeout(r, 50));
    }
    result.requests = fetches;
    process.stdout.write(JSON.stringify(result));
    return;
  }
  const btn = document.getElementById(CLICK);
  result.found = !!btn;
  if (btn) {
    result.listeners = (btn._listeners.click || []).length;
    fetches.length = 0;
    try {
      await btn.dispatch("click");
      await new Promise((r) => setTimeout(r, 50));
    } catch (err) {
      result.clickError = err.message;
    }
    if (SCRIPT === "ellipse") {
      const video = document.getElementById("video");
      for (const [x, y] of [[100, 20], [180, 100], [100, 180], [20, 100]]) {
        await video.dispatch("click", { offsetX: x, offsetY: y / 2 });
      }
      result.overlay = document.getElementById("zone-overlay").innerHTML;
      result.hint = document.getElementById("alert-drawing").textContent;
      const prefix = CLICK.split("-")[0];
      await document.getElementById(`${prefix}-close-btn`).dispatch("click");
      await new Promise((r) => setTimeout(r, 50));
    }
    if (SCRIPT === "zone" || SCRIPT === "zonefs") {
      const video = document.getElementById("video");
      const dy = SCRIPT === "zonefs" ? 100 : 0;
      await video.dispatch("click", { offsetX: 50, offsetY: 25 + dy });
      await video.dispatch("click", { offsetX: 150, offsetY: 75 + dy });
      await new Promise((r) => setTimeout(r, 50));
    }
    result.requests = fetches;
    const out2 = document.getElementById("output-dir");
    result.outputDir = out2 ? out2.value : null;
    result.errorLine = document.getElementById("error").textContent;
    result.fullscreenId = fullscreenEl;
  }
  process.stdout.write(JSON.stringify(result));
})();
