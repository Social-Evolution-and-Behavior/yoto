// Runs static/hub.js against a tiny DOM shim, clicks one control and
// prints the requests it made (JSON), like dom_probe.js for the camera page.
"use strict";
const fs = require("fs");
const path = require("path");

const STATIC = process.argv[2];
const CLICK = process.argv[3];
const RECORDING = process.argv[4] === "recording";
const html = fs.readFileSync(path.join(STATIC, "hub.html"), "utf8");
const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map((m) => m[1]));
const missing = [];
const fetches = [];
const created = [];

function makeEl(id) {
  const listeners = {};
  const el = {
    id, dataset: {}, style: {}, children: [], textContent: "", innerHTML: "",
    value: id === "fname" ? "colonyA" : id === "params-all-file" ? "/p.json" : id === "codec" ? "hq-fast" : "",
    checked: true, disabled: false,
    classList: { toggle() {}, add() {}, remove() {} },
    addEventListener(t, fn) { (listeners[t] ||= []).push(fn); },
    _listeners: listeners,
    appendChild(c) { el.children.push(c); },
    remove() {},
    querySelector: () => makeEl("q"),
    dispatch(t) { return Promise.all((listeners[t] || []).map((fn) => fn({ target: el }))); },
  };
  return el;
}
const cache = new Map();
global.document = {
  getElementById(id) {
    if (!ids.has(id)) { missing.push(id); return null; }
    if (!cache.has(id)) cache.set(id, makeEl(id));
    return cache.get(id);
  },
  createElement(tag) { const e = makeEl("created"); created.push({ tag, el: e }); return e; },
};
global.location = { protocol: "http:", hostname: "rig" };
global.window = { confirm: () => true };
global.setInterval = () => 0;
const cams = [
  { serial: "A", connected: true, port: 8100, state: "running",
    status: { running: true, tag_count: 3, still_recording: RECORDING ? "r" : null },
    alert: { state: "armed", zones: [{}], timers: [] } },
  { serial: "B", connected: false, port: null, state: "stopped", status: null, alert: null },
];
global.fetch = async (url, opts) => {
  fetches.push({ url, method: (opts && opts.method) || "GET",
                 body: opts && opts.body ? JSON.parse(opts.body) : null });
  const body = url.startsWith("/api/cameras") && !url.includes("connect")
    ? { cameras: cams }
    : url.startsWith("/api/monitor")
    ? { gpu: null, cpu: 5, ram: { used: 1e9, total: 8e9 }, disk: { free: 1e12, total: 2e12 },
        cameras: [{ serial: "A", recording_fps: 10, tracking_fps: 10, dropped: 0,
                    gpu_mem_mb: 1500, keeps_up: true }] }
    : { results: {} };
  return { ok: true, status: 200, statusText: "OK", json: async () => body };
};

let loadError = null;
try {
  new Function(fs.readFileSync(path.join(STATIC, "hub.js"), "utf8"))();
} catch (e) { loadError = e.message; }

(async () => {
  await new Promise((r) => setTimeout(r, 50));
  fetches.length = 0;
  let clickError = null;
  try {
    if (CLICK.startsWith("connect:")) {
      const s = CLICK.split(":")[1];
      const b = created.find(({ el }) => el.textContent === "Connect" && el.dataset.serial === s);
      await b.el.dispatch("click");
    } else if (CLICK) {
      await document.getElementById(CLICK).dispatch("click");
    }
    await new Promise((r) => setTimeout(r, 50));
  } catch (e) { clickError = e.message; }
  process.stdout.write(JSON.stringify({
    loadError, clickError, missing, requests: fetches,
    error: cache.has("error") ? cache.get("error").textContent : null,
  }));
})();
