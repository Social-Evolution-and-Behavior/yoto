// yoto live hub: one yoto live process per camera.  This page only asks
// the hub, which forwards to each camera's own process.
"use strict";

const el = (id) => document.getElementById(id);
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);

function showError(msg) {
  el("error").textContent = msg || "";
}

async function api(url, method = "GET", body) {
  const r = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const err = new Error(data.detail || `${r.status} ${r.statusText}`);
    err.status = r.status;
    throw err;
  }
  return data;
}

// A camera's own page: its process listens on the same host as the hub.
const camUrl = (port) => `${location.protocol}//${location.hostname}:${port}/`;

let cameras = [];
const recording = () =>
  cameras.some((c) => c.status && c.status.still_recording);

function renderList() {
  const list = el("camlist");
  list.innerHTML = "";
  for (const c of cameras) {
    const row = document.createElement("div");
    row.className = "row";
    const info = !c.connected
      ? ""
      : c.state !== "running"
      ? c.state
      : c.status && c.status.still_recording
      ? "recording"
      : "ready";
    row.innerHTML =
      (c.connected
        ? `<a href="${esc(camUrl(c.port))}" target="_blank">${esc(c.serial)}</a>`
        : `<a>${esc(c.serial)}</a>`) + `<span class="info">${esc(info)}</span>`;
    const on = document.createElement("button");
    on.type = "button";
    on.textContent = "Connect";
    on.disabled = c.connected;
    on.dataset.serial = c.serial;
    on.addEventListener("click", () => connect(c.serial));
    const off = document.createElement("button");
    off.type = "button";
    off.textContent = "Disconnect";
    off.disabled = !c.connected;
    off.dataset.serial = c.serial;
    off.addEventListener("click", () => disconnect(c.serial));
    row.appendChild(on);
    row.appendChild(off);
    list.appendChild(row);
  }
  const n = cameras.filter((c) => c.connected).length;
  el("count").textContent = `${n} of ${cameras.length} cameras connected`;
  const rec = recording();
  el("rec").textContent = rec ? "■ Stop" : "● Record";
  el("rec").classList.toggle("on", rec);
  el("state").textContent = rec ? "recording" : "idle";
  el("state").classList.toggle("rec", rec);
}

// Tiles are kept by serial so a poll does not restart their video.
const tiles = new Map();

function renderTiles() {
  const box = el("tiles");
  const live = new Set(cameras.filter((c) => c.connected).map((c) => c.serial));
  for (const [serial, t] of tiles) {
    if (!live.has(serial)) {
      t.remove();
      tiles.delete(serial);
    }
  }
  for (const c of cameras.filter((c) => c.connected)) {
    let t = tiles.get(c.serial);
    if (!t) {
      t = document.createElement("div");
      t.className = "tile";
      t.innerHTML =
        `<div class="cam"><img alt="camera ${esc(c.serial)}" ` +
        `src="/cam/${encodeURIComponent(c.serial)}/video.mjpg"></div>` +
        `<p><a href="${esc(camUrl(c.port))}" target="_blank">Camera ${esc(c.serial)}</a></p>` +
        `<p class="small tile-status"></p><p class="small tile-track"></p>` +
        `<p class="path tile-path"></p>`;
      // A stream that ends (idle camera, restarted process) is
      // reopened a moment later instead of leaving a frozen tile.
      const img = t.querySelector("img");
      img.addEventListener("error", () =>
        setTimeout(() => {
          img.src = `/cam/${encodeURIComponent(c.serial)}/video.mjpg?t=${Date.now()}`;
        }, 2000)
      );
      box.appendChild(t);
      tiles.set(c.serial, t);
    }
    const st = c.status || {};
    const al = c.alert || {};
    t.querySelector(".tile-status").textContent =
      `Status: ${c.state !== "running" ? c.state : st.still_recording ? "recording" : st.running ? "tracking" : "ready"}`;
    const zones = (al.zones || []).length;
    const timers = al.timers || [];
    const zone = !zones
      ? "no zone"
      : al.state === "fired"
      ? "FIRED"
      : timers.length
      ? `tag ${timers[0].tag} in zone ${timers[0].seconds.toFixed(0)} s`
      : al.state || "—";
    t.querySelector(".tile-track").innerHTML =
      `Tracking: ${st.running ? esc(st.tag_count) + " tags" : "—"} · Zone: ` +
      (al.state === "fired" || timers.length
        ? `<span class="alert">${esc(zone)}</span>`
        : esc(zone));
    t.querySelector(".tile-path").textContent = st.output_pkl || "";
  }
}

function meter(k, v, pct) {
  const bar = pct == null ? "" : `<div class="bar"><i style="width:${Math.min(100, pct)}%"></i></div>`;
  return `<div class="m"><div class="k">${k}</div><div class="v">${v}</div>${bar}</div>`;
}

const gb = (b) => (b / 1e9).toFixed(1);

function renderMonitor(m) {
  const g = m.gpu;
  const rows = m.cameras
    .map(
      (c) =>
        `<tr><td>${esc(c.serial)}</td><td>${c.recording_fps.toFixed(1)}</td>` +
        `<td class="${c.keeps_up ? "ok" : "lag"}">${c.tracking_fps.toFixed(1)}</td>` +
        `<td>${c.dropped == null ? "—" : esc(c.dropped)}</td>` +
        `<td>${c.gpu_mem_mb == null ? "—" : (c.gpu_mem_mb / 1024).toFixed(1) + " GB"}</td>` +
        `<td class="${c.keeps_up ? "ok" : "lag"}">${c.keeps_up ? "ok" : "behind"}</td></tr>`
    )
    .join("");
  el("mon").innerHTML =
    (g
      ? meter("GPU", `${g.util.toFixed(0)} %`, g.util) +
        meter(
          "GPU memory",
          `${(g.mem_used_mb / 1024).toFixed(1)} / ${(g.mem_total_mb / 1024).toFixed(0)} GB`,
          (100 * g.mem_used_mb) / g.mem_total_mb
        )
      : meter("GPU", "—") + meter("GPU memory", "—")) +
    meter("CPU", m.cpu == null ? "—" : `${m.cpu.toFixed(0)} %`, m.cpu) +
    meter("RAM", `${gb(m.ram.used)} / ${gb(m.ram.total)} GB`, m.ram.total ? (100 * m.ram.used) / m.ram.total : null) +
    meter("Disk free", `${gb(m.disk.free)} GB`, m.disk.total ? (100 * m.disk.free) / m.disk.total : null) +
    `<div class="m camfps"><table><tr><th>Camera</th><th>Recording fps</th>` +
    `<th>Tracking fps</th><th>Dropped</th><th>GPU memory</th><th>Keeps up</th></tr>${rows}</table></div>`;
}

async function refresh(rescan = false) {
  try {
    const body = await api(`/api/cameras${rescan ? "?rescan=true" : ""}`);
    cameras = body.cameras;
    renderList();
    renderTiles();
    renderMonitor(await api("/api/monitor"));
  } catch (e) {
    showError(e.message);
  }
}

async function act(promise) {
  try {
    const body = await promise;
    showError("");
    const bad = Object.entries((body && body.results) || {}).filter(([, r]) => r.error);
    if (bad.length) showError(bad.map(([s, r]) => `${s}: ${r.error}`).join(" — "));
  } catch (e) {
    showError(e.message);
  }
  await refresh();
}

function connect(serial) {
  return act(api(`/api/cameras/${encodeURIComponent(serial)}/connect`, "POST"));
}

async function disconnect(serial) {
  const url = `/api/cameras/${encodeURIComponent(serial)}/disconnect`;
  try {
    await api(url, "POST", {});
  } catch (e) {
    if (e.status !== 409) return act(Promise.reject(e));
    if (!window.confirm(`Camera ${serial} is recording. Stop its recording and disconnect?`)) {
      return;
    }
    return act(api(url, "POST", { force: true }));
  }
  return act(Promise.resolve());
}

el("rec").addEventListener("click", () => {
  if (recording()) return act(api("/api/record/stop", "POST"));
  return act(
    api("/api/record/start", "POST", {
      filename: el("fname").value.trim() || "experiment",
      duration: el("duration").value.trim() || null,
      codec: el("codec").value,
      save_tracking: el("track-toggle").checked,
    })
  );
});

el("params-all-btn").addEventListener("click", () => {
  const path = el("params-all-file").value.trim();
  if (!path) return showError("Type the parameter file's path on the yoto machine first.");
  return act(api("/api/params/load_all", "POST", { path }));
});

el("rescan-btn").addEventListener("click", () => refresh(true));

refresh();
setInterval(refresh, 1000);
