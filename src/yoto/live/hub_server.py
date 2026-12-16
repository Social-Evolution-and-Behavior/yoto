"""The hub page: every camera, Record all, one parameter file, monitor.

It holds no tracking state of its own.  Everything a camera does lives
in that camera's ``yoto live`` process; this app forwards to them through
:class:`yoto.live.hub.Hub` and gathers their answers for the page.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from yoto.live.hub import serial_of
from yoto.live.server import logo_path

logger = logging.getLogger(__name__)

_STATIC = Path(__file__).parent / "static"
#: A camera keeps up when it tracks at least this share of its frame rate.
KEEPS_UP_RATIO = 0.95
#: Seconds a tile waits for the next frame before giving up; the page
#: then reconnects it.
TILE_READ_S = 20.0


class _ForceBody(BaseModel):
    force: bool = False


class _RecordAllBody(BaseModel):
    #: Each camera's recording is ``<filename>_<YYYYmmdd_HHMMSS>_<serial>``,
    #: so cameras and runs never overwrite each other.
    filename: str = "experiment"
    duration: str | None = None
    codec: str = "highres-hq-fast"
    #: "Track while recording": write tracking beside each video.
    save_tracking: bool = True


class _PathBody(BaseModel):
    path: str


def _page_html() -> str:
    """The hub page, asset URLs stamped like the camera page's."""
    html = (_STATIC / "hub.html").read_text()
    for asset in ("hub.js", "hub.css"):
        try:
            stamp = int((_STATIC / asset).stat().st_mtime)
        except OSError:
            continue
        html = html.replace(f"/static/{asset}", f"/static/{asset}?v={stamp}")
    return html


def build_hub_app(
    hub: Any,
    *,
    discover: Callable[[], list[Any]],
    disk_path: str | None = None,
) -> FastAPI:
    app = FastAPI()

    @app.get("/logo.png")
    def logo() -> FileResponse:
        return FileResponse(logo_path(), media_type="image/png")

    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")
    cache: dict[str, Any] = {"sources": None}
    cpu = _CpuMeter()

    @app.middleware("http")
    async def _no_store(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path.startswith("/static/") or request.url.path == "/":
            response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response

    def _sources() -> dict[str, str]:
        if cache["sources"] is None:
            # Keyed by serial (the label "host / SERIAL" has a slash, which
            # no URL path segment can carry).
            cache["sources"] = {
                serial_of(s.spec): s.spec
                for s in discover()
                if s.kind == "motif" and s.reachable and not s.spec.endswith("/")
            }
        return cache["sources"]

    def _ask(serial: str, path: str) -> dict[str, Any] | None:
        try:
            return hub.call(serial, "GET", path)
        except (OSError, ValueError):
            return None

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(_page_html())

    @app.get("/api/cameras")
    def cameras(rescan: bool = False) -> JSONResponse:
        if rescan:
            cache["sources"] = None
        kids = hub.children()
        serials = list(_sources()) + [s for s in kids if s not in _sources()]
        out = []
        for serial in serials:
            child = kids.get(serial)
            connected = child is not None
            # One status call per camera: a hung one costs one timeout.
            status = _ask(serial, "/api/status") if connected else None
            if not connected or not hub.alive(serial):
                state = "stopped"
            else:
                state = "running" if status is not None else "starting"
            out.append(
                {
                    "serial": serial,
                    "connected": connected,
                    "port": child.port if connected else None,
                    "state": state,
                    "status": status,
                    "alert": (
                        _ask(serial, "/api/alert") if status is not None else None
                    ),
                }
            )
        return JSONResponse({"cameras": out})

    @app.post("/api/cameras/{serial}/connect")
    def connect(serial: str) -> JSONResponse:
        source = _sources().get(serial)
        if source is None:
            raise HTTPException(404, f"no Motif camera {serial}")
        try:
            child = hub.connect(source)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse({"serial": serial, "port": child.port})

    @app.post("/api/cameras/{serial}/disconnect")
    def disconnect(serial: str, body: _ForceBody | None = None) -> JSONResponse:
        try:
            hub.disconnect(serial, force=bool(body and body.force))
        except ValueError as exc:
            msg = str(exc)
            code = 409 if "recording" in msg else 404 if "not connected" in msg else 400
            raise HTTPException(code, str(exc)) from exc
        return JSONResponse({"serial": serial})

    @app.post("/api/record/start")
    def record_start(body: _RecordAllBody) -> JSONResponse:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        results = {}
        for serial in sorted(hub.children()):
            req = {
                "name": f"{body.filename or 'experiment'}_{stamp}_{serial}",
                "codec": body.codec,
                "duration": body.duration or None,
                "save_tracking": body.save_tracking,
            }
            try:
                results[serial] = hub.call(serial, "POST", "/api/recording/start", req)
            except (OSError, ValueError) as exc:
                results[serial] = {"error": str(exc)}
        return JSONResponse({"results": results})

    @app.post("/api/record/stop")
    def record_stop() -> JSONResponse:
        return JSONResponse(
            {"results": hub.broadcast("POST", "/api/recording/stop", {})}
        )

    @app.post("/api/params/load_all")
    def params_load_all(body: _PathBody) -> JSONResponse:
        return JSONResponse(
            {"results": hub.broadcast("POST", "/api/params/load", {"path": body.path})}
        )

    @app.get("/api/monitor")
    def monitor() -> JSONResponse:
        rows = []
        gpu = _gpu()
        kids = hub.children()
        for serial in sorted(kids):
            st = _ask(serial, "/api/status") or {}
            pid = getattr(getattr(kids[serial], "proc", None), "pid", None)
            rec = float(st.get("capture_fps") or 0.0)
            trk = float(st.get("processed_fps") or 0.0)
            rows.append(
                {
                    "serial": serial,
                    "recording_fps": rec,
                    "tracking_fps": trk,
                    "dropped": st.get("dropped"),
                    "gpu_mem_mb": (gpu or {}).get("per_pid", {}).get(pid),
                    "keeps_up": bool(st)
                    and rec > 0
                    and trk >= KEEPS_UP_RATIO * rec
                    and not st.get("stalled"),
                }
            )
        disk = shutil.disk_usage(disk_path or os.path.expanduser("~"))
        return JSONResponse(
            {
                "gpu": gpu,
                "cpu": cpu.percent(),
                "ram": _ram(),
                "disk": {"free": disk.free, "total": disk.total},
                "cameras": rows,
            }
        )

    @app.get("/cam/{serial}/video.mjpg")
    async def tile_video(serial: str, request: Request) -> StreamingResponse:
        # Async, so a tile never holds one of the worker threads every
        # other route runs on; the upstream stream is closed as soon as
        # the browser lets go of the tile.
        child = hub.children().get(serial)
        if child is None:
            raise HTTPException(404, f"camera {serial} is not connected")
        client = httpx.AsyncClient(timeout=httpx.Timeout(TILE_READ_S, connect=3.0))
        try:
            upstream = await client.send(
                client.build_request("GET", child.url + "/video.mjpg"), stream=True
            )
        except httpx.HTTPError as exc:
            await client.aclose()
            raise HTTPException(502, f"camera {serial} did not answer") from exc

        async def relay() -> Any:
            try:
                async for chunk in upstream.aiter_raw():
                    if await request.is_disconnected():
                        break
                    yield chunk
            except httpx.HTTPError:
                return
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(
            relay(), media_type=upstream.headers.get("content-type")
        )

    return app


# -- machine figures ------------------------------------------------------


def _gpu() -> dict[str, Any] | None:
    """GPU use from ``nvidia-smi``, with memory per process; ``None`` if absent."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout
        util, used, total = (float(v) for v in out.splitlines()[0].split(","))
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    per_pid = {}
    for line in apps.splitlines():
        try:
            pid, mem = line.split(",")
            per_pid[int(pid)] = float(mem)
        except ValueError:
            continue
    return {
        "util": util,
        "mem_used_mb": used,
        "mem_total_mb": total,
        "per_pid": per_pid,
    }


def _ram() -> dict[str, int]:
    info = {}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                key, value = line.split(":", 1)
                info[key] = int(value.split()[0]) * 1024
    except (OSError, ValueError):
        return {"used": 0, "total": 0}
    total = info.get("MemTotal", 0)
    return {"used": total - info.get("MemAvailable", 0), "total": total}


class _CpuMeter:
    """CPU use since the previous reading, from ``/proc/stat``."""

    def __init__(self) -> None:
        self._last = self._read()

    @staticmethod
    def _read() -> tuple[int, int] | None:
        try:
            with open("/proc/stat") as fh:
                fields = [int(v) for v in fh.readline().split()[1:]]
        except (OSError, ValueError):
            return None
        idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
        return idle, sum(fields)

    def percent(self) -> float | None:
        now = self._read()
        last, self._last = self._last, now
        if now is None or last is None or now[1] == last[1]:
            return None
        busy = 1.0 - (now[0] - last[0]) / (now[1] - last[1])
        return round(100.0 * busy, 1)
