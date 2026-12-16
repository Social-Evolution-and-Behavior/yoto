"""FastAPI server for the live GUI.

Mirrors ``yoto.tuning.yolo_dataset.server``: ``build_app`` plus
``run_server``, a ``static/`` directory, and the same flag names.  The
server is the long-lived host; sessions are workers the
:class:`~yoto.live.manager.SessionManager` starts and stops.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from yoto.exceptions import LiveSessionError, ParamsLockedError, ParamValidationError
from yoto.live.discovery import discover_sources
from yoto.live.duration import parse_hms
from yoto.live.manager import SessionManager, SessionSpec
from yoto.live.view import ViewSink

logger = logging.getLogger(__name__)

_STATIC = Path(__file__).parent / "static"


def logo_path() -> Path:
    """The YOTO logo: the wheel's copy, else docs/assets in a source checkout."""
    packaged = _STATIC / "yoto-logo.png"
    if packaged.is_file():
        return packaged
    return Path(__file__).resolve().parents[3] / "docs" / "assets" / "YOTO-LOGO.png"


#: Addresses that keep the view on this machine.
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_motif_error(exc: Exception) -> bool:
    """Whether *exc* originated from ``motifapi``, without importing it.

    ``motifapi`` is an optional dependency, so it cannot be imported at
    module scope just to spell an ``isinstance`` check; the exception's
    own module name is enough to tell an upstream Motif failure apart
    from a bug in our own code.
    """
    return type(exc).__module__.split(".")[0] == "motifapi"


class _StartBody(BaseModel):
    source: str
    #: "Start" opens the camera and runs detection so the overlay, the
    #: tag counts and the parameter panel are live; it writes nothing
    #: unless asked.  Saving belongs with a recording.
    save_tracking: bool = False
    output_dir: str | None = None


class _DialogBody(BaseModel):
    #: Where the dialog should open.  Blank starts wherever the server's
    #: own ``--output-dir`` points, and then the home folder.
    path: str | None = None


class _ViewBody(BaseModel):
    scale: int | None = Field(default=None, ge=1, le=16)
    quality: int | None = Field(default=None, ge=1, le=100)
    #: Overlay layers.  Display only: turning one off changes nothing
    #: about what is detected or written, only what the stream draws.
    show_yolo: bool | None = None
    show_quads: bool | None = None
    show_ids: bool | None = None
    #: The alert zone drawn thicker (page zone list); ``null`` for none.
    highlight_zone: int | None = None


class _TagBody(BaseModel):
    tag_id: int


class _ParamsBody(BaseModel):
    model_config = {"extra": "allow"}


class _AlertZoneBody(BaseModel):
    #: ``{"shape": "rect"|"ellipse"|"polygon", "points": [[x, y], ...]}``
    #: in full-resolution image pixels, or ``None`` to clear the zone.
    zone: dict[str, Any] | None = None


class _AlertZonesBody(BaseModel):
    #: Every alert zone, each like ``_AlertZoneBody.zone``; ``[]`` clears.
    zones: list[dict[str, Any]] | None = None


class _FileDialogBody(BaseModel):
    #: Where the dialog starts: a file to propose, or a folder.
    path: str | None = None
    mode: Literal["save", "open"] = "save"
    title: str = "yoto file"


class _AlertFileBody(BaseModel):
    #: A file on the yoto machine; shared by the zone and parameter files.
    path: str


class _UnlockBody(BaseModel):
    acknowledged: bool = False


class _PresetBody(BaseModel):
    #: A built-in preset name, or a path to a preset JSON file — the same
    #: values ``--apriltag-preset`` takes.
    name: str


class _RecordBody(BaseModel):
    codec: str = "highres-hq-fast"
    #: Passed to Motif as the recording's filename.  Only honoured when
    #: yoto starts the recording; an already-running one is named.
    name: str | None = None
    #: Whether the session started on this recording writes a pickle.
    #: "Start recording" is about the video; saving tracking alongside it
    #: is a separate choice.
    save_tracking: bool = True
    #: Where the tracking data goes.  Blank falls back to whatever
    #: ``--output-dir`` configured, and then to the recording's own
    #: directory.
    output_dir: str | None = None
    #: How long the recording should run, as ``hh:mm:ss``.  Enforced by
    #: Motif, not by yoto — a recording is stopped by the Stop control,
    #: or by the camera's own limit.
    duration: str | None = None


def _folder_listing(raw: str | None, default: str | None) -> dict[str, Any]:
    """Subfolders of *raw*, for the tracking-folder picker.

    A browser cannot hand back a real filesystem path — ``webkitdirectory``
    deliberately withholds it — and the path has to mean something to the
    *server*, which is what writes the pickle.  So the picker walks the
    server's own filesystem.

    Only directory names are returned: enough to choose a destination,
    without listing anybody's data files.
    """
    start = raw or default or str(Path.home())
    path = Path(start).expanduser()
    if not path.is_absolute():
        path = path.resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No such folder: {path}")
    if not path.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a folder: {path}")
    try:
        names = sorted(
            entry.name
            for entry in path.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=403, detail=f"Not allowed to read {path}"
        ) from exc
    return {
        "path": str(path),
        "parent": None if path.parent == path else str(path.parent),
        "dirs": names,
        # Reported rather than enforced: the operator should learn that a
        # folder is unwritable while choosing it, not when the recording
        # has already started and the first flush fails.
        "writable": os.access(path, os.W_OK),
    }


def _page_html() -> str:
    """The page, with its asset URLs stamped by file modification time.

    ``no-store`` stops a browser *storing* a new response, but it does
    not evict a copy cached before the header existed, and a script with
    no explicit lifetime gets a heuristic one — so a tab can render
    current HTML (read from disk on every request) while running a
    previous version's script.  That failure is silent and looks like a
    dead control: the markup has a button, the cached script has no
    handler for it.  Changing the URL whenever the file changes makes it
    a different resource, which no cache can satisfy.
    """
    html = (_STATIC / "index.html").read_text()
    for asset in ("app.js", "style.css"):
        try:
            stamp = int((_STATIC / asset).stat().st_mtime)
        except OSError:
            continue
        html = html.replace(f"/static/{asset}", f"/static/{asset}?v={stamp}")
    return html


def build_app(
    manager: SessionManager,
    view: ViewSink,
    *,
    api_key_file: str | None = None,
    probe_webcams: bool = True,
    alert: Any | None = None,
    hub_child: bool = False,
    camera: str | None = None,
) -> FastAPI:
    app = FastAPI()

    @app.get("/logo.png")
    def logo() -> FileResponse:
        return FileResponse(logo_path(), media_type="image/png")

    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")

    @app.middleware("http")
    async def _no_store_static(request: Any, call_next: Any) -> Any:
        """Never let a browser cache the page's own assets.

        These files change with yoto itself, and a tab holding a stale
        ``app.js`` fails in the worst possible way: the page looks right,
        because the HTML is read from disk on every request, while the
        script driving it is from a previous version, so a control simply
        does nothing and reports nothing.
        """
        response = await call_next(request)
        if request.url.path.startswith("/static/") or request.url.path == "/":
            response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response

    cache: dict[str, Any] = {"sources": None}

    def _discover() -> list[dict[str, Any]]:
        skip = manager.active_webcam_index()
        found = discover_sources(
            api_key_file=api_key_file,
            probe_webcams=probe_webcams,
            skip_indices=frozenset() if skip is None else frozenset({skip}),
        )
        return [s._asdict() for s in found]

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(_page_html())

    @app.get("/api/status")
    def status() -> JSONResponse:
        return JSONResponse(
            {**manager.status()._asdict(), "hub_child": hub_child, "camera": camera}
        )

    @app.get("/api/sources")
    def sources() -> JSONResponse:
        if cache["sources"] is None:
            cache["sources"] = _discover()
        return JSONResponse({"sources": cache["sources"]})

    @app.post("/api/sources/rescan")
    def rescan() -> JSONResponse:
        cache["sources"] = _discover()
        return JSONResponse({"sources": cache["sources"]})

    @app.post("/api/session/start")
    def start(body: _StartBody) -> JSONResponse:
        spec = SessionSpec(
            source=body.source,
            save_tracking=body.save_tracking,
            output_dir=body.output_dir,
            # The page has a Start Recording control; inheriting
            # --start-recording here would make Start begin a recording
            # nobody asked this button for.
            start_recording=False,
        )
        try:
            manager.start(spec)
        except LiveSessionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # A new session invalidates the webcam-probe skip list.
        cache["sources"] = None
        return JSONResponse(manager.status()._asdict())

    @app.post("/api/session/stop")
    def stop() -> JSONResponse:
        # ``finished`` reports whether the worker actually wound down
        # within the timeout: a browser that shows "stopped" while a sink
        # is still writing its pickle would be lying about the state.
        finished = manager.stop()
        cache["sources"] = None
        body = manager.status()._asdict()
        body["finished"] = finished
        return JSONResponse(body)

    def _view_state() -> dict[str, Any]:
        return {
            "scale": view.scale,
            "quality": view.quality,
            "show_yolo": view.show_yolo,
            "show_quads": view.show_quads,
            "show_ids": view.show_ids,
        }

    @app.get("/api/folders")
    def folders(path: str | None = None) -> JSONResponse:
        return JSONResponse(_folder_listing(path, manager.default_output_dir))

    @app.post("/api/folders/dialog")
    def folder_dialog(request: Request, body: _DialogBody) -> JSONResponse:
        """Open the desktop's folder chooser on the machine running yoto.

        Refused for anything but a loopback client: the window appears on
        the *server's* screen, so a browser somewhere else would be
        waiting on a dialog it cannot see.  Either refusal tells the page
        to list folders itself instead.
        """
        from yoto.live.folder_dialog import choose_folder

        client = request.client.host if request.client else None
        if client not in LOOPBACK_HOSTS:
            raise HTTPException(
                status_code=409,
                detail=(
                    "A folder dialog would open on the machine running yoto, "
                    "which is not the one you are browsing from."
                ),
            )
        try:
            chosen = choose_folder(body.path or manager.default_output_dir)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse({"path": chosen, "cancelled": chosen is None})

    @app.post("/api/files/dialog")
    def file_dialog(request: Request, body: _FileDialogBody) -> JSONResponse:
        """Open the desktop's save or open dialog for a zone/parameter file.

        Loopback only, for the same reason as the folder dialog; a refusal
        (409) tells the page to use the typed path instead.
        """
        from yoto.live.folder_dialog import choose_file

        client = request.client.host if request.client else None
        if client not in LOOPBACK_HOSTS:
            raise HTTPException(
                status_code=409,
                detail=(
                    "A file dialog would open on the machine running yoto, "
                    "which is not the one you are browsing from — type the "
                    "path instead."
                ),
            )
        try:
            chosen = choose_file(
                body.path or None, save=body.mode == "save", title=body.title
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse({"path": chosen, "cancelled": chosen is None})

    @app.get("/api/view")
    def get_view() -> JSONResponse:
        return JSONResponse(
            {
                **_view_state(),
                "subscribers": view.subscribers,
                "encode_errors": view.encode_errors,
            }
        )

    @app.put("/api/view")
    def put_view(body: _ViewBody) -> JSONResponse:
        if body.scale is not None:
            view.scale = body.scale
        if body.quality is not None:
            view.quality = body.quality
        if body.show_yolo is not None:
            view.show_yolo = body.show_yolo
        if body.show_quads is not None:
            view.show_quads = body.show_quads
        if body.show_ids is not None:
            view.show_ids = body.show_ids
        if "highlight_zone" in body.model_fields_set:
            view.highlight_zone = body.highlight_zone
        return JSONResponse(_view_state())

    # -- zone alert ---------------------------------------------------------

    def _alert_call(action: Callable[[Any], None]) -> JSONResponse:
        """Run *action* on the alert controller; its refusals become 400s."""
        if alert is None:
            raise HTTPException(status_code=404, detail="No zone alert here.")
        try:
            action(alert)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(alert.describe())

    @app.get("/api/alert")
    def get_alert() -> JSONResponse:
        return _alert_call(lambda a: None)

    @app.put("/api/alert")
    def put_alert(body: _ParamsBody) -> JSONResponse:
        changes = body.model_dump()
        return _alert_call(lambda a: a.update(changes))

    @app.put("/api/alert/zone")
    def put_alert_zone(body: _AlertZoneBody) -> JSONResponse:
        return _alert_call(lambda a: a.set_zone(body.zone))

    @app.put("/api/alert/zones")
    def put_alert_zones(body: _AlertZonesBody) -> JSONResponse:
        return _alert_call(lambda a: a.set_zones(body.zones))

    @app.delete("/api/alert/zones/{index}")
    def delete_alert_zone(index: int) -> JSONResponse:
        return _alert_call(lambda a: a.remove_zone(index))

    @app.put("/api/area/zone")
    def put_area_zone(body: _AlertZoneBody) -> JSONResponse:
        return _alert_call(lambda a: a.set_track_zone(body.zone))

    @app.post("/api/area/save")
    def area_save(body: _AlertFileBody) -> JSONResponse:
        return _alert_call(lambda a: a.save_track_zone(body.path))

    @app.post("/api/area/load")
    def area_load(body: _AlertFileBody) -> JSONResponse:
        return _alert_call(lambda a: a.load_track_zone(body.path))

    @app.post("/api/alert/rearm")
    def alert_rearm() -> JSONResponse:
        return _alert_call(lambda a: a.rearm())

    @app.post("/api/alert/save")
    def alert_save(body: _AlertFileBody) -> JSONResponse:
        return _alert_call(lambda a: a.save(body.path))

    @app.post("/api/alert/load")
    def alert_load(body: _AlertFileBody) -> JSONResponse:
        return _alert_call(lambda a: a.load(body.path))

    @app.post("/api/track/admitted/remove")
    def admitted_remove(body: _TagBody) -> JSONResponse:
        done = manager.remove_admitted(body.tag_id)
        if done is None:
            raise HTTPException(status_code=409, detail="No session is running.")
        if not done:
            raise HTTPException(
                status_code=404, detail=f"Tag {body.tag_id} was not admitted."
            )
        return JSONResponse(manager.status()._asdict())

    @app.get("/api/params")
    def get_params() -> JSONResponse:
        # The rebuild state rides along because ``update`` accepting a
        # tier-2 value does not mean the decoder took it: a combination
        # the AprilTag library rejects leaves the old detector in place
        # while the reported value, the change log and the pickle all
        # carry the new one.  Without this the operator has no way to see
        # that divergence.
        body = manager.params.describe()
        body["rebuild"] = manager.detector_state()
        return JSONResponse(body)

    @app.put("/api/params")
    def put_params(body: _ParamsBody) -> JSONResponse:
        changes = body.model_dump()
        # ``running`` decides the provenance, not the frame count: frame 0
        # is a real frame (and stays 0 all run with ``--status-every 0``),
        # while a stale count from the previous session would stamp an
        # idle-GUI edit as a mid-run change of a run already finalised.
        st = manager.status()
        try:
            needs_rebuild = manager.params.update(
                changes, frame=st.processed if st.running else None
            )
        except ParamsLockedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ParamValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if needs_rebuild:
            manager.request_detector_rebuild()
        return JSONResponse(manager.params.describe())

    @app.post("/api/params/save")
    def params_save(body: _AlertFileBody) -> JSONResponse:
        """Write every parameter to a JSON file on the yoto machine."""
        from yoto.live.paramfile import save_params_file

        try:
            path = save_params_file(manager.params, body.path)
        except OSError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        out = manager.params.describe()
        out["saved"] = path
        return JSONResponse(out)

    @app.post("/api/params/load")
    def params_load(body: _AlertFileBody) -> JSONResponse:
        """Apply a saved parameter file, or any AprilTag preset file.

        All or nothing, like a preset — except the YOLO weights, which a
        running process cannot swap; those are reported in ``notes``.
        """
        from yoto.live.paramfile import read_params_file

        try:
            values = read_params_file(body.path)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        st = manager.status()
        try:
            needs_rebuild, notes = manager.params.load_values(
                values, frame=st.processed if st.running else None
            )
        except ParamsLockedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ParamValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if needs_rebuild:
            manager.request_detector_rebuild()
        out = manager.params.describe()
        out["rebuild"] = manager.detector_state()
        out["notes"] = notes
        return JSONResponse(out)

    #: The preset name that means "no preset at all".  Not a file: it is
    #: the chain as yoto ships, which is what an operator leaving IR mode
    #: is asking for.
    DEFAULT_PRESET = "default"

    @app.get("/api/params/presets")
    def presets() -> JSONResponse:
        from yoto.apriltag_presets import list_builtin_presets

        return JSONResponse({"presets": [DEFAULT_PRESET, *list_builtin_presets()]})

    @app.post("/api/params/preset")
    def apply_preset(body: _PresetBody) -> JSONResponse:
        """Apply a saved preset to the running session.

        The same file ``--apriltag-preset`` reads, so a preset tuned
        offline lands here unchanged.  Keys the live parameter set does
        not know are reported rather than dropped quietly: a preset
        applied in part would leave the operator believing they were in
        IR mode with some of the chain still on daylight settings.
        """
        from yoto.apriltag_presets import load_preset
        from yoto.live.params import PARAM_SPEC, builtin_defaults

        if body.name == DEFAULT_PRESET:
            preset = builtin_defaults()
        else:
            try:
                preset = load_preset(body.name)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        changes = {
            key: value
            for key, value in preset.items()
            if not key.startswith("_") and key in PARAM_SPEC
        }
        skipped = sorted(
            key for key in preset if not key.startswith("_") and key not in PARAM_SPEC
        )
        if skipped:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Preset {body.name!r} sets parameters this session "
                    f"cannot change while running: {', '.join(skipped)}. "
                    "Restart with --apriltag-preset to use it in full."
                ),
            )
        st = manager.status()
        try:
            needs_rebuild = manager.params.update(
                changes, frame=st.processed if st.running else None
            )
        except ParamsLockedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ParamValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if needs_rebuild:
            manager.request_detector_rebuild()
        body_out = manager.params.describe()
        body_out["rebuild"] = manager.detector_state()
        body_out["applied"] = sorted(changes)
        return JSONResponse(body_out)

    @app.post("/api/params/unlock")
    def unlock(body: _UnlockBody) -> JSONResponse:
        try:
            manager.params.unlock(acknowledged=body.acknowledged)
        except ParamsLockedError as exc:
            # 400, not the 409 that PUT /api/params uses for "locked":
            # a non-browser client has to be able to tell "locked, unlock
            # first" from "your unlock did not carry the acknowledgement"
            # by status code alone, and only the second can happen here.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(manager.params.describe())

    @app.post("/api/recording/start")
    def recording_start(body: _RecordBody) -> JSONResponse:
        raw = (body.duration or "").strip()
        seconds = None
        if raw:
            try:
                seconds = parse_hms(raw)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            manager.restart_with_recording(
                body.codec,
                # Blank means "let Motif name it": stripped here rather
                # than trusting the browser to, since a whitespace name
                # would otherwise reach Motif as a real one.
                name=((body.name or "").strip() or None),
                save_tracking=body.save_tracking,
                output_dir=((body.output_dir or "").strip() or None),
                duration=seconds,
            )
        except LiveSessionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            # ``motifapi.MotifError`` derives straight from ``Exception``,
            # so an unreachable host would otherwise return a bare 500
            # with no message on the most safety-relevant control here.
            # The key travels in a header, never in these messages.  A
            # genuine upstream Motif failure is distinguished from a bug
            # in our own code by module name rather than an import at
            # module scope (``motifapi`` is an optional dependency): 502
            # ("bad gateway", the upstream failed) instead of 400 ("bad
            # request", the caller's fault).
            status_code = 502 if _is_motif_error(exc) else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        cache["sources"] = None
        return JSONResponse(manager.status()._asdict())

    @app.post("/api/recording/stop")
    def recording_stop() -> JSONResponse:
        try:
            manager.stop_recording_only()
        except LiveSessionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            # ``motifapi.MotifError`` derives straight from ``Exception``,
            # so an unreachable host would otherwise return a bare 500
            # with no message on the most safety-relevant control here.
            # The key travels in a header, never in these messages.  See
            # the comment in ``recording_start`` on the status code split.
            status_code = 502 if _is_motif_error(exc) else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        return JSONResponse(manager.status()._asdict())

    @app.get("/video.mjpg")
    def video() -> StreamingResponse:
        # Subscribing is what enables retention and encoding; closing the
        # tab closes this response and turns both off again.  The
        # subscription is opened here rather than inside the generator so
        # its release can also ride on the response: on a client
        # disconnect starlette cancels the streaming task without closing
        # this sync generator, so the ``finally`` below would otherwise
        # wait for cyclic GC.  Releasing is idempotent, so both paths are
        # safe, and neither is load-bearing on its own — ``ViewSink``
        # stops retaining once nobody is pulling, however the count ends
        # up being released.
        subscription = view.open_subscription()

        def stream() -> Any:
            try:
                yield from view.jpeg_frames(subscription)
            finally:
                subscription.release()

        return StreamingResponse(
            stream(),
            media_type="multipart/x-mixed-replace; boundary=yotoframe",
            background=BackgroundTask(subscription.release),
        )

    @app.get("/api/snapshot.png")
    def snapshot(timeout: float = 5.0) -> Response:
        try:
            png = view.snapshot_png(timeout=timeout)
        except TimeoutError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RuntimeError as exc:
            # An encode failure, not "no frame yet" — surface it as a
            # server error rather than letting it leak through the ASGI
            # stack as an unhandled exception.
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return Response(content=png, media_type="image/png")

    return app


#: Where the live view serves by default.  Deliberately not 8000:
#: ``mkdocs serve`` (``make docs-serve``) takes that one, and the two get
#: run side by side while working on yoto.
DEFAULT_LIVE_PORT: int = 8010

#: How many ports above the default to try when the operator did not name
#: one.  An explicit ``--port`` is never second-guessed.
PORT_SEARCH: int = 20


def run_server(
    app: FastAPI, host: str, port: int, open_browser: bool
) -> threading.Thread:
    """Serve *app* on a daemon thread and return it.

    Two deliberate details:

    * **Signals stay ours.** Uvicorn's ``Server.capture_signals`` begins
      with ``if threading.current_thread() is not threading.main_thread():
      yield; return`` — so serving from a daemon thread means uvicorn
      installs no handlers at all, and the live CLI's own SIGINT/SIGTERM
      path (which stops the session and flushes the pickle, and prints a
      notice for any recording still running — it never stops one; only
      the explicit Stop Recording control does that) remains in charge.
      No override needed; there is no ``install_signal_handlers``
      attribute on ``Server`` to set.
    * **The socket is bound here, not in the thread.** A port already in
      use must raise ``OSError`` in the caller's thread so the CLI can
      catch it and exit with a readable message; binding inside the
      worker would leave the main thread waiting forever.  Uvicorn 0.51.0's
      own ``Config.bind_socket()`` does not do this — on a bind failure it
      logs the error and calls ``sys.exit()`` instead of raising, which a
      caller cannot catch as ``OSError``.  So the socket is bound here by
      hand, the same way ``bind_socket()`` does it internally, and handed
      to the server via the ``sockets=`` kwarg, which skips its own
      binding entirely.
    """
    import socket

    import uvicorn

    config = uvicorn.Config(
        app, host=host, port=port, log_level="warning", access_log=False
    )
    server = uvicorn.Server(config)

    family = socket.AF_INET6 if host and ":" in host else socket.AF_INET
    sock = socket.socket(family=family)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))  # raises OSError here, in the caller's thread
        sock.set_inheritable(True)

        thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [sock]},
            name="yoto-live-server",
            daemon=True,
        )
        thread.start()
    except Exception:
        # Nothing has taken ownership of the socket yet: close it so a
        # failure here (or a bind failure above) does not leave the port
        # held by an fd nobody will ever release.
        sock.close()
        raise

    print(f"Live view at http://{host}:{port}")
    if host not in LOOPBACK_HOSTS:
        print(
            f"  WARNING: bound to {host} — the live view is unauthenticated "
            "and streams camera video."
        )
    else:
        print(f"  Remote box? forward it:  ssh -L {port}:localhost:{port} <host>")
    if open_browser:
        try:
            import webbrowser

            webbrowser.open(f"http://{host}:{port}")
        except Exception:
            # A headless box over SSH has no browser; never fail the run.
            logger.debug("Could not open a browser", exc_info=True)
    return thread
