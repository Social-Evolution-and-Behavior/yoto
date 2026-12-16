"""``yoto live-hub``: one ``yoto live`` process per camera.

Each connected camera gets its own ``yoto live --serve`` process, on its
own port, with its own model on the GPU, so cameras never share a
detector and one crashing leaves the others running.  The hub talks to
them only through their own HTTP API, the same one their page uses.

A recording is stopped only by a Stop button: children are started in
their own session, so a Ctrl-C in the hub's terminal never reaches them,
and :meth:`Hub.shutdown` leaves a recording camera running.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The hub page's default port (yoto live itself starts at 8010).
HUB_DEFAULT_PORT = 8090
#: Children are given ports in this range, the first free one.
CHILD_PORTS = (8100, 8200)
#: Seconds a call to a child may take before it counts as not answering.
CALL_TIMEOUT_S = 3.0
#: Seconds a child gets to exit after SIGTERM before it is killed.
STOP_WAIT_S = 10.0


def free_port(start: int, stop: int, host: str = "127.0.0.1") -> int:
    """The first port in ``[start, stop)`` nothing listens on."""
    for port in range(start, stop):
        with socket.socket() as s:
            try:
                s.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port between {start} and {stop - 1}")


def serial_of(source: str) -> str:
    """``motif://host/SERIAL`` -> ``SERIAL``."""
    return source.rstrip("/").rsplit("/", 1)[-1]


@dataclass
class Child:
    serial: str
    source: str
    port: int
    proc: subprocess.Popen
    log_path: Path
    host: str = "127.0.0.1"

    @property
    def url(self) -> str:
        # A wildcard bind is reachable on loopback; a named host is not
        # necessarily, so it is called by that name.
        local = self.host in ("0.0.0.0", "127.0.0.1", "localhost", "::")
        return f"http://{'127.0.0.1' if local else self.host}:{self.port}"


class Hub:
    """Starts, stops and talks to the per-camera processes; thread-safe."""

    def __init__(
        self,
        child_args: list[str],
        *,
        log_dir: Path,
        launcher: list[str] | None = None,
        host: str = "127.0.0.1",
    ) -> None:
        #: Children listen where the hub does, so a camera's own page opens
        #: from the same browser that shows the hub.
        self.host = host
        #: Forwarded verbatim to every child: model, alert, key *files*.
        self.child_args = list(child_args)
        self.log_dir = Path(log_dir)
        self.launcher = launcher or [sys.executable, "-m", "yoto.cli", "live"]
        self._children: dict[str, Child] = {}
        self._lock = threading.RLock()

    # -- processes ---------------------------------------------------------

    def command(self, source: str, port: int) -> list[str]:
        return [
            *self.launcher,
            source,
            "--serve",
            "True",
            "--hub-child",
            "--open",
            "False",
            "--host",
            self.host,
            "--port",
            str(port),
            *self.child_args,
        ]

    def connect(self, source: str) -> Child:
        serial = serial_of(source)
        with self._lock:
            old = self._children.get(serial)
            if old is not None and old.proc.poll() is None:
                raise ValueError(f"camera {serial} is already connected")
            port = self.pick_port()
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f"{serial}.log"
            log = open(log_path, "ab")
            try:
                proc = subprocess.Popen(
                    self.command(source, port),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    # Own session: a Ctrl-C meant for the hub never stops
                    # a camera, and so never stops its recording.
                    start_new_session=True,
                )
            finally:
                log.close()
            child = Child(serial, source, port, proc, log_path, self.host)
            self._children[serial] = child
            logger.info("camera %s: started on port %d", serial, port)
            return child

    def pick_port(self) -> int:
        """A child port free on the host the children bind to."""
        with self._lock:
            used = {c.port for c in self._children.values() if c.proc.poll() is None}
            for p in range(*CHILD_PORTS):
                if p not in used and _free(p, self.host):
                    return p
        raise RuntimeError(f"no free port in {CHILD_PORTS[0]}-{CHILD_PORTS[1] - 1}")

    def alive(self, serial: str) -> bool:
        child = self.children().get(serial)
        return child is not None and child.proc.poll() is None

    def children(self) -> dict[str, Child]:
        with self._lock:
            return dict(self._children)

    def state(self, serial: str) -> str:
        """``running``, ``starting`` (no answer yet) or ``stopped``."""
        child = self.children().get(serial)
        if child is None or child.proc.poll() is not None:
            return "stopped"
        try:
            self.call(serial, "GET", "/api/status")
        except (OSError, ValueError):
            return "starting"
        return "running"

    def recording(self, serial: str) -> bool | None:
        """Whether the camera records; ``None`` when it does not answer.

        Callers treat ``None`` as recording: a busy camera that misses the
        timeout must never be stopped for want of an answer.
        """
        try:
            return bool(self.call(serial, "GET", "/api/status").get("still_recording"))
        except (OSError, ValueError):
            return None

    def disconnect(self, serial: str, *, force: bool = False) -> None:
        child = self.children().get(serial)
        if child is None:
            raise ValueError(f"camera {serial} is not connected")
        rec = self.recording(serial) if child.proc.poll() is None else False
        if rec is None and not force:
            raise ValueError(
                f"camera {serial} is not answering, so it may be recording: "
                "confirm to disconnect it anyway"
            )
        if rec and not force:
            raise ValueError(f"camera {serial} is recording: stop it first, or confirm")
        if force and rec:
            # A refused or failed stop raises: keep the camera rather than
            # kill a recording nobody stopped.
            self.call(serial, "POST", "/api/recording/stop", {})
        self._stop(child)
        with self._lock:
            if self._children.get(serial) is child:
                del self._children[serial]

    def _stop(self, child: Child) -> None:
        if child.proc.poll() is not None:
            return
        try:
            self.call(child.serial, "POST", "/api/session/stop", {})
        except (OSError, ValueError):
            pass
        child.proc.terminate()
        try:
            child.proc.wait(STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            child.proc.kill()
            child.proc.wait(STOP_WAIT_S)

    def shutdown(self, *, stop_recordings: bool = False) -> list[str]:
        """Stop every camera that is not recording; return those left."""
        left = []
        for serial, child in self.children().items():
            if (
                not stop_recordings
                and child.proc.poll() is None
                and self.recording(serial) is not False
            ):
                left.append(serial)
                continue
            self._stop(child)
            with self._lock:
                self._children.pop(serial, None)
        return sorted(left)

    # -- talking to children -----------------------------------------------

    def call(
        self, serial: str, method: str, path: str, body: Any = None
    ) -> dict[str, Any]:
        """JSON call to one child; a refusal raises ``ValueError(detail)``."""
        child = self.children().get(serial)
        if child is None:
            raise ValueError(f"camera {serial} is not connected")
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            child.url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=CALL_TIMEOUT_S) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("detail")
            except (ValueError, AttributeError):
                detail = None
            raise ValueError(str(detail or exc)) from None

    def raw(self, serial: str, path: str) -> bytes:
        child = self.children().get(serial)
        if child is None:
            raise ValueError(f"camera {serial} is not connected")
        with urllib.request.urlopen(child.url + path, timeout=CALL_TIMEOUT_S) as resp:
            return resp.read()

    def broadcast(
        self, method: str, path: str, body: Any = None
    ) -> dict[str, dict[str, Any]]:
        """The same call to every camera: each answer, or ``{"error": ...}``."""
        out: dict[str, dict[str, Any]] = {}
        for serial in sorted(self.children()):
            try:
                out[serial] = self.call(serial, method, path, body)
            except (OSError, ValueError) as exc:
                out[serial] = {"error": str(exc)}
        return out


def _free(port: int, host: str = "127.0.0.1") -> bool:
    try:
        free_port(port, port + 1, host)
    except RuntimeError:
        return False
    return True


def default_log_dir() -> Path:
    return Path(os.path.expanduser("~/.cache/yoto/live-hub"))
