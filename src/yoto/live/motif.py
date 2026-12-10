"""Motif REST helpers for ``yoto live``.

The only module that talks to the Motif API.  It resolves the API key,
reads or controls the active recording, and turns the recording's path
into the yoto output layout.  Keys are never logged.
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, NamedTuple

from yoto.constants import TRACKING_DIR, TRACKING_SUBDIRS
from yoto.exceptions import LiveSessionError

logger = logging.getLogger(__name__)

#: Fallback locations for the ``host key`` file, in order.
DEFAULT_KEY_FILES: tuple[str, ...] = (
    "config.txt",
    os.path.expanduser("~/.config/yoto/motif.txt"),
)

#: Poll interval and budget for a recording to report its filename.
RECORDING_START_TIMEOUT: float = 10.0
RECORDING_START_POLL: float = 0.5


class OutputPaths(NamedTuple):
    """Where a live session writes."""

    raw_dir: str
    parts_dir: str
    stem: str


#: Host names that mean "the Motif on this computer".
LOCAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})

#: The command a Motif machine provides to print its own API key; it is
#: also how ``motifapi`` finds the key when none is given.
LOCAL_KEY_COMMAND: str = "recnode-apikey"


def is_local_host(host: str) -> bool:
    return host in LOCAL_HOSTS or host == socket.gethostname()


def local_api_key() -> str | None:
    """This computer's Motif API key from ``recnode-apikey``, or None.

    The key is never logged.
    """
    exe = shutil.which(LOCAL_KEY_COMMAND)
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe], capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        logger.debug("%s failed", LOCAL_KEY_COMMAND)
        return None
    key = (out.stdout or "").strip()
    return key or None


def resolve_api_key(host: str, api_key_file: str | None = None) -> str:
    """Find the Motif API key for *host*.

    Order: ``$MOTIF_API_KEY``, then *api_key_file*, then each of
    :data:`DEFAULT_KEY_FILES`.  Key files hold one ``host key`` pair per
    line.  The key is never logged, and the not-found error lists only
    the paths tried — never any key it did read.
    """
    env = os.environ.get("MOTIF_API_KEY")
    if env:
        return env

    candidates = [api_key_file] if api_key_file else []
    candidates.extend(DEFAULT_KEY_FILES)

    tried: list[str] = []
    for path in candidates:
        if not path:
            continue
        tried.append(path)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == host:
                    return parts[1]

    # The Motif on this computer can give its own key: no file needed.
    if is_local_host(host):
        key = local_api_key()
        if key:
            return key
        tried.append(LOCAL_KEY_COMMAND)

    raise LiveSessionError(
        f"No Motif API key for host {host!r}.  Set $MOTIF_API_KEY or add a "
        f"'{host} <key>' line to one of: {', '.join(tried)}"
    )


def active_recording_filename(api: Any, serial: str) -> str | None:
    """Path of the recording camera *serial* is writing, or ``None``."""
    info = api.call(f"camera/{serial}").get("camera_info", {})
    return info.get("filename") or None


def start_recording(
    api: Any,
    serial: str,
    codec: str,
    *,
    filename: str | None = None,
    duration: int | None = None,
    timeout: float = RECORDING_START_TIMEOUT,
    poll: float = RECORDING_START_POLL,
) -> str:
    """Start a recording and return its filename once Motif reports it.

    The filename only appears once the camera is actually writing, so
    this polls rather than trusting the start call's response.

    *filename* names the recording on the Motif side.  It is passed
    through only when given, so a blank name keeps Motif's own default
    rather than asking it to record to an empty name.

    *duration* is whole seconds, and Motif is the one that enforces it:
    yoto never stops a recording itself, so a length the operator asked
    for in advance has to be the camera's own limit.  It then holds even
    if this process dies.
    """
    extra: dict[str, Any] = {}
    if filename:
        extra["filename"] = filename
    if duration:
        extra["duration"] = int(duration)
    api.call(f"camera/{serial}/recording/start", codec=codec, **extra)
    deadline = time.monotonic() + timeout
    while True:
        filename = active_recording_filename(api, serial)
        if filename:
            logger.info("Recording started: %s", filename)
            return filename
        if time.monotonic() >= deadline:
            raise LiveSessionError(
                f"Recording on camera {serial} did not start within "
                f"{timeout:g}s (no filename reported)"
            )
        time.sleep(poll)


def stop_recording(api: Any, serial: str) -> None:
    """Stop the recording on camera *serial*."""
    api.call(f"camera/{serial}/recording/stop")
    logger.info("Recording stopped on camera %s", serial)


def resolve_output_dirs(
    recording_filename: str | None,
    output_dir: str | None,
    *,
    save_tracking: bool,
) -> OutputPaths | None:
    """Decide where a live session writes, or ``None`` when not saving.

    A Motif recording path lives on the shared mount, so its parent is
    the recording directory and output follows the standard yoto layout
    — the same pickle name offline ``detect`` would produce for that
    video.  Without a recording, an explicit *output_dir* is required
    and the stem is timestamped instead.

    Given both, *output_dir* wins and the recording's name becomes a
    folder inside it: yoto is then running somewhere that cannot write
    to the recording's own directory (another machine, a read-only
    mount), and several recordings sent to one chosen folder must not
    collide.
    """
    if not save_tracking:
        return None

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    if recording_filename and output_dir:
        stem = os.path.basename(recording_filename).rsplit(".", 1)[0]
        recording_dir = os.path.join(os.path.abspath(output_dir), stem)
    elif recording_filename:
        recording_dir = os.path.dirname(os.path.abspath(recording_filename))
        stem = os.path.basename(recording_filename).rsplit(".", 1)[0]
    elif output_dir:
        recording_dir = os.path.abspath(output_dir)
        stem = f"live_{stamp}"
    else:
        raise LiveSessionError(
            "Nowhere to write tracking data: no recording is active, and "
            "no --output-dir was given.  Pass --output-dir, or run with "
            "--save-tracking False to monitor without saving."
        )

    return OutputPaths(
        raw_dir=os.path.join(recording_dir, TRACKING_DIR, TRACKING_SUBDIRS["raw_data"]),
        parts_dir=os.path.join(
            recording_dir,
            TRACKING_DIR,
            TRACKING_SUBDIRS["logs"],
            f"yoto-live-{stamp}",
        ),
        stem=stem,
    )
