"""Find cameras a live session could use.

Two kinds: Motif cameras, read from the same ``host key`` files
:func:`yoto.live.motif.resolve_api_key` searches, and local webcams found
by probing OpenCV device indices.  Knows nothing about sessions or HTTP.
"""

from __future__ import annotations

import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import cv2

from yoto.live.motif import (
    DEFAULT_KEY_FILES,
    LOCAL_KEY_COMMAND,
    is_local_host,
    resolve_api_key,
)

logger = logging.getLogger(__name__)

#: Highest webcam index probed by default.
MAX_WEBCAM_INDEX: int = 9

#: Per-host budget for the Motif camera query.
MOTIF_TIMEOUT: float = 2.0

#: Motif's REST port.  Used only for the reachability pre-flight.
MOTIF_PORT: int = 6083


class DiscoveredSource(NamedTuple):
    """A camera a live session could be pointed at."""

    kind: str  # "motif" | "webcam"
    spec: str  # accepted by yoto.live.sources.parse_source
    label: str
    detail: str
    reachable: bool


def _host_reachable(host: str, timeout: float) -> bool:
    """True when *host* accepts a TCP connection within *timeout*.

    ``motifapi`` exposes no per-request timeout — ``_call`` hands the
    request to urllib with none, so it inherits the process socket
    default (``None``, i.e. blocking).  Without this pre-flight a
    switched-off host blocks the picker indefinitely.  Note the residual
    case this does not cover: a host that accepts the connection and then
    never answers is still unbounded, because bounding it needs a timeout
    motifapi does not offer.
    """
    import socket

    try:
        with socket.create_connection((host, MOTIF_PORT), timeout=timeout):
            return True
    except OSError:
        return False


def local_motif_available() -> bool:
    """Whether this computer runs Motif (its key command is installed)."""
    import shutil

    return shutil.which(LOCAL_KEY_COMMAND) is not None


def motif_hosts(api_key_file: str | None = None) -> list[str]:
    """Host names from all readable ``host key`` files, unioned and deduplicated.

    Reads from every candidate file and unions the results to match what
    ``resolve_api_key`` can actually resolve. Order-preserving, first
    occurrence wins. Only the names are returned — keys never leave this
    module.
    """
    candidates = [api_key_file] if api_key_file else []
    candidates.extend(DEFAULT_KEY_FILES)
    seen: set[str] = set()
    hosts: list[str] = []
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 2 and not parts[0].startswith("#"):
                    host = parts[0]
                    if host not in seen:
                        hosts.append(host)
                        seen.add(host)
    # The local Motif needs no key file: list it when no file names it.
    if not any(is_local_host(h) for h in hosts) and local_motif_available():
        hosts.append("localhost")
    return hosts


def _motif_cameras(host: str, api_key: str, timeout: float) -> list[str]:
    """Camera serials on *host*.  Raises if the host is unreachable."""
    from motifapi import MotifApi

    api = MotifApi(host, api_key)
    cameras = api.call("cameras").get("cameras", [])
    serials: list[str] = []
    for cam in cameras:
        serial = cam.get("serial") if isinstance(cam, dict) else cam
        if serial:
            serials.append(str(serial))
    return serials


def _webcam_opens(index: int) -> bool:
    """True when index *index* yields a frame.  Opens and releases it.

    On Linux an index with no ``/dev/videoN`` is skipped without opening:
    OpenCV prints a page of warnings for every missing device, which on a
    camera computer with no webcam buried the terminal.  OpenCV's own log
    is silenced while probing for the same reason.
    """
    if sys.platform.startswith("linux") and not os.path.exists(f"/dev/video{index}"):
        return False
    log = getattr(cv2, "utils", None) and getattr(cv2.utils, "logging", None)
    previous = log.getLogLevel() if log else None
    if log:
        log.setLogLevel(log.LOG_LEVEL_SILENT)
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            return False
        ok, _frame = cap.read()
        return bool(ok)
    finally:
        cap.release()
        if log and previous is not None:
            log.setLogLevel(previous)


def _discover_motif(api_key_file: str | None, timeout: float) -> list[DiscoveredSource]:
    hosts = motif_hosts(api_key_file)
    if not hosts:
        return []

    def one(host: str) -> list[DiscoveredSource]:
        if not _host_reachable(host, timeout):
            return [
                DiscoveredSource(
                    "motif", f"motif://{host}/", host, "host did not answer", False
                )
            ]
        try:
            key = resolve_api_key(host, api_key_file)
        except Exception as exc:
            return [
                DiscoveredSource(
                    "motif", f"motif://{host}/", host, f"no API key: {exc}", False
                )
            ]
        try:
            serials = _motif_cameras(host, key, timeout)
        except Exception as exc:
            return [
                DiscoveredSource("motif", f"motif://{host}/", host, str(exc), False)
            ]
        return [
            DiscoveredSource(
                "motif",
                f"motif://{host}/{serial}",
                f"{host} / {serial}",
                "Motif camera",
                True,
            )
            for serial in serials
        ]

    found: list[DiscoveredSource] = []
    with ThreadPoolExecutor(max_workers=min(8, len(hosts))) as pool:
        for chunk in pool.map(one, hosts):
            found.extend(chunk)
    return found


def _discover_webcams(
    skip_indices: frozenset[int], max_index: int
) -> list[DiscoveredSource]:
    found: list[DiscoveredSource] = []
    for index in range(max_index + 1):
        if index in skip_indices:
            continue
        try:
            if _webcam_opens(index):
                found.append(
                    DiscoveredSource(
                        "webcam", str(index), f"Webcam {index}", "local device", True
                    )
                )
        except Exception:
            logger.debug("Webcam probe failed at index %d", index, exc_info=True)
    return found


def discover_sources(
    *,
    api_key_file: str | None = None,
    probe_webcams: bool = True,
    timeout: float = MOTIF_TIMEOUT,
    skip_indices: frozenset[int] = frozenset(),
    max_webcam_index: int = MAX_WEBCAM_INDEX,
) -> list[DiscoveredSource]:
    """Every camera we can find, Motif first then webcams.

    Unreachable Motif hosts are returned with ``reachable=False`` rather
    than dropped — a host that is merely switched off is information the
    user wants.  ``skip_indices`` suppresses webcam probes for devices a
    running session holds: probing opens the device.
    """
    found = _discover_motif(api_key_file, timeout)
    if probe_webcams:
        found.extend(_discover_webcams(skip_indices, max_webcam_index))
    return found
